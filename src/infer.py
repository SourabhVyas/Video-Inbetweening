import argparse
import os
from pathlib import Path
import cv2
import torch
from torch.utils.data import DataLoader
from src.data.dataset import TripletDataset, resolve_size
from src.flow import RectifiedFlow
from src.models import build_model
from src.utils import amp_dtype, autocast, enable_tf32, get_device, pad_to_multiple
from src.vae import decode, encode, load_vae, set_tiling
DIT = ("dit_concat", "dit_xattn")                                
def to_u8(x):
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
def write_png(path, rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {path}")
    tmp = path.with_suffix(".png.tmp")
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
        f.flush()
        os.fsync(f.fileno())
    if tmp.stat().st_size != len(buf):
        raise RuntimeError(f"Short write for {path} (disk full or quota exceeded?)")
    os.replace(tmp, path)
def make_noise(shape, seeds, device):
    out = []
    for s in seeds:
        g = torch.Generator(device=device).manual_seed(int(s))
        out.append(torch.randn((1,) + tuple(shape), generator=g, device=device))
    return torch.cat(out, dim=0)
def load_model(ckpt, device):
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(blob["cfg"]["model"]).to(device).eval()
    model.load_state_dict(blob["ema"])               
    print(f"Loaded {ckpt} (trained for {blob['step']} steps)", flush=True)
    return model
@torch.no_grad()
def predict_dit(model, vae, f1, f3, steps, seeds, device, amp):
    x1, H, W = pad_to_multiple(f1)
    x3, _, _ = pad_to_multiple(f3)
    set_tiling(vae, x1.shape[-2], x1.shape[-1])
    cond = torch.cat([encode(vae, x1)[0], encode(vae, x3)[0]], dim=1)
    noise = make_noise((4,) + cond.shape[-2:], seeds, device)
    z = RectifiedFlow.generate(model, cond, steps, noise, device, amp)
    return decode(vae, z)[..., :H, :W]
@torch.no_grad()
def predict_unet(model, f1, f3, device, amp):
    x1, H, W = pad_to_multiple(f1)
    x3, _, _ = pad_to_multiple(f3)
    with autocast(device, amp):
        out = model(torch.cat([x1, x3], dim=1))
    return out.float().clamp(0, 1)[..., :H, :W]
@torch.no_grad()
def predict_vae_recon(vae, target):
    x, H, W = pad_to_multiple(target)
    set_tiling(vae, x.shape[-2], x.shape[-1])
    return decode(vae, encode(vae, x)[0])[..., :H, :W]
def check_folder(out_dir, names):
    files = {p.stem: p for p in out_dir.glob("*.png")}
    missing = [n for n in names if n not in files]
    empty = [n for n, p in files.items() if p.stat().st_size == 0]
    if missing or empty:
        raise RuntimeError(f"{out_dir}: {len(missing)} missing and {len(empty)} empty files after the run")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dit_concat", "dit_xattn", "unet", "average", "vae_recon"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--split", default="test_2k_540p")
    ap.add_argument("--match-split", default=None)
    ap.add_argument("--out-root", default="./outputs/preds")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device, amp = get_device(), None
    enable_tf32()
    amp = amp_dtype(device)
    resize = resolve_size(args.data_root, args.split, args.match_split)
    if resize:
        print(f"{args.split}: resizing frames to {resize[0]}x{resize[1]} (match {args.match_split})", flush=True)
    ds = TripletDataset(os.path.join(args.data_root, args.split), limit=args.limit, resize=resize)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"{args.split}: {len(ds)} triplets", flush=True)
    model = vae = None
    if args.model in DIT + ("vae_recon",):
        vae = load_vae(device)
    if args.model in DIT + ("unet",):
        ckpt = args.ckpt or f"runs/{args.model}/final_ema.pt"
        if not os.path.exists(ckpt):
            alt = f"runs/{args.model}/latest.pt"
            ckpt = alt if os.path.exists(alt) else ckpt
        model = load_model(ckpt, device)
    for seed in (args.seeds if args.model in DIT else [None]):
        label = args.model + args.tag + (f"__seed{seed}" if seed is not None else "")
        out_dir = Path(args.out_root) / args.split / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in out_dir.glob("*.png"):                                               
            if stale.stat().st_size == 0:
                stale.unlink()
        print(f"-> {out_dir}", flush=True)
        idx = 0
        for bi, (inputs, target, names) in enumerate(loader):
            B = inputs.shape[0]
            paths = [out_dir / f"{n}.png" for n in names]
            if all(p.exists() for p in paths):
                idx += B
                continue
            inputs, target = inputs.to(device), target.to(device)
            f1, f3 = inputs[:, :3], inputs[:, 3:]
            if args.model == "average":
                pred = (f1 + f3) / 2
            elif args.model == "vae_recon":
                pred = predict_vae_recon(vae, target)
            elif args.model == "unet":
                pred = predict_unet(model, f1, f3, device, amp)
            else:
                pred = predict_dit(model, vae, f1, f3, args.steps, [(seed * 100003) + idx + j for j in range(B)], device, amp)
            assert pred.shape == target.shape, f"prediction {tuple(pred.shape)} != ground truth {tuple(target.shape)}"
            for p, img in zip(paths, to_u8(pred)):
                write_png(p, img)
            idx += B
            if (bi + 1) % 100 == 0:
                print(f"  {idx}/{len(ds)}", flush=True)
        check_folder(out_dir, ds.names)
        print(f"   done: {len(ds.names)} files, none missing or empty", flush=True)
if __name__ == "__main__":
    main()
