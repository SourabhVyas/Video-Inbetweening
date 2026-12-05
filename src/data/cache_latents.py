import argparse
import json
import os
import time
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from src.data.dataset import TripletDataset, find_frame, list_triplets
from src.utils import enable_tf32, get_device, load_config, pad_to_multiple
from src.vae import encode, load_vae
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dit_concat.yaml")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=9)
    args = ap.parse_args()
    cfg = load_config(args.config)["data"]
    device = get_device()
    enable_tf32()
    out = cfg["latent_cache"]
    meta_path = os.path.splitext(out)[0] + ".json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    split_root = os.path.join(cfg["root"], cfg["train_split"])
    ref_split = cfg.get("ref_split", "test_2k_540p")
    ref_root = os.path.join(cfg["root"], ref_split)
    ref_names = list_triplets(ref_root)
    if not ref_names:
        raise RuntimeError(f"No triplets under {ref_root} (data.ref_split); cannot determine the target size.")
    H, W = Image.open(find_frame(os.path.join(ref_root, ref_names[0]), "frame1")).size[::-1]          
    ds = TripletDataset(split_root, resize=(H, W))
    N = len(ds)
    Hp, Wp = -(-H // 64) * 64, -(-W // 64) * 64
    Hl, Wl = Hp // 8, Wp // 8
    crop = cfg.get("crop_latent")
    if crop:
        ch, cw = (crop, crop) if isinstance(crop, int) else tuple(crop)
        if ch > Hl or cw > Wl:
            raise ValueError(f"crop_latent {ch}x{cw} exceeds the resized latent grid {Hl}x{Wl} (frame {H}x{W}). "
                             f"Lower crop_latent in the config or use a larger reference split.")
    shape = (N, 2, 3, 2, 4, Hl, Wl)
    print(f"{N} triplets, resized to {H}x{W} -> padded {Hp}x{Wp} -> latent {Hl}x{Wl}", flush=True)
    if os.path.exists(out) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta["num_samples"] != N or tuple(meta["shape"]) != shape:
            raise RuntimeError("Existing cache does not match the data; delete it and re-run.")
        mm = np.load(out, mmap_mode="r+")
    else:
        mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=shape)
        meta = {"num_samples": N, "shape": list(shape), "done": 0, "names": ds.names, "frame_hw": [H, W], "padded_hw": [Hp, Wp]}
    done = meta["done"]
    if done >= N:
        print("Cache already complete.")
        return
    print(f"Encoding samples {done}..{N} -> {out} ({np.prod(shape) * 2 / 1e9:.1f} GB)", flush=True)
    loader = DataLoader(Subset(ds, range(done, N)), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    vae = load_vae(device)
    idx, t0 = done, time.time()
    for bi, (inputs, target, _) in enumerate(loader):
        B = inputs.shape[0]
        frames = torch.stack([inputs[:, 0:3], target, inputs[:, 3:6]], dim=1)                       
        x, _, _ = pad_to_multiple(frames.reshape(B * 3, 3, H, W).to(device), 64)                                   
        assert x.shape[-2:] == (Hp, Wp)
        for flip in (0, 1):
            xi = torch.flip(x, dims=[-1]) if flip else x
            mean, std = encode(vae, xi)
            lat = torch.stack([mean, std], dim=1).reshape(B, 3, 2, 4, Hl, Wl)
            mm[idx:idx + B, flip] = lat.half().cpu().numpy()
        idx += B
        if (bi + 1) % 20 == 0:
            mm.flush()
            meta["done"] = idx
            with open(meta_path, "w") as f:
                json.dump(meta, f)
            print(f"[{idx}/{N}] {(idx - done) / (time.time() - t0):.1f} samples/s", flush=True)
    mm.flush()
    meta["done"] = N
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print("Done.")
if __name__ == "__main__":
    main()
