import argparse
import csv
import math
import os
import shutil
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import LatentTripletDataset, TripletDataset
from src.flow import RectifiedFlow
from src.losses import AnimationInbetweeningLoss
from src.models import build_model
from src.utils import (EMA, StopFlag, amp_dtype, atomic_save, autocast, enable_tf32, get_device, load_config,
                       seed_everything)
def infinite(loader):
    while True:
        for batch in loader:
            yield batch
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--benchmark", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, d = cfg["train"], cfg["data"]
    kind = cfg["model"]["type"]
    accum = t.get("grad_accum", 1)
    total = args.benchmark or t["total_steps"]
    run_dir = Path(cfg.get("run_dir", "runs")) / cfg["name"]
    latest, final = run_dir / "latest.pt", run_dir / "final_ema.pt"
    if not args.benchmark:
        run_dir.mkdir(parents=True, exist_ok=True)
        if final.exists() and not args.fresh:
            done = -1
            try:
                done = torch.load(final, map_location="cpu", weights_only=False)["step"]
            except Exception:
                pass
            if done >= total:
                print(f"{final} exists (step {done} >= {total}): training already finished. Use --fresh to retrain.")
                return
        shutil.copy(args.config, run_dir / "config.yaml")
    device = get_device()
    enable_tf32()
    torch.backends.cudnn.benchmark = True
    seed_everything(cfg.get("seed", 42))
    amp = amp_dtype(device)
    print(f"[{cfg['name']}] device={device} amp={amp} total_steps={total} batch={t['batch_size']}x{accum}", flush=True)
    model = build_model(cfg["model"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    ema = EMA(model, t["ema_decay"])
    criterion = AnimationInbetweeningLoss(**cfg.get("loss", {})).to(device) if kind == "unet" else None
    opt = optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    warmup, min_ratio = t["warmup_steps"], t["min_lr"] / t["lr"]
    step = 0
    resumed = False
    if latest.exists() and not args.fresh and not args.benchmark:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        resumed = True
        print(f"Resumed from {latest} at step {step}", flush=True)
    base = 0
    cycle = total
    def lr_lambda(s):
        ss = s - base
        if ss < warmup:
            return (ss + 1) / warmup
        prog = min(1.0, (ss - warmup) / max(1, cycle - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if resumed:
        sched.load_state_dict(ck["scheduler"])
    fwd = torch.compile(model) if cfg.get("compile", False) else model
    if kind == "unet":
        ds = TripletDataset(os.path.join(d["root"], d["train_split"]), crop=d["crop"], augment=True, return_name=False)
    else:
        ds = LatentTripletDataset(d["latent_cache"], crop=d.get("crop_latent"),
                                  patch_size=cfg["model"]["args"].get("patch_size", 2),
                                  sample_posterior=d.get("sample_posterior", True), swap=d.get("swap_aug", True))
    g = torch.Generator().manual_seed(cfg.get("seed", 42) + step)                                                
    loader = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"], pin_memory=True,
                        drop_last=True, persistent_workers=t["num_workers"] > 0, generator=g)
    data_iter = infinite(loader)
    if kind == "unet":
        print(f"dataset: {len(ds)} samples, random {d['crop']}x{d['crop']} crops", flush=True)
    else:
        print(f"dataset: {len(ds)} samples, crop {ds.ch}x{ds.cw} latent px of a {ds.Hl}x{ds.Wl} grid", flush=True)
    stop = StopFlag()
    scheme = cfg.get("flow", {}).get("t_sampling", "uniform")
    def save_latest():
        atomic_save({"model": model.state_dict(), "ema": ema.shadow.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "step": step, "cfg": cfg}, latest)
    log_f = log_w = None
    if not args.benchmark:
        new_log = not (run_dir / "log.csv").exists()
        log_f = open(run_dir / "log.csv", "a", newline="")
        log_w = csv.writer(log_f)
        if new_log:
            log_w.writerow(["step", "loss", "lr", "elapsed_min"])
    model.train()
    t_start = last_ckpt = time.time()
    run_loss, run_n, skipped, bench_t0 = torch.zeros((), device=device), 0, 0, None
    if args.benchmark:
        torch.cuda.reset_peak_memory_stats()
    while step < total:
        opt.zero_grad(set_to_none=True)
        step_loss, bad = torch.zeros((), device=device), False
        for _ in range(accum):
            batch = [b.to(device, non_blocking=True) for b in next(data_iter)]
            if kind == "unet":
                inputs, target = batch
                with autocast(device, amp):
                    out = fwd(inputs)
                loss = criterion(out, target)[0] / accum
            else:
                cond, x1, off = batch
                x0 = torch.randn_like(x1)
                tt = RectifiedFlow.sample_t(x1.size(0), device, scheme)
                xt, vt = RectifiedFlow.interpolate(x1, x0, tt)
                with autocast(device, amp):
                    pred = fwd(xt, cond, tt, off)
                loss = F.mse_loss(pred.float(), vt) / accum
            if not torch.isfinite(loss):
                bad = True
                break
            loss.backward()
            step_loss += loss.detach()
        if bad:
            skipped += 1
            print(f"non-finite loss at step {step}; skipping (total skipped: {skipped})", flush=True)
            if skipped > 50:
                sys.exit("Too many non-finite losses; aborting.")
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        sched.step()
        ema.update(model, step)
        step += 1
        run_loss += step_loss
        run_n += 1
        if args.benchmark and step == 20:
            torch.cuda.synchronize()
            bench_t0 = time.time()
        if step % t["log_every"] == 0 and not args.benchmark:
            avg, lr, el = run_loss.item() / max(1, run_n), opt.param_groups[0]["lr"], (time.time() - t_start) / 60
            print(f"step {step}/{total} | loss {avg:.4f} | lr {lr:.2e} | {el:.1f} min this session", flush=True)
            log_w.writerow([step, f"{avg:.6f}", f"{lr:.3e}", f"{el:.2f}"])
            log_f.flush()
            run_loss, run_n = torch.zeros((), device=device), 0
        if not args.benchmark:
            if (time.time() - last_ckpt) / 60 >= t["ckpt_every_minutes"] or stop.stop or step >= total:
                save_latest()
                last_ckpt = time.time()
            if stop.stop and step < total:
                print(f"Stopped at step {step}; checkpoint saved. Re-run to resume.", flush=True)
                return
    if args.benchmark:
        torch.cuda.synchronize()
        print(f"BENCHMARK {cfg['name']}: {(step - 20) / (time.time() - bench_t0):.2f} it/s | "
              f"batch {t['batch_size']}x{accum} | peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return
    atomic_save({"ema": ema.shadow.state_dict(), "cfg": cfg, "step": step}, final)
    print(f"Finished {total} steps. Saved {final}", flush=True)
if __name__ == "__main__":
    main()
