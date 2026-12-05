import argparse
import os
import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from src.data.dataset import find_frame, list_triplets, read_rgb, resolve_size
METRICS = ["psnr", "ssim", "lpips", "dists", "edge_f1", "edge_chamfer", "mid_ratio_err", "mid_sym_err"]
HIGHER_BETTER = {"psnr": True, "ssim": True, "lpips": False, "dists": False, "edge_f1": True, "edge_chamfer": False,
                 "mid_ratio_err": False, "mid_sym_err": False}
CANNY = ((30, 90), (50, 150), (100, 200))
EDGE_TOL, DIST_CAP = 2, 20.0
FLOW_S, MIN_MOTION = 0.5, 1.0                                                                                           
def resize_to(img, hw):
    th, tw = hw
    h, w = img.shape[:2]
    if (h, w) == (th, tw):
        return img
    interp = cv2.INTER_AREA if (tw <= w and th <= h) else cv2.INTER_LINEAR
    return cv2.resize(img, (tw, th), interpolation=interp)
def load_frame(folder, stem, resize=None):
    img = read_rgb(find_frame(folder, stem))
    return resize_to(img, resize) if resize is not None else img
def psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2).clamp(min=1e-10)
    return float(10.0 * torch.log10(1.0 / mse))
def _gauss(size=11, sigma=1.5, device="cpu"):
    c = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]
def ssim(pred, gt):
    ch = pred.shape[1]
    w = _gauss(device=pred.device).repeat(ch, 1, 1, 1)
    f = lambda x: F.conv2d(x, w, groups=ch)                                  
    mu1, mu2 = f(pred), f(gt)
    s1 = f(pred * pred) - mu1 ** 2
    s2 = f(gt * gt) - mu2 ** 2
    s12 = f(pred * gt) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))
    return float(m.mean())
def _dist_to_edges(edges):
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)
def edge_metrics(pred, gt):
    gp, gg = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY), cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    f1s, chs = [], []
    for lo, hi in CANNY:
        ep, eg = cv2.Canny(gp, lo, hi) > 0, cv2.Canny(gg, lo, hi) > 0
        if not ep.any() and not eg.any():
            f1s.append(1.0); chs.append(0.0); continue
        if not ep.any() or not eg.any():
            f1s.append(0.0); chs.append(DIST_CAP); continue
        d_to_gt, d_to_pred = _dist_to_edges(eg), _dist_to_edges(ep)
        prec = float((d_to_gt[ep] <= EDGE_TOL).mean())
        rec = float((d_to_pred[eg] <= EDGE_TOL).mean())
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
        chs.append(0.5 * (float(np.minimum(d_to_gt[ep], DIST_CAP).mean()) + float(np.minimum(d_to_pred[eg], DIST_CAP).mean())))
    return float(np.mean(f1s)), float(np.mean(chs))
def motion_magnitude(f1, f3):
    g1, g3 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY), cv2.cvtColor(f3, cv2.COLOR_RGB2GRAY)
    s = 0.5
    a = cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = cv2.resize(g3, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.linalg.norm(flow, axis=-1) / s
    changed = np.abs(a.astype(np.int16) - b.astype(np.int16)) > 10
    return float(mag[changed].mean()) if changed.any() else 0.0
def _half_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, None, fx=FLOW_S, fy=FLOW_S, interpolation=cv2.INTER_AREA)
def _flow(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0) / FLOW_S
def midpoint_metrics(f1, pred, f3):
    a, p, b = _half_gray(f1), _half_gray(pred), _half_gray(f3)
    mask = np.abs(a.astype(np.int16) - b.astype(np.int16)) > 10
    if not mask.any():
        return float("nan"), float("nan")
    mag = lambda fl: np.linalg.norm(fl, axis=-1)
    f12, f23 = _flow(a, p), _flow(p, b)
    m13 = float(mag(_flow(a, b))[mask].mean())
    if m13 < MIN_MOTION:
        return float("nan"), float("nan")
    m12, m23 = float(mag(f12)[mask].mean()), float(mag(f23)[mask].mean())
    return abs(m12 / m13 - 0.5) + abs(m23 / m13 - 0.5), float(mag(f12 - f23)[mask].mean())
def ensure_motion(split_root, out_path, names):
    old = pd.read_csv(out_path)[["name", "motion_magnitude"]] if out_path.exists() else pd.DataFrame(columns=["name", "motion_magnitude"])
    todo = [n for n in names if n not in set(old["name"])]
    rows = []
    for i, n in enumerate(todo):
        d = os.path.join(split_root, n)
        rows.append({"name": n, "motion_magnitude": motion_magnitude(read_rgb(find_frame(d, "frame1")), read_rgb(find_frame(d, "frame3")))})
        if (i + 1) % 250 == 0:
            print(f"  motion {i + 1}/{len(todo)}", flush=True)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    if len(df) >= 3:
        ranks = df["motion_magnitude"].rank(method="first")
        df["motion_bin"] = pd.qcut(ranks, 3, labels=["Small", "Medium", "Large"]).astype(str)
    else:
        df["motion_bin"] = "Medium"
    df.to_csv(out_path, index=False)
    return df
def write_gt_folder(split_root, split_pred_dir, gt_resize):
    out = Path(split_pred_dir) / "gt"
    out.mkdir(parents=True, exist_ok=True)
    for n in list_triplets(split_root):
        p = out / f"{n}.png"
        if p.exists() and p.stat().st_size > 0:
            continue
        img = load_frame(os.path.join(split_root, n), "frame2", gt_resize)
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
def load_perceptual(device):
    import lpips
    fns = {"lpips": lpips.LPIPS(net="vgg").to(device).eval()}
    try:
        import piq
        fns["dists"] = piq.DISTS(reduction="none").to(device).eval()
    except Exception as e:                                                  
        print(f"DISTS unavailable ({e}); column will be NaN")
    return fns
def to_t(img, device):
    return torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
@torch.no_grad()
def eval_dir(pred_dir, split_root, device, perceptual, gt_resize=None):
    pred_dir = Path(pred_dir)
    files = sorted(pred_dir.glob("*.png"))
    empty = [f.name for f in files if f.stat().st_size == 0]
    if empty:
        raise ValueError(f"{pred_dir}: {len(empty)} empty PNGs (e.g. {empty[0]}). Delete the folder or the empty files and re-run src.infer.")
    rows = []
    for i, f in enumerate(files):
        n = f.stem
        folder = os.path.join(split_root, n)
        pred = read_rgb(f)
        gt = load_frame(folder, "frame2", gt_resize)
        if pred.shape != gt.shape:
            raise ValueError(f"{pred_dir.name}/{f.name} is {pred.shape[0]}x{pred.shape[1]} but the ground truth is "
                             f"{gt.shape[0]}x{gt.shape[1]}. Predictions must match the ground-truth size; delete this "
                             f"folder and regenerate it with src.infer.")
        p, g = to_t(pred, device), to_t(gt, device)
        f1, ch = edge_metrics(pred, gt)
        mr, ms = midpoint_metrics(load_frame(folder, "frame1", gt_resize), pred, load_frame(folder, "frame3", gt_resize))
        rows.append({"name": n, "psnr": psnr(p, g), "ssim": ssim(p, g),
                     "lpips": float(perceptual["lpips"](p * 2 - 1, g * 2 - 1).item()),
                     "dists": float(perceptual["dists"](p, g).item()) if "dists" in perceptual else float("nan"),
                     "edge_f1": f1, "edge_chamfer": ch, "mid_ratio_err": mr, "mid_sym_err": ms})
        if (i + 1) % 250 == 0:
            print(f"  {pred_dir.name}: {i + 1}/{len(files)}", flush=True)
    return pd.DataFrame(rows)
def read_cache(cache, pred_dir, n_png):
    if not cache.exists():
        return None
    df = pd.read_csv(cache)
    newest = max((f.stat().st_mtime for f in pred_dir.glob("*.png")), default=0.0)
    if len(df) != n_png or not set(METRICS) <= set(df.columns) or newest > cache.stat().st_mtime:
        return None
    return df
def boot_ci(vals, rng, n_boot=1000):
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
def split_label(label):
    m = re.match(r"^(.*)__seed(\d+)$", label)
    return (m.group(1), int(m.group(2))) if m else (label, -1)
def summarize(per_sample, per_seed, rng, group_cols=("model",)):
    rows = []
    for key, g in per_sample.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["n"] = len(g)
        for m in METRICS:
            lo, hi = boot_ci(g[m].values, rng)
            row[m], row[m + "_lo"], row[m + "_hi"] = float(g[m].mean()), lo, hi
        rows.append(row)
    out = pd.DataFrame(rows)
    if "model" in group_cols and per_seed["seed"].max() >= 0:
        stds = {}
        for model, g in per_seed[per_seed.seed >= 0].groupby("model"):
            if g.seed.nunique() > 1:
                stds[model] = g.groupby("seed")[METRICS].mean().std()
        for m in METRICS:
            out[m + "_seed_std"] = out["model"].map(lambda k: float(stds[k][m]) if k in stds else np.nan)
    return out
def paired(per_sample, ref, rng):
    rows = []
    r = per_sample[per_sample.model == ref].set_index("name")
    for model, g in per_sample.groupby("model"):
        if model == ref:
            continue
        g = g.set_index("name")
        common = g.index.intersection(r.index)
        row = {"model": model, "ref": ref, "n": len(common)}
        for m in METRICS:
            d = (g.loc[common, m] - r.loc[common, m]).values
            lo, hi = boot_ci(d, rng)
            row[m + "_diff"], row[m + "_lo"], row[m + "_hi"] = float(np.nanmean(d)), lo, hi
        rows.append(row)
    return pd.DataFrame(rows)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--split", default="test_2k_540p")
    ap.add_argument("--pred-root", default="./outputs/preds")
    ap.add_argument("--out-root", default="./eval_results")
    ap.add_argument("--ref", default="average")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--match-split", default=None)
    ap.add_argument("--add-gt", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_root = os.path.join(args.data_root, args.split)
    out_dir = Path(args.out_root) / args.split
    (out_dir / "per_sample").mkdir(parents=True, exist_ok=True)
    gt_resize = resolve_size(args.data_root, args.split, args.match_split)
    rng = np.random.default_rng(args.seed)
    split_pred = Path(args.pred_root) / args.split
    split_pred.mkdir(parents=True, exist_ok=True)
    if args.add_gt:
        write_gt_folder(split_root, split_pred, gt_resize)
    pred_dirs = sorted(d for d in split_pred.iterdir() if d.is_dir())
    if args.only:
        pred_dirs = [d for d in pred_dirs if d.name in args.only]
    if not pred_dirs:
        raise SystemExit(f"No prediction folders found under {split_pred}")
    perceptual = load_perceptual(device)
    frames = []
    for d in pred_dirs:
        cache = out_dir / "per_sample" / f"{d.name}.csv"
        n_png = len(list(d.glob("*.png")))
        df = None if args.recompute else read_cache(cache, d, n_png)
        if df is None:
            print(f"Evaluating {d.name} ({n_png} images)", flush=True)
            df = eval_dir(d, split_root, device, perceptual, gt_resize)
            df.to_csv(cache, index=False)
        model, seed = split_label(d.name)
        df = df.copy()
        df["model"], df["seed"] = model, seed
        frames.append(df)
    per_seed = pd.concat(frames, ignore_index=True)
    per_sample = per_seed.groupby(["model", "name"])[METRICS].mean().reset_index()                           
    motion = ensure_motion(split_root, out_dir / "motion.csv", sorted(per_sample["name"].unique()))
    per_sample = per_sample.merge(motion[["name", "motion_bin"]], on="name", how="left")
    summary = summarize(per_sample, per_seed, rng)
    summary.to_csv(out_dir / "summary.csv", index=False)
    by_motion = summarize(per_sample.dropna(subset=["motion_bin"]), per_seed, rng, group_cols=("model", "motion_bin"))
    by_motion.to_csv(out_dir / "by_motion.csv", index=False)
    if args.ref in set(per_sample.model):
        paired(per_sample, args.ref, rng).to_csv(out_dir / f"paired_vs_{args.ref}.csv", index=False)
    print("\n" + summary[["model", "n"] + METRICS].round(4).to_string(index=False))
    print(f"\nWrote results to {out_dir}")
if __name__ == "__main__":
    main()
