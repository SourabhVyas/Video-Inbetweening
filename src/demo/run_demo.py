import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np
from src.demo.plan import plan_gap, tz
from src.demo.shots import (build_shots, dedupe, detect_cuts, list_clips, read_clip, save_cut_previews, small_gray)
SIMPLE = ("hold", "average")
def to_tensor(imgs, device):
    import torch
    return torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
def to_u8(x):
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
def sample_frames(frames, file_fps, src_fps):
    n = len(frames)
    k_max = int(np.floor((n - 1) * src_fps / file_fps + 1e-9))
    idx = [min(n - 1, int(round(k * file_fps / src_fps))) for k in range(k_max + 1)]
    return [frames[i] for i in idx], idx
def get_val(gap, pos):
    if pos == 0:
        return gap["A"]
    if pos == gap["grid"]:
        return gap["B"]
    return gap["vals"][pos]
def render_shot(frames, shot, interp, ratio, batch_size, base_seed, max_levels, device):
    idx = shot["frames"]
    gaps = []
    for j in range(len(idx) - 1):
        n = max(1, int(round((idx[j + 1] - idx[j]) * ratio)))
        k, grid, targets, need = plan_gap(n, max_levels)
        gaps.append({"A": frames[idx[j]], "B": frames[idx[j + 1]], "k": k, "grid": grid, "targets": targets, "need": need, "vals": {}})
    for lvl in range(1, max([g["k"] for g in gaps], default=0) + 1):
        items = [(gi, p) for gi, g in enumerate(gaps) for p in sorted(g["need"]) if g["k"] - tz(p) == lvl]
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            left = [get_val(gaps[gi], p - (p & -p)) for gi, p in chunk]
            right = [get_val(gaps[gi], p + (p & -p)) for gi, p in chunk]
            out = interp(to_tensor(left, device), to_tensor(right, device), seeds=[base_seed + lvl] * len(chunk))
            for (gi, p), img in zip(chunk, to_u8(out)):
                gaps[gi]["vals"][p] = img
    out_frames = []
    for g in gaps:
        out_frames.append(g["A"])
        out_frames.extend(get_val(g, pos) for pos in g["targets"])
    hold = max(1, int(round((shot["end"] - idx[-1]) * ratio)))
    out_frames.extend([frames[idx[-1]]] * hold)
    return out_frames
def compose(paths, labels, out_path, fps, col_h=360):
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    writer = None
    while True:
        cols = []
        for cap, label in zip(caps, labels):
            ok, fr = cap.read()
            if not ok:
                cols = None
                break
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (int(round(w * col_h / h / 2)) * 2, col_h), interpolation=cv2.INTER_AREA)
            cv2.putText(fr, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cols.append(fr)
        if cols is None:
            break
        row = np.hstack(cols)
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (row.shape[1], row.shape[0]))
        writer.write(row)
    for c in caps:
        c.release()
    if writer:
        writer.release()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="./demo_clips")
    ap.add_argument("--out", default="./outputs/demo")
    ap.add_argument("--models", nargs="+", default=["hold", "average", "unet", "dit_concat", "dit_xattn"])
    ap.add_argument("--out-fps", type=float, default=48.0)
    ap.add_argument("--src-fps", type=float, default=None)
    ap.add_argument("--in-fps", type=float, default=None)
    ap.add_argument("--proc-height", type=int, default=540)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-levels", type=int, default=4)
    ap.add_argument("--dup-thr", type=float, default=1.0)
    ap.add_argument("--cut-thr", type=float, default=40.0)
    ap.add_argument("--cut-ratio", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-clips", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    clips = list_clips(args.clips)
    if args.limit_clips:
        clips = clips[:args.limit_clips]
    print(f"{len(clips)} clips found in {args.clips}")
    interps = {}
    device = None
    if not args.analyze_only:
        from src.interp import MidpointInterpolator
        from src.utils import enable_tf32, get_device
        from src.vae import load_vae
        device = get_device()
        enable_tf32()
        vae = load_vae(device) if any("dit_concat" in m for m in args.models) else None
        for m in args.models:
            if m in SIMPLE:
                interps[m] = MidpointInterpolator(m, device, ckpt=None, steps=args.steps)
                continue
            ck = f"runs/{m}/final_ema.pt"
            if not os.path.exists(ck):
                ck = f"runs/{m}/latest.pt"
            if not os.path.exists(ck):
                print(f"WARNING: no checkpoint for '{m}' under runs/{m}/; skipping it")
                continue
            interps[m] = MidpointInterpolator(m, device, ckpt=ck, steps=args.steps, vae=vae)
    for clip in clips:
        name = clip.stem if clip.is_file() else clip.name
        out_dir = Path(args.out) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "done.txt").exists():
            print(f"[{name}] already done, skipping")
            continue
        frames, file_fps = read_clip(clip, args.proc_height)
        if not frames:
            print(f"[{name}] skipped (no frames)")
            continue
        if clip.is_dir():
            file_fps = args.in_fps                        
        n_file_frames = len(frames)
        if args.src_fps and file_fps and args.src_fps < file_fps * 0.999:
            frames, _ = sample_frames(frames, file_fps, args.src_fps)                                                     
            src_fps = args.src_fps
        elif args.src_fps and file_fps and args.src_fps > file_fps * 1.001:
            print(f"[{name}] --src-fps {args.src_fps} is above the file's {file_fps:.2f} fps; using every frame at {file_fps:.2f} fps")
            src_fps = file_fps
        else:
            src_fps = args.src_fps or file_fps                                                                
        if not src_fps:
            print(f"[{name}] skipped (unknown fps; pass --src-fps, and --in-fps for a frame folder)")
            continue
        small = small_gray(frames)
        keep, dup_diffs = dedupe(small, args.dup_thr)
        cuts, uniq_diffs = detect_cuts(small, keep, args.cut_thr, args.cut_ratio)
        shots = build_shots(len(frames), keep, cuts)
        ratio = args.out_fps / src_fps
        gaps = np.diff(keep).tolist()
        report = {"clip": name, "file_frames": n_file_frames, "file_fps": file_fps, "frames": len(frames), "src_fps": src_fps,
                  "out_fps": args.out_fps, "unique_frames": len(keep),
                  "duplicate_frames": len(frames) - len(keep), "shots": len(shots),
                  "cut_at_frames": [keep[j + 1] for j in cuts], "gap_histogram": {int(g): gaps.count(g) for g in sorted(set(gaps))},
                  "unique_diff_quantiles": {q: float(np.quantile(uniq_diffs, q)) for q in (0.5, 0.9, 0.99, 1.0)} if uniq_diffs else {},
                  "dup_diff_quantiles": {q: float(np.quantile(dup_diffs, q)) for q in (0.1, 0.5, 0.9)}}
        with open(out_dir / "report.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"[{name}] {n_file_frames} file frames -> {len(frames)} sampled at {src_fps:g} fps -> {len(keep)} unique, "
              f"{len(shots)} shots, cuts at {report['cut_at_frames']}", flush=True)
        save_cut_previews(frames, keep, cuts, out_dir / "cuts")
        if args.analyze_only:
            continue
        h, w = frames[0].shape[:2]
        video_paths, labels = [], []
        for mname, interp in interps.items():
            vp = out_dir / f"{mname}.mp4"
            writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), args.out_fps, (w, h))
            for shot in shots:
                for fr in render_shot(frames, shot, interp, ratio, args.batch_size, args.seed, args.max_levels, device):
                    writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
            video_paths.append(vp)
            labels.append(mname)
            print(f"  wrote {vp}", flush=True)
        if len(video_paths) > 1:
            compose(video_paths, labels, out_dir / "compare.mp4", args.out_fps)
        (out_dir / "done.txt").write_text("ok")
if __name__ == "__main__":
    main()
