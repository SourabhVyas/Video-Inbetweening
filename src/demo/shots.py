import math
from pathlib import Path
import cv2
import numpy as np
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
IMG_EXT = {".png", ".jpg", ".jpeg"}
def list_clips(root):
    clips = []
    for p in sorted(Path(root).iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXT:
            clips.append(p)
        elif p.is_dir() and any(c.suffix.lower() in IMG_EXT for c in p.iterdir()):
            clips.append(p)                    
    return clips
def _fit_even(img_bgr, proc_h):
    h, w = img_bgr.shape[:2]
    nh, nw = (h, w) if h <= proc_h else (proc_h, int(round(w * proc_h / h)))
    nh, nw = nh - nh % 2, nw - nw % 2
    if (nh, nw) != (h, w):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
def read_clip(path, proc_height=540):
    path = Path(path)
    frames, fps = [], None
    if path.is_dir():
        for f in sorted(x for x in path.iterdir() if x.suffix.lower() in IMG_EXT):
            frames.append(_fit_even(cv2.imread(str(f)), proc_height))
    else:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(_fit_even(fr, proc_height))
        cap.release()
    return frames, fps
def small_gray(frames, size=(128, 72)):
    return [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
def mad(a, b):
    return float(np.mean(np.abs(a - b)))
def dedupe(small, thr):
    keep, diffs = [0], [0.0]
    for i in range(1, len(small)):
        d = mad(small[i], small[keep[-1]])
        diffs.append(d)
        if d >= thr:
            keep.append(i)
    return keep, diffs
def unique_diffs(small, keep):
    return [mad(small[keep[j + 1]], small[keep[j]]) for j in range(len(keep) - 1)]
def detect_cuts(small, keep, cut_thr, ratio, win=5):
    d = unique_diffs(small, keep)
    cuts = []
    for j, dj in enumerate(d):
        neigh = [d[k] for k in range(max(0, j - win), min(len(d), j + win + 1)) if k != j]
        med = float(np.median(neigh)) if neigh else 0.0
        if dj > cut_thr and dj > ratio * max(med, 1.0):
            cuts.append(j)
    return cuts, d
def build_shots(n_frames, keep, cuts):
    cutset, shots, cur = set(cuts), [], [keep[0]]
    for j in range(len(keep) - 1):
        if j in cutset:
            shots.append(cur)
            cur = [keep[j + 1]]
        else:
            cur.append(keep[j + 1])
    shots.append(cur)
    return [{"frames": s, "end": shots[i + 1][0] if i + 1 < len(shots) else n_frames} for i, s in enumerate(shots)]
def save_cut_previews(frames, keep, cuts, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for j in cuts:
        a, b = frames[keep[j]], frames[keep[j + 1]]
        s = 270 / a.shape[0]
        pair = np.hstack([cv2.resize(a, None, fx=s, fy=s), cv2.resize(b, None, fx=s, fy=s)])
        cv2.imwrite(str(out_dir / f"cut_before_frame_{keep[j + 1]:05d}.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
