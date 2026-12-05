import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
cv2.setNumThreads(0)
def find_frame(folder, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing {stem} in {folder}")
def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Failed to decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
def list_triplets(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
def resolve_size(data_root, split, match_split=None):
    if not match_split:
        return None
    root = os.path.join(data_root, match_split)
    names = list_triplets(root)
    if not names:
        raise FileNotFoundError(f"No triplets under {root} (match_split)")
    return read_rgb(find_frame(os.path.join(root, names[0]), "frame1")).shape[:2]          
class TripletDataset(Dataset):
    def __init__(self, root, limit=0, resize=None, crop=None, augment=False, return_name=True):
        self.root = str(root)
        self.names = list_triplets(self.root)
        if limit:
            self.names = self.names[:limit]
        self.resize = resize                                                            
        self.crop = crop                                                                  
        self.augment = augment
        self.return_name = return_name
    def __len__(self):
        return len(self.names)
    def _crop_flip(self, frames):
        c = self.crop
        H, W = frames[0].shape[:2]
        if H < c or W < c:
            ph, pw = max(0, c - H), max(0, c - W)
            frames = [np.pad(f, ((0, ph), (0, pw), (0, 0)), mode="reflect") for f in frames]
            H, W = frames[0].shape[:2]
        top = int(torch.randint(0, H - c + 1, (1,)))
        left = int(torch.randint(0, W - c + 1, (1,)))
        frames = [f[top:top + c, left:left + c] for f in frames]
        if self.augment and float(torch.rand(1)) < 0.5:
            frames = [f[:, ::-1] for f in frames]
        return frames
    def __getitem__(self, i):
        folder = os.path.join(self.root, self.names[i])
        frames = []
        for k in (1, 2, 3):
            img = read_rgb(find_frame(folder, f"frame{k}"))                   
            if self.resize is not None:
                th, tw = self.resize
                if img.shape[:2] != (th, tw):
                    interp = cv2.INTER_AREA if (tw <= img.shape[1] and th <= img.shape[0]) else cv2.INTER_LINEAR
                    img = cv2.resize(img, (tw, th), interpolation=interp)
            frames.append(img)
        if self.crop:
            frames = self._crop_flip(frames)
        f1, f2, f3 = [torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1).float() / 255.0 for f in frames]
        inputs = torch.cat([f1, f3], dim=0)
        if self.return_name:
            return inputs, f2, self.names[i]
        return inputs, f2
class LatentTripletDataset(Dataset):
    def __init__(self, cache_path, crop=(64, 96), patch_size=2, sample_posterior=True, swap=True):
        self.cache_path = Path(cache_path)
        with open(self.cache_path.with_suffix(".json")) as f:
            self.meta = json.load(f)
        if self.meta["done"] < self.meta["num_samples"]:
            raise RuntimeError(f"Latent cache incomplete ({self.meta['done']}/{self.meta['num_samples']}); re-run the caching step")
        self.Hl, self.Wl = self.meta["shape"][-2:]
        self.p = patch_size
        crop = crop if crop else (self.Hl, self.Wl)
        self.ch, self.cw = (crop, crop) if isinstance(crop, int) else tuple(crop)
        if self.ch > self.Hl or self.cw > self.Wl:
            raise ValueError(f"crop {self.ch}x{self.cw} larger than the cached latent grid {self.Hl}x{self.Wl}")
        if self.ch % patch_size or self.cw % patch_size:
            raise ValueError("crop must be a multiple of the patch size")
        self.sample_posterior, self.swap = sample_posterior, swap
        self._mm = None
    def __len__(self):
        return self.meta["num_samples"]
    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.cache_path, mmap_mode="r")
        p = self.p
        flip = int(torch.randint(0, 2, (1,)))
        py = int(torch.randint(0, (self.Hl - self.ch) // p + 1, (1,)))                            
        px = int(torch.randint(0, (self.Wl - self.cw) // p + 1, (1,)))
        y, x = py * p, px * p
        arr = np.asarray(self._mm[i, flip, :, :, :, y:y + self.ch, x:x + self.cw]).astype(np.float32)                          
        mean, std = torch.from_numpy(arr[:, 0]), torch.from_numpy(arr[:, 1])
        target = mean[1]
        if self.sample_posterior:
            target = target + std[1] * torch.randn_like(target)
        first, second = (2, 0) if (self.swap and float(torch.rand(1)) < 0.5) else (0, 2)
        cond = torch.cat([mean[first], mean[second]], dim=0)
        return cond, target, torch.tensor([py, px], dtype=torch.long)
