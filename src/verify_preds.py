import argparse
import glob
import os
import sys
from PIL import Image
from src.data.dataset import find_frame, list_triplets, resolve_size
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--pred-root", default="./outputs/preds")
    ap.add_argument("--split", default="test_2k_540p")
    ap.add_argument("--expect", type=int, default=0)
    ap.add_argument("--match-split", default=None)
    args = ap.parse_args()
    split_root = os.path.join(args.data_root, args.split)
    names = list_triplets(split_root)
    match = resolve_size(args.data_root, args.split, args.match_split)
    if match is not None:
        th, tw = match
        gt = {n: (tw, th) for n in names}                       
    else:
        gt = {n: Image.open(find_frame(os.path.join(split_root, n), "frame2")).size for n in names}          
    failed = False
    for folder in sorted(glob.glob(os.path.join(args.pred_root, args.split, "*"))):
        files = sorted(glob.glob(folder + "/*.png"))
        empty = bad = wrong = unknown = 0
        for f in files:
            n = os.path.splitext(os.path.basename(f))[0]
            if os.path.getsize(f) == 0:
                empty += 1
                continue
            try:
                size = Image.open(f).size
            except Exception:
                bad += 1
                continue
            if n not in gt:
                unknown += 1
            elif size != gt[n]:
                wrong += 1
        short = bool(args.expect) and len(files) != args.expect
        ok = not (empty or bad or wrong or unknown or short)
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {os.path.basename(folder):26s} files={len(files)} empty={empty} unreadable={bad} "
              f"wrong_size={wrong} unknown_name={unknown}" + (f" (expected {args.expect})" if short else ""))
    sys.exit(1 if failed else 0)
if __name__ == "__main__":
    main()
