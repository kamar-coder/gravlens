#!/usr/bin/env python3
"""Preprocess raw images into float16 shards for fast, RAM-safe training.

Two input modes:
  A) --labels_csv   CSV with columns: path,label[,split]   (split in {train,val,test})
  B) --pos_dir / --neg_dir   every file in the dir is one sample; a stratified
                             train/val/test split is created automatically.

Output:
  <out_dir>/train|val|test/shard_XXXXX_x.npy  (float16, N x size x size)
  <out_dir>/train|val|test/shard_XXXXX_y.npy  (int8, N)
  <out_dir>/info.json

Run from the repo root. Examples:
  python scripts/preprocess.py --pos_dir data/bologna/lens --neg_dir data/bologna/nonlens \\
      --out_dir data/bologna/shards --size 101
  python scripts/preprocess.py --labels_csv data/gzd/labels.csv \\
      --out_dir data/gzd/shards --size 224 --workers 16
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_2d, resize_center, arcsinh_normalize


def collect(args):
    if args.pos_dir and args.neg_dir:
        recs = []
        for d, lab in ((args.pos_dir, 1), (args.neg_dir, 0)):
            for f in sorted(Path(d).rglob("*")):
                if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".npy", ".npz",
                                        ".fits", ".fit", ".h5", ".hdf5"}:
                    recs.append((str(f), int(lab)))
        return recs
    if args.labels_csv:
        import pandas as pd
        df = pd.read_csv(args.labels_csv)
        cols = list(df.columns)
        path_col = args.path_col if args.path_col in cols else cols[0]
        label_col = args.label_col if args.label_col in cols else cols[1]
        has_split = args.split_col in cols
        recs = []
        for _, r in df.iterrows():
            s = str(r[args.split_col]) if has_split else None
            recs.append((str(r[path_col]), int(r[label_col]), s))
        return recs
    sys.exit("Provide --labels_csv or both --pos_dir and --neg_dir")


def assign_splits(recs, seed=42):
    """Return dict split -> list[(path, label)]. Uses a `split` column if present,
    otherwise a stratified 70/15/15 split (leak-free: fixed seed)."""
    groups = {"train": [], "val": [], "test": []}
    if any(len(r) == 3 and r[2] for r in recs):
        for r in recs:
            s = r[2] if (len(r) == 3 and r[2] in groups) else "train"
            groups[s].append((r[0], r[1]))
        return groups

    from sklearn.model_selection import train_test_split
    paths = [r[0] for r in recs]
    labs = [r[1] for r in recs]
    idx = np.arange(len(paths))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=labs, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50,
                              stratify=[labs[i] for i in rest], random_state=seed)
    return {
        "train": [(paths[i], labs[i]) for i in tr],
        "val": [(paths[i], labs[i]) for i in va],
        "test": [(paths[i], labs[i]) for i in te],
    }


def _proc(job):
    path, lab, size = job
    x = load_2d(path)
    x = resize_center(x, size)
    x = arcsinh_normalize(x)
    return x.astype(np.float16), int(lab)


def write_split(records, out_dir, size, shard_size, workers):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf_x, buf_y = [], []
    shard = total = npos = 0

    def flush():
        nonlocal shard
        if not buf_x:
            return
        np.save(out_dir / f"shard_{shard:05d}_x.npy", np.stack(buf_x))
        np.save(out_dir / f"shard_{shard:05d}_y.npy", np.asarray(buf_y, dtype=np.int8))
        shard += 1
        buf_x.clear()
        buf_y.clear()

    jobs = ((p, l, size) for p, l in records)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for x, y in ex.map(_proc, jobs, chunksize=32):
            buf_x.append(x)
            buf_y.append(y)
            total += 1
            npos += y
            if len(buf_x) >= shard_size:
                flush()
    flush()
    return total, npos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv")
    ap.add_argument("--pos_dir")
    ap.add_argument("--neg_dir")
    ap.add_argument("--path_col", default="path")
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--split_col", default="split")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--shard_size", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    recs = collect(args)
    print(f"collected {len(recs)} images")
    groups = assign_splits(recs)
    info = {"size": args.size}
    for name in ("train", "val", "test"):
        total, npos = write_split(groups[name], Path(args.out_dir) / name,
                                  args.size, args.shard_size, args.workers)
        info[f"{name}_n"] = total
        info[f"{name}_npos"] = npos
        print(f"  {name}: {total} samples ({npos} positive)")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_dir) / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("done ->", args.out_dir)


if __name__ == "__main__":
    main()
