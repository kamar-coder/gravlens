#!/usr/bin/env python3
"""Convert Silver 2024 .npy arrays into training shards (same format as preprocess.py).

Per subset dir (pristine_bright, sims.15-.5):
  images.npy   (20000, 125, 125)  lens-candidate images
  no_lens.npy  (20000, 125, 125)  pure non-lens images
  lensed.npy   (20000,)           binary label for images (1 = lens, 0 = no lens)

Combined: X = [images; no_lens],  y = [lensed; zeros(len(no_lens))]
Two subsets => 80,000 images (20k lens / 60k no-lens, 1:3).

Applies per-image arcsinh normalization (median-subtract, percentile-scale) to
prevent the flux-vs-PNG leak, then writes float16 shards + info.json.

Example:
  python scripts/prepare_silver.py \
      --subset_dirs data/silver/pristine_bright data/silver/sims.15-.5 \
      --out_dir data/silver/shards
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.model_selection import train_test_split


def normalize_chunk(x: np.ndarray) -> np.ndarray:
    """Vectorized per-image arcsinh normalization."""
    x = x.astype(np.float32)
    med = np.median(x, axis=(1, 2), keepdims=True)
    scale = np.percentile(np.abs(x - med), 90, axis=(1, 2), keepdims=True) + 1e-6
    return np.arcsinh((x - med) / scale).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset_dirs", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard_size", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Xs, ys = [], []
    for d in args.subset_dirs:
        d = Path(d)
        img = np.load(d / "images.npy", mmap_mode="r")
        nolens = np.load(d / "no_lens.npy", mmap_mode="r")
        lensed = np.load(d / "lensed.npy").astype(np.int8)
        print(f"{d.name}: images {img.shape}, no_lens {nolens.shape}, lensed {lensed.shape}")
        Xs.append(np.concatenate([img, nolens], axis=0))
        ys.append(np.concatenate([lensed, np.zeros(len(nolens), dtype=np.int8)]))

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print(f"TOTAL: {len(X)} images — {int(y.sum())} lens / {int((1 - y).sum())} no-lens "
          f"(imbalance 1:{round((1 - y).sum() / max(y.sum(), 1), 1)})")

    idx = np.arange(len(X))
    tr, rest = train_test_split(idx, test_size=0.20, stratify=y, random_state=args.seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=args.seed)

    out = Path(args.out_dir)
    info = {"size": int(X.shape[1]), "source": "silver_2024"}
    for name, sel in (("train", tr), ("val", va), ("test", te)):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        shard = npos = 0
        for s in range(0, len(sel), args.shard_size):
            ci = sel[s:s + args.shard_size]
            np.save(d / f"shard_{shard:05d}_x.npy", normalize_chunk(X[ci]))
            np.save(d / f"shard_{shard:05d}_y.npy", y[ci].astype(np.int8))
            npos += int(y[ci].sum())
            shard += 1
        info[f"{name}_n"] = int(len(sel))
        info[f"{name}_npos"] = int(npos)
        print(f"  {name}: {len(sel)} samples ({npos} positive)")

    json.dump(info, open(out / "info.json", "w"), indent=2)
    print("done ->", out)


if __name__ == "__main__":
    main()
