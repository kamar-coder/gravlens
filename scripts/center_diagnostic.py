#!/usr/bin/env python3
"""Diagnose the off-center hypothesis behind PolarNet v1's sim->real gap.

PolarNet v1 polar-resamples around the IMAGE CENTER. Silver sims are centered
by construction; real cutouts may not be. Measure the flux-centroid offset from
the image center (0 = centered, 1 = at the edge) for:
  - Silver sims (lensed)         -> expect ~0
  - real lenses (Euclid+CASTLES) -> ?
  - GZD field galaxies           -> ?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_2d, arcsinh_normalize


def centroid_offset(img: np.ndarray) -> float:
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    I = np.maximum(img, 0.0) + 1e-3
    cy = float((I * yy).sum() / I.sum())
    cx = float((I * xx).sum() / I.sum())
    # normalized: 0 = centered, 1 = at the half-size edge
    return float(np.hypot(cx - (W - 1) / 2.0, cy - (H - 1) / 2.0) / (min(H, W) / 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/real_labels.csv")
    ap.add_argument("--silver_subset", default="data/silver/pristine_bright")
    ap.add_argument("--out_dir", default="results/center_diag")
    ap.add_argument("--n_silver", type=int, default=300)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    offs_pos, offs_neg = [], []
    for _, r in df.iterrows():
        o = centroid_offset(arcsinh_normalize(load_2d(r["path"])))
        (offs_pos if r["label"] == 1 else offs_neg).append(o)

    images = np.load(Path(args.silver_subset) / "images.npy", mmap_mode="r")
    lensed = np.load(Path(args.silver_subset) / "lensed.npy").astype(bool)
    idx = np.flatnonzero(lensed)[: args.n_silver]
    offs_silver = [centroid_offset(arcsinh_normalize(images[i])) for i in idx]

    summary = {
        "real_lens_mean_offset": round(float(np.mean(offs_pos)), 4),
        "real_lens_median_offset": round(float(np.median(offs_pos)), 4),
        "gzd_neg_mean_offset": round(float(np.mean(offs_neg)), 4),
        "silver_lens_mean_offset": round(float(np.mean(offs_silver)), 4),
        "silver_lens_median_offset": round(float(np.median(offs_silver)), 4),
        "n_real_lens": len(offs_pos),
        "n_gzd": len(offs_neg),
        "n_silver": len(offs_silver),
    }
    print(json.dumps(summary, indent=2))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
