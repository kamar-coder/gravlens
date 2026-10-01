#!/usr/bin/env python3
"""Build a labels CSV from the Galaxy Zoo DECaLS volunteer catalog.

The exact column names for the strong-lens question are documented in
`schema.md` (downloaded with the data). Steps:

  1. Find the column:  python scripts/build_gzd_labels.py --parquet <p> --list_cols
  2. Build labels:     python scripts/build_gzd_labels.py --parquet <p> \
                         --images_dir data/gzd/images --yes_col <COLUMN> \
                         --out data/gzd/labels.csv

The image on disk lives at <images_dir>/<iauname[:4]>/<iauname>.png
(Galaxy Zoo DECaLS naming convention).
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--images_dir", default=None,
                    help="root dir containing the extracted GZD PNGs")
    ap.add_argument("--out", default="gzd_labels.csv")
    ap.add_argument("--list_cols", action="store_true",
                    help="print columns matching --match and exit")
    ap.add_argument("--match", default="lens")
    ap.add_argument("--yes_col", default=None,
                    help="volunteer vote-fraction column (0..1) for 'is a strong lens'")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--iauname_col", default="iauname")
    args = ap.parse_args()

    if args.list_cols:
        cols = pd.read_parquet(args.parquet).columns
        for c in cols:
            if re.search(args.match, c, re.I):
                print(c)
        return

    if not args.yes_col:
        sys.exit("Provide --yes_col. Find it first with --list_cols.")

    df = pd.read_parquet(args.parquet, columns=[args.iauname_col, args.yes_col])
    df = df.dropna(subset=[args.yes_col])
    df["label"] = (df[args.yes_col] >= args.thresh).astype(int)
    if args.images_dir:
        root = Path(args.images_dir)
        df["path"] = df[args.iauname_col].apply(
            lambda n: str(root / str(n)[:4] / f"{n}.png"))
    else:
        df["path"] = df[args.iauname_col]
    out = df[[args.iauname_col, "path", "label"]]
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows -> {args.out}")
    print(f"positive (lens): {int(out.label.sum())}  "
          f"negative (no lens): {int((1 - out.label).sum())}")


if __name__ == "__main__":
    main()
