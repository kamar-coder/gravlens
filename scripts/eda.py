#!/usr/bin/env python3
"""Exploratory Data Analysis (EDA) — understand the data BEFORE choosing a model.

Produces, into --out_dir:
  summary.json       counts, imbalance, per-class pixel statistics
  montage_pos.png    grid of lens examples (arcsinh-stretched, human-inspectable)
  montage_neg.png    grid of non-lens examples
  report.md          a human-readable interpretation of the data's nature

Input modes:
  A) --pos_dir / --neg_dir        every file in the dir is one sample
  B) --labels_csv                 CSV with columns: path,label

Example:
  python scripts/eda.py --labels_csv data/gzd/labels.csv \
      --out_dir results/eda_gzd --max_montage 36 --workers 32
"""
import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_2d, resize_center, arcsinh_normalize, iter_image_files


def collect(args):
    if args.pos_dir and args.neg_dir:
        recs = []
        for d, lab in ((args.pos_dir, 1), (args.neg_dir, 0)):
            recs += [(str(p), lab) for p in iter_image_files(d)]
        return recs
    if args.labels_csv:
        import pandas as pd
        df = pd.read_csv(args.labels_csv)
        return [(str(r["path"]), int(r["label"])) for _, r in df.iterrows()]
    sys.exit("Provide --labels_csv or both --pos_dir and --neg_dir")


def _stats(job):
    path, lab = job
    try:
        x = load_2d(path).astype(np.float32)
    except Exception:
        return None
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    p99 = float(np.percentile(x, 99.0))
    p1 = float(np.percentile(x, 1.0))
    return {
        "path": path, "label": int(lab), "shape": list(x.shape),
        "median": med, "mad": mad, "p99": p99, "p1": p1,
        "dyn_range": (p99 - p1) / (mad + 1e-6),
    }


def make_montage(recs, out_path, size=128, n=36):
    if not recs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    random.seed(0)
    sample = random.sample(recs, min(n, len(recs)))
    cols = 6
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, sample):
        path = r["path"]
        try:
            x = resize_center(load_2d(path), size)
            x = arcsinh_normalize(x)
            ax.imshow(x, cmap="gray", vmin=-3, vmax=3)
        except Exception:
            pass
        ax.axis("off")
    for ax in axes[len(sample):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()


def fmt(v):
    return "—" if v is None else f"{v:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos_dir")
    ap.add_argument("--neg_dir")
    ap.add_argument("--labels_csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default=None, help="label for the report title")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_montage", type=int, default=36)
    ap.add_argument("--sample", type=int, default=0,
                    help="subsample N images for stats (0 = all)")
    args = ap.parse_args()

    recs = collect(args)
    if args.sample > 0 and len(recs) > args.sample:
        random.seed(0)
        recs = random.sample(recs, args.sample)
    print(f"analyzing {len(recs)} images ({args.workers} workers)...")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = [r for r in ex.map(_stats, recs, chunksize=64) if r is not None]

    by_class = {0: [], 1: []}
    for r in results:
        by_class[r["label"]].append(r)

    def agg(rows):
        if not rows:
            return None
        return {k: float(np.median([r[k] for r in rows]))
                for k in ("median", "mad", "p99", "p1", "dyn_range")}

    n_pos, n_neg = len(by_class[1]), len(by_class[0])
    summary = {
        "n_total": len(results),
        "n_lens": n_pos,
        "n_no_lens": n_neg,
        "imbalance_1_in": round(n_neg / max(n_pos, 1), 1),
        "lens_fraction": round(n_pos / max(len(results), 1), 4),
        "image_shapes": sorted({tuple(r["shape"]) for r in results})[:10],
        "pixel_stats_lens": agg(by_class[1]),
        "pixel_stats_no_lens": agg(by_class[0]),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)

    make_montage(by_class[1], out / "montage_pos.png", n=args.max_montage)
    make_montage(by_class[0], out / "montage_neg.png", n=args.max_montage)

    # --- human-readable report ---
    name = args.name or Path(args.out_dir).name
    ps = summary["pixel_stats_lens"] or {}
    ns = summary["pixel_stats_no_lens"] or {}
    lines = [f"# EDA report — {name}", ""]
    lines += [f"- **Total images:** {summary['n_total']:,}",
              f"- **Lens (positive):** {n_pos:,} ({summary['lens_fraction']:.1%})",
              f"- **No-lens (negative):** {n_neg:,}",
              f"- **Imbalance:** ~1 lens per {summary['imbalance_1_in']:.0f} galaxies",
              f"- **Image shapes seen:** {summary['image_shapes']}", ""]
    lines += ["## Pixel statistics (raw units, class median)", "",
              "| class | median flux | MAD (noise) | p99 (bright) | dynamic range |",
              "|---|---|---|---|---|",
              f"| lens | {fmt(ps.get('median'))} | {fmt(ps.get('mad'))} | {fmt(ps.get('p99'))} | {fmt(ps.get('dyn_range'))} |",
              f"| no-lens | {fmt(ns.get('median'))} | {fmt(ns.get('mad'))} | {fmt(ns.get('p99'))} | {fmt(ns.get('dyn_range'))} |", ""]

    lines += ["## What the numbers suggest", ""]
    if n_pos and n_neg and ps and ns:
        if ps["median"] > ns["median"] * 1.2:
            lines += ["- Lenses are **brighter on average** than non-lenses (higher median flux)."]
        elif ns["median"] > ps["median"] * 1.2:
            lines += ["- Lenses are **fainter on average** than non-lenses."]
        else:
            lines += ["- Lens and non-lens images have **similar overall brightness** — the signal is in *structure*, not total flux."]
        if ps["dyn_range"] > ns["dyn_range"] * 1.2:
            lines += ["- Lenses have **higher dynamic range** (more contrast between bright arcs and background)."]
        elif ns["dyn_range"] > ps["dyn_range"] * 1.2:
            lines += ["- Non-lenses have **higher dynamic range** — beware confusing bright galaxy cores with arcs."]
        else:
            lines += ["- Dynamic range is similar between classes — a simple brightness threshold will NOT separate them."]
    lines += [
        "",
        "## Open questions this raises (answer these before choosing a model)",
        "",
        "1. **Sim→real gap** — does a model trained on Bologna still find real lenses? (run the transfer baseline)",
        "2. **Imbalance handling** — with 1 lens per ~" + f"{summary['imbalance_1_in']:.0f}" + " galaxies, which loss/threshold keeps false positives low?",
        "3. **What does the model key on?** — arcs/rings vs. galaxy morphology vs. artifacts (needs saliency maps later)",
        "4. **Is single-band enough?** — Euclid also gives Y/J/H; multi-band may separate arcs from galaxy light.",
        "",
        "> The montage images (`montage_pos.png`, `montage_neg.png`) are for **human inspection** — open them and look for the visual signatures a human astronomer would trust.",
    ]
    (out / "report.md").write_text("\n".join(lines))

    print(f"done -> {out}")
    print(f"  summary.json, montage_pos.png, montage_neg.png, report.md")
    print(f"  imbalance: 1 lens per {summary['imbalance_1_in']:.0f} galaxies")


if __name__ == "__main__":
    main()
