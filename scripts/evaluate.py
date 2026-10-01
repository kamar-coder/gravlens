#!/usr/bin/env python3
"""Evaluate a trained model.

Two modes:
  1) On preprocessed test shards:
       python scripts/evaluate.py --checkpoint results/stage1/best.pt \
           --data_dir data/bologna/shards --out_dir results/eval_stage1

  2) Zero-shot on raw real images (Euclid / CASTLES), via a CSV `path,label`:
       python scripts/evaluate.py --checkpoint results/stage2b/best.pt \
           --eval_csv data/euclid/eval.csv --size 224 --out_dir results/eval_real

Writes metrics.json, probs.npz, and (if matplotlib available) roc.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ShardDataset, load_2d, resize_center, arcsinh_normalize
from src.model import get_model
from src.metrics import compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--data_dir", default=None, help="shard root; uses test/ split")
    ap.add_argument("--eval_csv", default=None, help="raw-image CSV: path,label")
    ap.add_argument("--out_dir", default="results/eval")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    if not args.data_dir and not args.eval_csv:
        sys.exit("Provide --data_dir or --eval_csv")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = get_model(args.model, pretrained=False, image_size=args.size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ys, ps = [], []
    with torch.no_grad():
        if args.eval_csv:
            import pandas as pd
            df = pd.read_csv(args.eval_csv)
            for i in range(0, len(df), args.batch_size):
                batch = df.iloc[i:i + args.batch_size]
                xs = []
                for p in batch["path"]:
                    x = load_2d(p)
                    x = resize_center(x, args.size)
                    x = arcsinh_normalize(x)
                    x = np.repeat(x[None, ...], 3, axis=0)
                    xs.append(x)
                xb = torch.from_numpy(np.stack(xs)).to(device)
                logits = model(xb).squeeze(1)
                ps.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(batch["label"].to_numpy())
        else:
            ds = ShardDataset(Path(args.data_dir) / "test", repeat3=True)
            dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
            for x, y in dl:
                logits = model(x.to(device)).squeeze(1)
                ps.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(y.numpy())

    y = np.concatenate(ys)
    p = np.concatenate(ps)
    m = compute_metrics(y, p)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    np.savez(out / "probs.npz", y=y, p=p)
    print(json.dumps(m, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y, p)
        plt.figure()
        plt.plot(fpr, tpr, lw=2)
        plt.plot([0, 1], [0, 1], "--", c="gray")
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
        plt.title(f"ROC — AUC {m['roc_auc']:.4f}")
        plt.savefig(out / "roc.png", dpi=120)
        print("saved roc.png ->", out / "roc.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
