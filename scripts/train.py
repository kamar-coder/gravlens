#!/usr/bin/env python3
"""Train a lens / no-lens classifier on preprocessed shards.

Usage (run from repo root):
  # Stage 1: simulated data, clean labels
  python scripts/train.py --data_dir data/bologna/shards --model resnet18 \
      --epochs 30 --batch_size 128 --out_dir results/stage1

  # Stage 2a: fine-tune only the head on real data
  python scripts/train.py --data_dir data/gzd/shards --model resnet18 \
      --resume_from results/stage1/best.pt --freeze_backbone \
      --epochs 8 --lr 1e-3 --out_dir results/stage2a

  # Stage 2b: unfreeze, low learning rate
  python scripts/train.py --data_dir data/gzd/shards --model resnet18 \
      --resume_from results/stage2a/best.pt --epochs 10 --lr 1e-4 \
      --out_dir results/stage2b

Everything runs with AMP by default; checkpoints + metrics are saved each epoch.
"""
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ShardDataset, augment
from src.model import get_model, freeze_backbone
from src.metrics import compute_metrics


def load_split_counts(data_dir):
    n = n_pos = 0
    for f in sorted(Path(data_dir).glob("shard_*_y.npy")):
        y = np.load(f, mmap_mode="r")
        n += int(len(y))
        n_pos += int(y.sum())
    return n, n_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="shard root with train/val/test/")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--resume_from", default=None, help="path to last.pt/best.pt")
    ap.add_argument("--out_dir", default="results/stage1")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true",
                    help="train from scratch (no ImageNet weights)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.data_dir)
    info = json.load(open(root / "info.json"))
    size = int(info.get("size", 224))

    train_ds = ShardDataset(root / "train", repeat3=True)
    val_ds = ShardDataset(root / "val", repeat3=True)

    model = get_model(args.model,
                      pretrained=(args.resume_from is None and not args.no_pretrained),
                      image_size=size).to(device)
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model"])

    if args.freeze_backbone:
        params = freeze_backbone(model)
    else:
        params = model.parameters()

    n, n_pos = load_split_counts(root / "train")
    pos_weight = torch.tensor([(n - n_pos) / max(n_pos, 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    use_amp = (not args.no_amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = {"pr_auc": -1.0, "epoch": -1}

    print(f"device={device} model={args.model} size={size} "
          f"train_n={n} train_pos={n_pos} pos_weight={float(pos_weight):.0f}")

    for ep in range(args.epochs):
        model.train()
        tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True)
        t0, run_loss, nb = time.time(), 0.0, 0
        for x, y in tl:
            x = augment(x).to(device)
            y = y.float().to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x).squeeze(1)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            nb += 1
        sched.step()
        train_loss = run_loss / max(nb, 1)

        model.eval()
        ys, ps = [], []
        vl = DataLoader(val_ds, batch_size=args.batch_size * 2,
                        num_workers=args.num_workers)
        with torch.no_grad():
            for x, y in vl:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x.to(device)).squeeze(1)
                ps.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(y.numpy())

        m = compute_metrics(np.concatenate(ys), np.concatenate(ps))
        m.update({"epoch": ep, "train_loss": round(train_loss, 4),
                  "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)})
        history.append(m)
        print(f"ep {ep:02d} loss {train_loss:.4f} | val AUC {m['roc_auc']:.4f} "
              f"PR {m['pr_auc']:.4f} rec@0.01 {m['recall@0.01']:.4f} ({m['sec']}s)")

        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(),
                "args": vars(args), "metrics": m}
        torch.save(ckpt, out / "last.pt")
        if m["pr_auc"] > best["pr_auc"]:
            best = m
            torch.save(ckpt, out / "best.pt")
        json.dump(history, open(out / "history.json", "w"), indent=2)

        if ep - best["epoch"] >= args.patience:
            print("early stop")
            break

    print("BEST:", {k: best[k] for k in ("epoch", "roc_auc", "pr_auc", "recall@0.01")})
    print("saved ->", out)


if __name__ == "__main__":
    main()
