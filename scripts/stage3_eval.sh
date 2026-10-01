#!/usr/bin/env bash
# Stage 3 — zero-shot evaluation on REAL lenses (Euclid + CASTLES) vs GZD field.
# The honest headline metric: sim->real ROC-AUC / PR-AUC / recall@FPR.
#
# Usage (from repo root):
#   bash scripts/stage3_eval.sh <model> <checkpoint> [size]
# Example:
#   bash scripts/stage3_eval.sh resnet18 results/stage1_resnet18/best.pt 224
#   bash scripts/stage3_eval.sh polarnet  results/stage1_polarnet/best.pt  224
set -u
MODEL="${1:?usage: stage3_eval.sh <model> <checkpoint> [size]}"
CKPT="${2:?}"
SIZE="${3:-224}"
OUT="results/eval_stage3_${MODEL}"

echo "== Stage 3 zero-shot: model=${MODEL} ckpt=${CKPT} size=${SIZE} =="
python scripts/evaluate.py \
  --checkpoint "$CKPT" \
  --model "$MODEL" \
  --eval_csv data/real_labels.csv \
  --size "$SIZE" \
  --out_dir "$OUT" \
  --batch_size 256
echo "== saved -> ${OUT} =="
