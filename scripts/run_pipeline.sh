#!/usr/bin/env bash
# Full-pipeline entry point. Run ON THE POD, inside tmux:
#   tmux new-session -d -s lens 'bash scripts/run_pipeline.sh 2>&1 | tee pipeline.log'
#
# Step 1 (download) is automatic. The remaining steps depend on the exact
# on-disk layout of each dataset, so they are printed as ready-to-run commands
# with sensible defaults. Fill in paths after a quick look at the downloaded data.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
DATA="${DATA_ROOT:-/workspace/gravlens/data}"
echo "repo root: $ROOT"
echo "data root: $DATA"

echo ""
echo "==> 1) Download all data (Euclid, CASTLES, GZD; Bologna see note)"
bash scripts/download_data.sh

echo ""
echo "==> Next steps (run after checking on-disk layout):"
cat <<EOF

  # --- Galaxy Zoo DECaLS: extract images, build labels, preprocess ---
  cd "$DATA/gzd"
  for i in 1 2 3 4; do unzip -q gz_decals_dr5_png_part\${i}.zip; done

  python scripts/build_gzd_labels.py --parquet "$DATA/gzd/gz_decals_volunteers_5.parquet" --list_cols
  #   (find the strong-lens vote column, then:)
  python scripts/build_gzd_labels.py --parquet "$DATA/gzd/gz_decals_volunteers_5.parquet" \\
      --images_dir "$DATA/gzd/images" --yes_col <COLUMN> --out "$DATA/gzd/labels.csv"

  python scripts/preprocess.py --labels_csv "$DATA/gzd/labels.csv" \\
      --out_dir "$DATA/gzd/shards" --size 224 --workers 16

  # --- Bologna (simulated): preprocess ---
  python scripts/preprocess.py --pos_dir "$DATA/bologna/<lens_dir>" \\
      --neg_dir "$DATA/bologna/<nonlens_dir>" --out_dir "$DATA/bologna/shards" --size 101

  # --- Stage 1: train on simulated ---
  python scripts/train.py --data_dir "$DATA/bologna/shards" --model resnet18 \\
      --epochs 30 --batch_size 128 --out_dir results/stage1

  # --- Stage 2: fine-tune on real (head only, then unfreeze) ---
  python scripts/train.py --data_dir "$DATA/gzd/shards" --model resnet18 \\
      --resume_from results/stage1/best.pt --freeze_backbone \\
      --epochs 8 --lr 1e-3 --out_dir results/stage2a

  python scripts/train.py --data_dir "$DATA/gzd/shards" --model resnet18 \\
      --resume_from results/stage2a/best.pt --epochs 10 --lr 1e-4 \\
      --out_dir results/stage2b

  # --- Evaluate ---
  python scripts/evaluate.py --checkpoint results/stage2b/best.pt \\
      --data_dir "$DATA/gzd/shards" --out_dir results/eval_gzd
EOF
