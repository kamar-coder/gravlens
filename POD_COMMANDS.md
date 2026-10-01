# Pod ↔ Mac — Command Cheatsheet

Every command for the whole pipeline, in order. **Mac** = your laptop (command center). **Pod** = the rented GPU machine (all heavy work).

---

## 0. One-time setup (Mac)

```bash
# 1. Add the pod to ~/.ssh/config (see scripts/ssh-config.example), then test:
bash scripts/pod-connect.sh            # uses POD_HOST/POD_PORT env, or
ssh gravlens-pod                       # once the alias is set
```

Get the pod's code onto it (pick one):

```bash
# Option A — git (if repo is public or pod has a deploy key)
ssh gravlens-pod 'git clone https://github.com/<you>/<repo>.git /workspace/gravlens'

# Option B — tar-over-ssh (works even when scp is blocked)
cd "/Users/dishant/Desktop/dar matter"
tar czf - --exclude='.git' --exclude='data' --exclude='results' . \
  | ssh gravlens-pod 'mkdir -p /workspace/gravlens && tar xzf - -C /workspace/gravlens'
```

Install deps on the pod (skip `torch`/`torchvision` if the image already has them):

```bash
ssh gravlens-pod 'cd /workspace/gravlens && pip install -r requirements.txt'
```

---

## 1. Download data (Pod)

```bash
ssh gravlens-pod
cd /workspace/gravlens
tmux new-session -d -s dl 'DATA_ROOT=/workspace/gravlens/data bash scripts/download_data.sh 2>&1 | tee download.log'
tmux attach -t dl          # watch; Ctrl-b d to detach
```

- Euclid + CASTLES + GZD labels download automatically.
- GZD images (104 GB) download in 4 parallel streams and are MD5-verified.
- **Bologna**: set a mirror URL when available:
  ```bash
  BOLOGNA_URL=<mirror-url> bash scripts/download_data.sh
  ```

---

## 2. Prepare Galaxy Zoo DECaLS (Pod)

```bash
cd /workspace/gravlens/data/gzd
for i in 1 2 3 4; do unzip -q gz_decals_dr5_png_part${i}.zip & done; wait   # ~104 GB extracted

# find the strong-lens vote column name
python scripts/build_gzd_labels.py --parquet gz_decals_volunteers_5.parquet --list_cols

# build labels (replace <COLUMN> with the found name)
python scripts/build_gzd_labels.py --parquet gz_decals_volunteers_5.parquet \
    --images_dir /workspace/gravlens/data/gzd/images \
    --yes_col <COLUMN> --out labels.csv
```

---

## 3. Preprocess → shards (Pod)

```bash
# Galaxy Zoo DECaLS (real, 224×224)
python scripts/preprocess.py --labels_csv data/gzd/labels.csv \
    --out_dir data/gzd/shards --size 224 --workers 16

# Bologna (simulated, 101×101) — adjust folder names to the actual archive
python scripts/preprocess.py --pos_dir data/bologna/<lens_dir> \
    --neg_dir data/bologna/<nonlens_dir> \
    --out_dir data/bologna/shards --size 101
```

---

## 4. Train (Pod, in tmux)

```bash
tmux new-session -d -s train 'cd /workspace/gravlens && bash -c "
  python scripts/train.py --data_dir data/bologna/shards --model resnet18 --epochs 30 --batch_size 128 --out_dir results/stage1 && \
  python scripts/train.py --data_dir data/gzd/shards --model resnet18 --resume_from results/stage1/best.pt --freeze_backbone --epochs 8 --lr 1e-3 --out_dir results/stage2a && \
  python scripts/train.py --data_dir data/gzd/shards --model resnet18 --resume_from results/stage2a/best.pt --epochs 10 --lr 1e-4 --out_dir results/stage2b
" 2>&1 | tee train.log'
tmux attach -t train
```

Model choices: `resnet18` (default), `resnet34`, `resnet50`, `efficientnet_b0`, `vit_b16`.
(For `vit_b16` use `--size 224` — ViT needs a size divisible by 16.)

---

## 5. Evaluate (Pod)

```bash
# held-out GZD test split
python scripts/evaluate.py --checkpoint results/stage2b/best.pt \
    --data_dir data/gzd/shards --out_dir results/eval_gzd

# zero-shot on real confirmed lenses (build eval.csv = path,label
#   positives from Euclid/CASTLES, negatives sampled from GZD non-lenses)
python scripts/evaluate.py --checkpoint results/stage2b/best.pt \
    --eval_csv data/euclid/eval.csv --size 224 --out_dir results/eval_real
```

---

## 6. Pull results to Mac

```bash
cd "/Users/dishant/Desktop/dar matter"
POD_ALIAS=gravlens-pod bash scripts/pull_results.sh     # rsync (normal providers)

# RunPod Secure Cloud fallback:
ssh gravlens-pod 'cd /workspace/gravlens && runpodctl send results'   # prints a code
runpodctl receive <code>                                               # run on Mac
```

Your finished artifacts live in `results/`: `best.pt`, `last.pt`, `history.json`, `metrics.json`, `roc.png`.

---

## Golden rules

1. **Everything heavy runs on the pod** — the Mac only edits code, runs commands, and stores results.
2. **Run long jobs in `tmux`** — SSH drops won't kill them.
3. **The dataset lives on the pod / network volume** — it never comes to the Mac and is re-downloadable.
4. **Pull back only `results/`** — small, and that's your real deliverable.
