# Data & Project Overview

**Gravitational Lensing Detection Using Deep Learning** — the complete record of every dataset we downloaded, what preprocessing we did, what we found, and the training plan.

---

## 1. What data we downloaded

| # | Dataset | Source | Type | Size | Count | Status |
|---|---|---|---|---|---|---|
| 1 | **Galaxy Zoo DECaLS** (real field) | Zenodo `10.5281/zenodo.4573248` | Real (DESI Legacy Survey) | 104 GB (4 zips) | **343,128 PNGs** | ✅ downloaded + MD5 + extracted |
| 2 | **"Toward Finding Every Strong Lens"** (Silver 2024) | Zenodo `10.5281/zenodo.11215506` | Simulated | 16.6 GB (2 zips) | **80,000 (125×125)** | ✅ downloaded + MD5 + unzipped |
| 3 | **Euclid Q1 SLDE** (confirmed lenses) | Zenodo `19260200`, `17425610` | Real (space telescope) | ~150 MB | **41 lens systems** | ✅ downloaded + extracted |
| 4 | **CASTLES** (confirmed lenses) | `lweb.cfa.harvard.edu/castles` | Real (HST/radio) | ~355 MB | **137 FITS** | ✅ downloaded + extracted |

**Bologna Lens Finding Challenge** (the original planned simulated set) — official hosts (`metcalf1.difa.unibo.it`, `gravitationallensing.net/SLChallenge`) are both offline. **Replaced by dataset #2** (Silver 2024), which serves the same purpose.

### Real confirmed lenses (held-out test set)
- Euclid Q1: 41 systems (each = `<name>.fits` cutout + lens-modelling files)
- CASTLES: 137 FITS
- **Total real positives: 178** (+ 800 GZD negatives sampled into `real_labels.csv`)

---

## 2. The data strategy (why these four)

```mermaid
flowchart LR
  A[Silver 2024<br/>80k simulated<br/>learn lens geometry] --> B[GZD 343k<br/>real galaxies<br/>domain + negatives]
  B --> C[Euclid + CASTLES<br/>178 confirmed<br/>honest zero-shot test]
```

1. **Silver** — clean, abundant, balanced labels to train the CNN (Stage 1).
2. **GZD** — 343k real galaxies (~99.7% non-lens) to adapt the model to real telescope noise and supply negatives (Stage 2).
3. **Euclid + CASTLES** — expert-confirmed real lenses the model has never seen, for the honest, leak-free evaluation (Stage 3).

---

## 3. Preprocessing (exactly what we do)

| Step | What | Why |
|---|---|---|
| **1. Load** | FITS / PNG / NPY → float array | unify formats |
| **2. Resize** | center-crop → fixed size (Silver 125², GZD 224²) | consistent input |
| **3. Arcsinh normalize** | per-image: `arcsinh((x − median) / percentile90)` | compress huge dynamic range; makes faint arcs visible |
| **4. Float16 shards** | write `shard_XXXXX_x.npy` + `_y.npy` | RAM-safe, fast training |
| **5. Stratified split** | 80/10/10, fixed seed | leak-free, balanced |

### ⚠️ Critical finding (corrected after training)
Real lenses are stored as **FITS (scientific flux, median ≈ 0.0005)** while GZD field galaxies are **8-bit PNGs (median ≈ 19)**. We assumed step 3 (arcsinh normalisation) would prevent the model learning *"FITS file → lens"*. **It did not** — the sim→real score of 0.748 turned out to be exactly this file-format leak (format-matched re-eval = 0.284). We then found a second, subtler leak: even format-matched real data (Legacy Survey lens cutouts vs GZD DECaLS negatives) lets the model learn the **survey**, not lensing (random Legacy sky scores as "lens" with median 0.985). Full corrections in `RESULTS.md`.

---

## 4. EDA results (data nature, for human interpretation)

Ran on 178 real lenses vs 800 GZD negatives (`results/eda_real/`):

- **Lenses are fainter** on average, but have **higher dynamic range** (bright arcs against dark background).
- **Image sizes vary wildly** (64–512 px across sources) → resize is required.
- **Class imbalance**: real data ~1 lens per 6 galaxies in our eval set; ~1:3 in Silver.
- Full report + visual montages: `results/eda_real/{report.md, montage_pos.png, montage_neg.png}`.

---

## 5. Training plan (tomorrow)

### Stage 1 — simulated training (Silver, 80k @ 125²)
- Models: **ResNet-18** baseline, then EfficientNet-B0 / ViT-B16.
- Loss: binary cross-entropy with class weights (1:3 imbalance).
- AMP + AdamW + cosine LR, early stop on val PR-AUC.
- Metrics: ROC-AUC, PR-AUC, recall@fixed-FPR (NOT accuracy).

### Stage 2 — real adaptation (GZD 343k @ 224²)
- Fine-tune Stage-1 weights: frozen head first, then unfreeze at low LR.
- This closes the sim→real gap.

### Stage 3 — honest zero-shot evaluation
- Run on **178 confirmed real lenses** (Euclid + CASTLES) vs GZD negatives.
- Headline result = **sim→real transfer ROC-AUC** — the scientifically meaningful number.

### Hardware
- RunPod A100-SXM4-80GB, 255 vCPU, 2 TiB RAM (~$1.6/hr).
- Expected total compute: **~1–2 hours**, under **$5**.

---

## 6. Where everything lives

| Item | Pod (`/workspace/gravlens`) | Mac (backup) |
|---|---|---|
| Code (`src/`, `scripts/`, docs) | ✅ | ✅ (authoritative) |
| Raw data (zips, PNGs, FITS) | ✅ (re-downloadable) | — |
| **Preprocessed shards** | ✅ | ✅ (transferred as backup) |
| Labels + EDA | ✅ | ✅ |
| Trained models + metrics | ✅ | ✅ (pulled after training) |

> **The Mac is the source of truth for code + results + a backup of the small preprocessed data.** The 104 GB raw data stays on the pod's persistent volume (re-downloadable from Zenodo).

---

## 7. Future work (beyond the baseline)

1. **Multi-band** — Euclid gives VIS + Y/J/H; single-band may be the limiting factor.
2. **Self-supervised pretraining** on 343k unlabeled GZD galaxies before fine-tuning.
3. **ViT + interpretability** (saliency maps) — show *why* the model calls something a lens.
4. **Expand real positives** via the lenscat catalog (32,838 known lenses).
5. **Negative-result writeups** — document what doesn't work (honesty = contribution).
