# Datasets & Data Strategy

This document explains **which datasets we use, why these specific ones, and exactly how each feeds our research pipeline.**

---

## The logic in one paragraph

Lensing is a *rare-signal, imbalanced, domain-sensitive* problem. A strong lens appears in roughly 1 in 10,000 galaxies, and simulated images differ subtly from real telescope images. So a credible model needs three things, in order:

1. **Clean, abundant labels to learn the pattern** → simulated data (Bologna).
2. **Real telescope images to adapt to reality** → Galaxy Zoo DECaLS.
3. **Real, expert-confirmed lenses the model has never seen, to prove it works** → Euclid Q1 + CASTLES.

That maps directly onto our three training/evaluation stages.

```mermaid
flowchart LR
  A[Bologna<br/>simulated<br/>train Stage 1] --> B[Galaxy Zoo DECaLS<br/>real<br/>fine-tune Stage 2]
  B --> C[Euclid Q1 + CASTLES<br/>real confirmed<br/>test Stage 3]
```

---

## 1. Bologna Lens Finding Challenge 1.0 — *primary training set (simulated)*

- **What:** ~100,000 simulated galaxy images at 101×101 px, built specifically for this task (Metcalf et al. 2019, A&A 625, A119). Two subsets: **"Space"** (Euclid-like) and **"Ground"** (ground-based telescope-like), each split into lens / no-lens.
- **Why:** it is the community's standard benchmark, the labels are exact (from the simulator), and it comes pre-split — so our numbers are directly comparable to published results (top models reach ~0.96–0.99 ROC-AUC on Ground, ~0.90–0.93 on Space).
- **How we use it:** **Stage 1 training.** The model learns lens-vs-no-lens geometry from clean, balanced data.
- **Labels:** simulator ground truth (no human annotation needed).

## 2. Galaxy Zoo DECaLS — *real-data fine-tuning (real, large)*

- **What:** 314,000 real galaxy images from the **DESI Legacy Imaging Survey**, classified by citizen scientists (Walmsley et al. 2022, Zenodo `10.5281/zenodo.4573248`). The volunteer decision tree included a strong-lens question, yielding ~2,000 lens candidates (~1:150 imbalance — realistic).
- **Why:** this is how the model learns what lensing looks like in *actual* telescope noise, closing the sim→real gap. The extreme imbalance is a feature, not a bug — it mirrors deployment.
- **How we use it:** **Stage 2 fine-tuning** (first train only the head, then unfreeze with a low learning rate).
- **Labels:** volunteer vote fraction on the strong-lens question, thresholded (e.g., ≥ 0.5). Column names verified against the downloaded `schema.md`.

## 3. Euclid Q1 Strong Lensing Discovery Engine — *held-out real test (frontier)*

- **What:** the first major data release (Q1, 2025–26) from **Euclid**, ESA's space telescope. The SLDE team combined machine learning + citizen science + expert inspection to find and confirm real lenses, with multi-band cutouts.
- **Why:** it is the *newest, realest, expert-confirmed* lens sample that our model has never seen — the ideal honest test bed, and the result that makes this research genuinely novel.
- **How we use it:** **Stage 3 zero-shot evaluation.** Positives come from the confirmed lens catalogs; negatives are sampled from Galaxy Zoo DECaLS non-lenses (so the test set stays balanced and realistic).
- **Labels:** expert/spectroscopic confirmation.
- **Files (all Zenodo, CC-BY-4.0):**
  - `19260200` — SLDE-F (bright low-redshift lenses): `SLDE_F_zenodo.zip` + `lens_table.csv`
  - `17425610` — AstroVink Q1 missed targets: `q1_missed_targets_AstroVink.zip` + catalog
  - `15025832` — SLDE-A (system overview + full lens catalogue)

## 4. CASTLES — *bonus confirmed positives (real, small)*

- **What:** CfA-Arizona Space Telescope LEns Survey — ~100 spectroscopically confirmed lens systems (Hubble/radio imaging).
- **Why:** an independent, classic, fully-confirmed sample to further stress-test the model.
- **How we use it:** extra **positives** in the Stage 3 evaluation.
- **Labels:** spectroscopic confirmation.
- **Caveat:** CASTLES has no built-in negatives — we pair it with sampled non-lenses.

## 5. SLED (Strong Lensing Database) — *optional catalog reference*

- The community database of known lenses (`sled.amnh.org`, free registration). Useful for expanding the confirmed-positive catalog and for citations. Not required for the baseline.

## 6. Related datasets we deliberately do *not* use

- **Space Warps (2013–16):** historical CFHTLS citizen-science lens search; its role is now absorbed by the Euclid SLDE pipeline. Cited as prior work.
- **Roman Strong Lens Data Challenge (2026):** a *different* task (classifying whether simulated lenses contain dark-matter subhalos), not lens detection. Possible follow-up project.

---

## How each dataset maps to our pipeline

| Dataset | Real / Sim | Role | Label method | Stage |
|---|---|---|---|---|
| Bologna | Simulated | Learn lens geometry | Simulator truth | 1 — train |
| Galaxy Zoo DECaLS | Real | Adapt to real noise | Citizen vote fraction ≥ threshold | 2 — fine-tune |
| Euclid Q1 SLDE | Real | Honest zero-shot test | Expert-confirmed | 3 — test |
| CASTLES | Real | Independent stress test | Spectroscopic | 3 — test |
| SLED | Real | Optional extra positives | Confirmed catalog | 3 — test (optional) |

---

## Directory layout on the pod

```
/workspace/gravlens/data/
├── bologna/     # simulated training images (Stage 1)
├── gzd/         # real DESI Legacy images + volunteer labels (Stage 2)
├── euclid/      # Euclid Q1 confirmed lenses (Stage 3)
└── castles/     # CASTLES confirmed lenses (Stage 3)
```

Everything is **CC-BY-4.0** (or citation-required for CASTLES), so the research is fully reproducible and citable.
