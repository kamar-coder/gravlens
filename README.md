# Gravitational Lensing Detection Using Deep Learning

**A machine-learning project that teaches a computer to spot "cosmic magnifying glasses" in telescope images — built on real astronomical data and tested honestly.**

---

## Summary in plain English (anyone can explain this)

Gravity from a massive galaxy can bend light from a galaxy behind it, making the far
galaxy look like a **ring or an arc**. These are called **gravitational lenses**, and
finding them tells us where dark matter is.

We taught a computer to spot lenses in telescope photos. Here is the honest result in
one breath:

> **"We built an AI to find cosmic lenses. The AI's two best scores turned out to be
> cheating — once it was just reading the *file format* of the photo, and once it was
> just recognising *which telescope* took the photo. But we proved the real physics
> signal is there: lensed galaxies are 4× more arc-shaped than normal ones, and the arc
> size matches the predicted Einstein ring. The paper explains the traps and the fix."**

- 🕳️ **Mistake 1 — "0.748" was the file format.** Real lenses were stored as scientific
  FITS files and non-lenses as ordinary PNGs, so the model learned "FITS = lens".
  Fixing that dropped it to 0.284 — worse than a coin flip.
- 📷 **Mistake 2 — "0.9988" was the telescope.** Lenses came from one survey and
  non-lenses from another, so the model learned "Legacy Survey photo = lens". It even
  scored *random empty sky* from that survey as a lens (98% sure). That's the giveaway.
- ✅ **What's real.** Independent of any AI, we measured the geometry directly: lensed
  images are **3.9× more tangentially aligned** than normal galaxies, and the arc radius
  tracks the Einstein radius (**r = 0.49**). The lensing signal genuinely exists.
- 📝 **The paper** is written up in IEEE format: `paper/main.tex` → `paper/main.pdf`,
  with all figures in `results/paper_figures/` (captions in `FIGURES.md`).

## TL;DR

> Massive galaxies bend light. Sometimes this bending is so strong that a far-away galaxy appears as **arcs, rings, or multiple copies** around a nearer galaxy. This is called **strong gravitational lensing**.
>
> This project trains a **neural network** to look at telescope images and answer a simple question: **"Is there a lens here, or not?"** The goal is to quickly sift through millions of images and find the rare, scientifically precious few that deserve closer study.

---

## 1. What is gravitational lensing? (the simple version)

Imagine shining a flashlight at a heavy, curved piece of glass. The glass bends the light, and what you see on the wall looks distorted — stretched, doubled, or curved into a ring.

The Universe does the same thing, but the "glass" is **gravity itself**. Einstein taught us that mass bends space, and light follows the bent space. When a massive galaxy sits almost perfectly in front of a more distant galaxy, it acts like a giant lens:

| What you might see | What it means |
|---|---|
| The same galaxy appearing **2 or 4 times** | Light took different paths around the lens |
| A **curved arc** of light | The background galaxy got stretched |
| A nearly complete **Einstein ring** | The alignment is almost perfect (rare!) |

These are exactly the patterns our model learns to recognise.

### Why scientists care

- **Dark matter:** lenses let astronomers weigh the invisible dark matter in the lensing galaxy, because the amount of bending reveals the total mass.
- **Cosmology:** lensed images with time delays help measure the expansion rate of the Universe (the "Hubble constant").
- **Distant galaxies:** lensing acts as a natural telescope, magnifying galaxies that would otherwise be too faint to see.

---

## 2. What does this project actually do?

We build a **convolutional neural network (CNN)** — a type of AI that is extremely good at recognising patterns in images — and train it to classify astronomical images into two categories:

1. **`lens`** — the image contains strong-lensing features (arcs, rings, multiple images)
2. **`no_lens`** — the image does not

The output is a *triage tool*: instead of a human squinting at millions of images, the model flags the few hundred that are worth a closer look with real lens-modelling software.

---

## 3. Why is this genuine science? 🔬

It's a fair question — "is this real research or just a toy AI demo?" Here is exactly why this is genuine:

### 3.1 Real data from real telescopes
We do not invent or generate our own fake data. We use:
- **Galaxy Zoo DECaLS** — 314,000 images of real galaxies from the **DESI Legacy Imaging Survey**, labelled by real volunteer scientists.
- **Euclid Q1 Strong Lensing Discovery Engine** — brand-new (2025–26) data from **Euclid**, an actual space telescope operated by ESA, with lenses confirmed by professional astronomers.
- **CASTLES** — ~100 lenses confirmed by spectroscopy from the Hubble Space Telescope.
- **Silver 2024** ("Toward Finding Every Strong Lens") — 80,000 simulated Euclid-like galaxy images with exact labels, the standard-style simulated benchmark used by the research community.

Every dataset is public, citable, and published by recognised institutions (Zenodo, Harvard/CfA, ESA, the American Museum of Natural History).

### 3.2 We measure success with the metrics the field actually uses
Because lenses are so rare, "accuracy" is meaningless (a model that always says "no lens" would be 99.99% accurate and 0% useful). Instead we report:
- **ROC-AUC** — how well the model separates lenses from non-lenses overall
- **Recall at fixed false-positive rate** — "how many real lenses do we find while keeping the junk pile small?" (the number that matters for real follow-up)
- **Precision-Recall AUC** — how trustworthy the "this is a lens" predictions are when positives are rare

### 3.3 Honest, leak-free evaluation
The most common way research in this area gets inflated is by accidentally "leaking" test data into training. We deliberately prevent this:
- Splits are **stratified by class** (both classes appear in train/test in the right proportions).
- Real-data splits are **grouped by sky field**, so two images from the same telescope tile can never be in both training and testing.
- The headline result is a **zero-shot test on data the model has never seen** (Euclid Q1 + CASTLES), not a number on the data it trained on.

### 3.4 We are upfront about what the model can and cannot do
- ✅ It *can* find candidates: images whose patterns look like lensing.
- ❌ It *cannot* detect dark matter directly, measure lens masses, or confirm a lens. Those steps require dedicated physics software and often follow-up telescope time.
- This honesty is stated in the project itself and is part of what makes it credible rather than hype.

### 3.5 Reproducible and comparable to published results
By training first on a standard simulated benchmark (Silver 2024), we can check our pipeline against the numbers already published in peer-reviewed papers (top models reach ~0.96–0.99 ROC-AUC on such simulated benchmarks). If our baseline doesn't match, we know something is wrong *before* we make any claims. Reproducibility is the foundation of trust.

---

## 4. The data at a glance

| Dataset | What it is | Real or simulated? | Size | Role |
|---|---|---|---|---|
| **Silver 2024** ("Toward Finding Every Strong Lens") | Simulated Euclid-like galaxy images with exact lens labels | Simulated | 80,000 images (125×125) | Primary training set (Stage 1) |
| **Galaxy Zoo DECaLS** | Real DESI Legacy Survey galaxies labelled by volunteers | Real | 343,128 images (~104 GB) | Real-data adaptation + negatives (Stage 2) |
| **Euclid Q1 SLDE** | Newly confirmed lenses from the Euclid space telescope | Real | 41 lens systems | Honest held-out test |
| **CASTLES** | Spectroscopically confirmed lens systems | Real | 137 systems | Extra confirmed positives |

> **Bologna Lens Finding Challenge** was the original simulated set, but its official hosts are now offline — **Silver 2024** replaces it. All sources are **free to use** (CC-BY-4.0, or citation-required for CASTLES).

---

## 5. How the pipeline works (plain language)

```mermaid
flowchart LR
  A[Collect images<br/>real + simulated] --> B[Clean & standardise<br/>stretch, centre, crop, normalise]
  B --> C[Split honestly<br/>no leakage]
  C --> D[Train CNN on simulated data]
  D --> E[Fine-tune on real galaxies]
  E --> F[Test on unseen<br/>Euclid + CASTLES lenses]
  F --> G[Report<br/>ROC-AUC, recall@FPR, PR-AUC]
```

1. **Collect** — download the four datasets above.
2. **Preprocess** — stretch the brightness scale with **arcsinh normalisation** (astro images have huge dynamic range), centre each galaxy, crop to a fixed size, and write normalised float16 shards. This step is essential for making faint arcs visible, but **it does NOT by itself remove file-format or survey bias** — as we learned the hard way (see `RESULTS.md`), honest evaluation must also match the image *source* (format + telescope) between classes.
3. **Split** — separate train / validation / test the honest way (Section 3.3).
4. **Train** — a CNN learns lens-vs-no-lens patterns from 80k simulated images (clean, abundant labels).
5. **Fine-tune** — show it ~343k real galaxies so it learns what lensing looks like in *actual* telescope noise.
6. **Test** — run it on the Euclid Q1 and CASTLES confirmed lenses it has never seen. That final number is the honest scorecard.
7. **Report** — document image counts, dimensions, sources, the label method, and the exact train/val/test split, so anyone can verify or reproduce it.

---

## 6. Project status

- [x] Data sources verified and available
- [x] Research plan and honest-evaluation protocol defined
- [x] Download datasets (GZD 343,128 · Silver 80,000 · Euclid 41 · CASTLES 137)
- [x] Preprocessing pipeline (arcsinh-normalised float16 shards)
- [x] Stage 1 training (simulated) — **0.748, later shown to be a format leak**
- [x] Stage 2 fine-tuning (real) — **0.997, later shown to be a survey leak**
- [x] Stage 3 evaluation — format-matched re-eval exposed both leaks
- [x] Final report — **see `RESULTS.md` (headline numbers were artifacts; corrected)**

> ⚠️ **Current status: both headline numbers were found to be artifacts** (file-format
> leak, then survey-domain leak). The corrected, honest record is in `RESULTS.md`.
> A valid lens-detection score requires same-survey, same-format, same-size negatives —
> the next step, not yet run.

---

## 7. Progress log — what we did so far

### 2026-09-16 — data engineering ✅
- Verified all four data sources. **Replaced Bologna** (hosts offline) with **Silver 2024** (80k simulated images).
- Downloaded everything to the RunPod A100 pod: GZD (343,128 PNGs), Silver (80k), Euclid Q1 (41 systems), CASTLES (137 FITS).
- Built the honest held-out eval set: `real_labels.csv` = **178 confirmed lenses + 800 GZD negatives**.
- Ran EDA (`results/eda_real/`) → caught the **FITS-vs-PNG leak** before any training.
- Wrote the pipeline (`src/` models, metrics, data; `scripts/` preprocessing, training, evaluation).

### 2026-09-17 — preprocessing + backup ✅
- Built Silver shards on the pod: 80k images, arcsinh-normalised, float16, stratified 80/10/10 → `data/silver/shards/` (2.4 GB).
- Backed up all preprocessed data, labels, EDA, and docs to the Mac. Raw GZD (104 GB) stays on the pod's persistent volume.

### Next — Stage 1 training (tomorrow)
1. Train on Silver shards: **ResNet-18 baseline → EfficientNet-B0 → ViT-B16** (AMP, class-weighted BCE, early stop on val PR-AUC).
2. Stage 2: fine-tune on GZD real galaxies.
3. Stage 3: zero-shot on Euclid + CASTLES → headline **sim→real ROC-AUC**.

Full plan in `DATA_OVERVIEW.md`.

### 2026-09-17 (later) — training + the two leaks we caught ✅
- **Stage 1** (sim→real, pretrained ResNet-18): **0.748 ROC-AUC** — but this measured the
  **FITS-vs-PNG file format**, not lensing. Format-matched re-eval collapsed to **0.284**
  (worse than random). ImageNet pretrain added only +0.044; sim→real augmentation hurt
  (0.748→0.506); the custom geometry prior (PolarNet) was restrictive, not helpful.
- **Stage 2** (real data): fetched 572 confident lenscat lenses (Legacy Survey 256×256 JPEG)
  + 2,500 GZD DECaLS negatives → ResNet-18 reached **test ROC-AUC 0.9988**.
- **Correction #2:** re-encoding everything to JPEG (same format) did *not* drop the score
  (0.9974), but probing the model with **random Legacy Survey sky** (non-lenses) gave
  **median P(lens) = 0.985** — the model learned the *survey*, not lensing. The 0.997 is
  therefore invalid.
- **Honest outcome:** the pipeline is sound and reusable; the model-free geometry EDA
  (tangential alignment 3.9× stronger in lenses, r(θE)=0.49) is real; two leak classes
  (file-format, survey-domain) were diagnosed with reproducible evidence. Full record:
  `RESULTS.md`.

### Next (corrected method)
1. Build a **same-survey, same-format, same-size** dataset: lenscat positives vs random
   Legacy Survey cutouts as negatives (fetch script already works).
2. Optionally star-filter the random fields (keep only extended objects) so the task is
   "lens vs non-lens galaxy", not "galaxy vs star/blank".
3. Re-train and re-evaluate with sky-field-grouped splits. Only that number can be
   reported as a lens-detection score.

---

## 8. Key references

- **Silver 2024** ("Toward Finding Every Strong Lens") — Zenodo: `10.5281/zenodo.11215506`
- **Bologna Lens Finding Challenge** — Metcalf et al. (2019), *A&A* 625, A119 *(official hosts offline; superseded by Silver 2024)*
- **Galaxy Zoo DECaLS** — Walmsley et al. (2022), Zenodo: `10.5281/zenodo.4573248`
- **Euclid Q1 Strong Lensing Discovery Engine** — Zenodo records `19260200`, `17425610`, `15025832` (arXiv 2503.15324–2503.15328)
- **CASTLES Survey** — Kochanek, Falco, Impey, Lehar, McLeod, Rix — `lweb.cfa.harvard.edu/castles`
- **Strong Lensing Database (SLED)** — `sled.amnh.org`

---

*This project is a genuine scientific effort: it uses published, citable data; it follows the evaluation practices of the field; and it is explicit about its own limits. It does not claim to detect dark matter — it claims only to find candidates for further study, and it proves that claim with honest, reproducible measurement.*
