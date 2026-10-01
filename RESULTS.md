# Results — Consolidated & Corrected

**Last updated: 2026-09-17**

**Paper-ready figures + captions: see [`FIGURES.md`](FIGURES.md).**
**Generated figures are in `results/paper_figures/` (`fig1`–`fig4` + `survey_probs.npz`).**

This is the honest, final record of every experiment run so far, **including the two
mistakes we caught and corrected**. The short version: our two headline-looking numbers
were both artifacts, and we prove it below. That correction *is* the scientific result.

---

## 0. TL;DR

| What we thought | What it actually was | Honest number |
|---|---|---|
| "Sim→real transfer **0.748** ROC-AUC" | **FITS-vs-PNG file-format leak** | 0.284 (worse than random) on format-matched data |
| "Real-data lens classifier **0.997** ROC-AUC" | **Survey-domain leak** (Legacy vs DECaLS) | random Legacy sky scores as "lens" with median 0.985 → invalid |

**Conclusion:** neither number is a lens detector. The models learned the *source* of the
image (file format, then telescope/survey), not the *lensing* signal. The fix is
methodological: negatives must come from the **same survey, same format, same size** as
the positives.

---

## 1. Correction #1 — the 0.748 was a file-format leak

### What happened
We trained a ResNet-18 on simulated lenses (Silver 2024 `.npy`) and evaluated it on real
lenses (Euclid/CASTLES `.fits`) vs real non-lenses (GZD `.png`). The zero-shot score was
**0.748 ROC-AUC** — which looked like a breakthrough.

### Why it was wrong
The positives (lenses) were read from **FITS** files and the negatives from **PNG** files.
FITS is scientific floating-point flux; PNG is 8-bit integers. Even after our arcsinh
normalisation, the *container/bit-depth* difference leaked into the features, and the
model learned "FITS = lens, PNG = not lens".

### The test that caught it
We re-evaluated the same model on **format-matched** data (Legacy Survey JPEG lenses vs
GZD PNG negatives). The score collapsed to **0.284** — *worse than a coin flip*. A model
that actually understood lensing cannot fall below random just because the file extension
changed. Therefore 0.748 measured the file format, not lensing.

### Supporting evidence
- ImageNet pre-training only added **+0.044** (0.748 vs 0.704) — the "signal" was there
  with or without transfer learning, consistent with a format shortcut, not a learned
  astrophysical feature.
- `sim→real` augmentation (blur/noise/pixelation) made it **worse** (0.748 → 0.506),
  and the custom geometry prior (PolarNet) was restrictive, not helpful. Every "smart"
  trick lost to the plain baseline — the classic signature of a spurious shortcut.

---

## 2. Correction #2 — the 0.997 real-data result was a survey-domain leak

### What happened
After Correction #1, we built a **format-matched real dataset**: 572 confident lenscat
lenses (Legacy Survey 256×256 JPEG cutouts) as positives and 2,500 Galaxy Zoo DECaLS
PNGs as negatives. Training a fresh ImageNet-pretrained ResNet-18 gave:

| Metric | Value |
|---|---|
| val ROC-AUC (best epoch 9) | 0.9994 |
| test ROC-AUC | 0.9988 |
| test PR-AUC | 0.9962 |
| test recall@0.01 FPR | 0.988 |

Again this looked excellent. It was not.

### Why it was wrong
The positives and negatives came from **two different telescopes**:

| | Positive (lens) | Negative (no-lens) |
|---|---|---|
| Survey | DESI Legacy Survey | DESI Legacy Survey (via GZD DECaLS) |
| File | JPEG, 256×256 | PNG, 424×424 |
| Size on disk | ~25 KB (smooth, heavily compressed) | ~270 KB (fine detail) |

A 1-epoch model already reached 0.97 val AUC — far too fast to learn lens morphology,
but exactly fast enough to learn "smooth Legacy cutout vs detailed DECaLS cutout".

### Test A — homogenise the file format (JPEG-vs-PNG)
We re-encoded **every image** (both classes) to grayscale JPEG q90 and retrained. The
result was **test ROC-AUC 0.9974 / PR-AUC 0.9894** — essentially unchanged. So the
JPEG-vs-PNG container difference was *not* the driver this time.

### Test B — the decisive survey-confound probe
We fetched **144 random sky positions from the Legacy Survey** using the *same*
jpeg-cutout API, *same* 256×256 size, *same* bands as the lens positives. These are
random non-lens fields. We then asked the trained model what it thought:

```
n = 124 evaluated random Legacy cutouts (non-lenses)
mean P(lens) = 0.836
median P(lens) = 0.985
fraction P(lens) > 0.5 = 87.1%
```

The model calls ordinary Legacy Survey sky **"lens" with median probability 0.985**.
It never learned what a lens is — it learned "this image came from the Legacy Survey
cutout pipeline". The 0.997 ROC-AUC is therefore **invalid as a lens-detection score**.

---

## 3. What actually survived scrutiny

- ✅ The **pipeline** (preprocessing → sharded training → stratified splits → eval with
  ROC-AUC / PR-AUC / recall@FPR) is sound and reusable.
- ✅ The **geometry EDA** is real science, independent of any classifier: tangential
  light alignment is **3.9× stronger** in lenses than non-lenses (7.53 vs 1.91), and the
  tangential-arc radius tracks the Einstein radius at Pearson 0.49. This is a genuine,
  model-free measurement.
- ✅ Two concrete **leak classes** were diagnosed and demonstrated:
  1. file-format leak (FITS/PNG), and
  2. survey-domain leak (Legacy vs DECaLS).
  Both are published failure modes in lens-finding ML, and we now have clean,
  reproducible evidence of each.

---

## 4. The corrected method (what we will do next)

Lens-finding is only valid when positives and negatives share the **same instrument,
same band, same cutout size, same compression**. Concretely:

1. **Positives:** lenscat confident lenses — Legacy Survey 256×256 grz JPEG cutouts
   (already fetched: 572).
2. **Negatives:** random Legacy Survey 256×256 grz JPEG cutouts from the *same* pipeline
   (the script already exists and works — `scripts/fetch_lenscat.py` + the random-sky
   variant used in Test B).
3. **Optional star-filter:** random fields include stars and empty sky; for a pure
   "lens vs non-lens galaxy" task we will keep only extended (galaxy-like) objects,
   e.g. by a light-concentration cut, so the model is not trivially separating
   "galaxy vs star/blank".
4. **Re-train and re-evaluate** on this same-survey, same-format dataset, with
   sky-field-grouped splits to prevent the same object appearing in train and test.

Only a number produced under those conditions can be reported as a lens-detection score.

---

## 5. Full experiment log (condensed)

| Experiment | Score | Verdict |
|---|---|---|
| Sim→real zero-shot (FITS pos vs PNG neg) | 0.748 | ❌ format leak (→0.284 format-matched) |
| + ImageNet pretrain | 0.704 | pretrain = +0.044 only |
| + sim→real augmentation | 0.506 | ❌ hurt |
| PolarNet v1/v2 (geometry prior) | ≤ baseline | ❌ restrictive, not helpful |
| Real-data (Legacy lens vs DECaLS neg) | 0.9988 test | ❌ survey leak |
| Real-data, JPEG-homogenised | 0.9974 test | ❌ still survey leak |
| Random Legacy sky probed by above model | median P(lens)=0.985 | ❌ proves survey leak |
| Geometry EDA (model-free) | tangential 3.9×, r(θE)=0.49 | ✅ real measurement |

---

*Honesty about what didn't work is itself a contribution. The next report will contain
a lens-detection number only if it survives the same-survey test in §4.*
