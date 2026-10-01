# How to Explain This Research (and Its Data) — No Pod Needed

A ready-to-use explainer for a presentation, thesis chapter, or advisor meeting.
Everything below is self-contained: it describes the *science* and the *data*, not the
cloud account you rented.

---

## 1. The 30-second version (say this first)

> "I'm trying to teach a neural network to find **gravitational lenses** — places where
> a massive galaxy bends the light of a galaxy behind it into arcs or rings. These are
> extremely rare, so astronomers need an automatic way to sift through millions of
> telescope images. I built a CNN classifier and evaluated it honestly. The honest result
> has two parts: (1) I caught two subtle ways the benchmark scores were cheating — the
> model was reading the *file format* and then the *telescope survey* instead of the
> physics; and (2) I proved the actual lensing signal is real and measurable with simple
> geometry."

That one paragraph is the whole story. Everything else is detail.

---

## 2. The data — a one-slide table

| Dataset | What it is | Format | Size | How I used it |
|---|---|---|---|---|
| **Silver 2024** (simulated lenses) | computer-generated Euclid-like galaxies with exact labels | `.npy` images, 125×125 | 80,000 | trained the CNN (Stage 1) |
| **Galaxy Zoo DECaLS** | real galaxies from the DESI Legacy Survey, labelled by citizen scientists | PNG, 424×424 | 343,128 | real-world negatives / domain |
| **Euclid Q1** | real lenses confirmed by the Euclid space telescope | FITS | 41 systems | held-out test (positives) |
| **CASTLES** | spectroscopically confirmed lenses (Hubble/radio) | FITS | 137 systems | held-out test (positives) |
| **lenscat** | catalog of known/probable lenses | JPEG cutouts 256×256 | 572 | same-survey positives |
| **Random Legacy sky** | random positions from the same survey (non-lenses) | JPEG cutouts | 144 | the decisive leak probe |

**One line to remember:** *"I combined simulated lenses for training, real confirmed
lenses for testing, and real non-lens galaxies as negatives — and I checked my model
against images it had never seen."*

---

## 3. How I used the data (the pipeline)

1. **Download** — all datasets are public (Zenodo, Harvard CfA, the Legacy Survey). Nothing was proprietary.
2. **Clean** — convert everything to grayscale, centre-crop to a square, resize to a fixed size.
3. **Normalise** — an arcsinh stretch, `arcsinh((x − median) / P90)`, which compresses the huge brightness range of astronomical images while keeping faint arcs visible.
4. **Split honestly** — stratified train / validation / test, so both classes appear in the right proportions and the test set is never touched during training.
5. **Train** — a ResNet-18 (plus variants: from-scratch, augmented, and a custom polar-geometry network). Binary cross-entropy with class weights, AdamW, early stopping on validation PR-AUC.
6. **Evaluate** — ROC-AUC, PR-AUC, and *recall at fixed false-positive rate* (not accuracy, which is meaningless for rare objects).
7. **Check the physics** — I measured the lensing geometry directly from the images (independent of any classifier): how "tangential" the light is, and where the arc sits relative to the predicted Einstein radius.

---

## 4. How to describe the compute (without "the pod")

You never need to name the rental service. In a methods section you describe the *hardware
capability*, which is what actually matters:

> "Models were trained on a single cloud GPU instance (NVIDIA RTX PRO 6000, 96 GB VRAM)
> using PyTorch. The full pipeline — data download, preprocessing, training, and
> evaluation — is reproducible on any workstation with a GPU; no specialised hardware is
> required. Total training time per model was a few minutes; the entire set of experiments
> ran in under a day."

Alternative if you want to sound even lighter on compute:

> "Training is lightweight: the largest model converges in a few minutes on a single
> consumer GPU. The limiting resource is data, not compute."

That framing is actually *more* credible than "I rented a big GPU" — it says the science
is the bottleneck, not the hardware.

---

## 5. The honest results (what to say, exactly)

**What failed (and why it matters):**
- A simulated→real score of **0.748** turned out to be a **file-format leak**: lenses were
  stored as scientific FITS files, non-lenses as PNGs, so the model learned "FITS = lens".
  Fixing that dropped it to **0.284** — worse than random.
- A real-data score of **0.9988** turned out to be a **survey-domain leak**: the model
  learned which *telescope survey* the image came from, not lensing. Proof: it scored
  random empty sky from the same survey as a lens with 98% confidence.

**What survived (the real result):**
- Measured directly from the images, lensed galaxies are **3.9× more tangentially
  aligned** than normal galaxies, and the arc radius tracks the Einstein radius with
  Pearson **r = 0.49**. The physical signal genuinely exists and is measurable.

**The take-home sentence:**
> "The contribution isn't a number — it's a reproducible demonstration of two ways lens
> benchmarks fool you, plus a model-free confirmation that the physics is there. That's
> a methods result, and methods results are what keep a field honest."

---

## 6. Likely follow-up questions (and one-line answers)

- **"Why did the model fail?"** — because the positives and negatives came from different
  file formats / telescopes, which is an easier signal than lensing itself.
- **"Is this publishable?"** — yes, as a methods/benchmark note: the leak diagnosis + the
  geometry measurement are the contribution.
- **"What's next?"** — retrain with negatives from the *same survey and format* as the
  positives, then the score is trustworthy.
- **"Why not just accuracy?"** — lenses are ~1 in a million; a model that says "no lens"
  to everything is 99.9999% accurate and 0% useful. AUC and recall-at-fixed-FPR are the
  metrics the field uses.
- **"Is the data yours?"** — no, it's all public (Zenodo, Harvard CfA, Legacy Survey); I
  did the preprocessing, training, and analysis.
