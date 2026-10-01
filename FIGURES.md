# Figures for the Paper

All figures are in `results/paper_figures/` (generated on the RunPod, copied locally).
Reproducible via `scripts/paper_figures.py` + `scripts/fig4_survey.py` on the pod.

---

## Figure 1 — `fig1_data_montage.png`
**Real cutouts (arcsinh-stretched): top row = lenses, bottom row = non-lenses.**

Shows the actual classification task: strong lenses (Legacy Survey 256×256 grz cutouts
from lenscat) vs field galaxies (GZD DECaLS). Arcsinh-stretched, grayscale.
- *Takeaway:* to a human, lenses have arcs/rings/Einstein rings around a central galaxy;
  non-lenses are ordinary galaxies.

## Figure 2 — `fig2_geometry.png`
**The geometry signal, measured model-free on Silver simulations.**

| Panel | What it shows | Number |
|---|---|---|
| left | tangential alignment `mean|∇r| / mean|∇θ|` distribution, lens vs no-lens | lens **7.5** vs no-lens **1.9** (**4.0×**) |
| right | arc radius (px, asymmetric annulus peak) vs Einstein radius θE | Pearson **r = 0.48** |

- *Takeaway:* lensing has a measurable geometric signature (tangentially-aligned light at
  a radius that tracks θE). This is real, model-free evidence that the *signal exists* —
  and it is what motivated a polar/log-polar architecture. This is the one result that
  survives scrutiny regardless of the classifier outcomes.

## Figure 3 — `fig3_format_leak.png`
**Correction #1: the 0.748 was a file-format leak.**

| Panel | What it shows |
|---|---|
| left | raw pixel-flux distributions: lens (FITS) vs no-lens (PNG) — **5 orders of magnitude apart** |
| right | same model, same task, only the file format changed: ROC-AUC **0.748 → 0.284** |

- *Takeaway:* FITS scientific flux vs 8-bit PNG is trivially separable, and the model
  learned exactly that. Format-matched evaluation collapses the score below chance.

## Figure 4 — `fig4_survey_leak.png`
**Correction #2: the 0.997 real-data score was a survey-domain leak.**

Model P(lens) distributions (trained on lenscat-Legacy positives vs GZD-DECaLS negatives):

| Set | median P(lens) |
|---|---|
| lenscat lens (test) | **0.97** |
| GZD DECaLS neg (test) | **0.004** |
| **random Legacy sky (non-lens)** | **0.98**  (82% > 0.5) |

- *Takeaway:* random Legacy Survey sky scores *higher* than actual lenses. The model
  never learned lensing — it learned "this image came from the Legacy Survey cutout
  pipeline". This invalidates the 0.997 ROC-AUC as a lens-detection score.

---

## One-paragraph results summary (for the paper's Results section)

We trained convolutional classifiers to detect strong gravitational lenses and evaluated
them under increasingly honest protocols. A sim→real model reached 0.748 ROC-AUC, but
re-evaluating on format-matched data collapsed it to 0.284, exposing a **file-format
leak** (FITS positives vs PNG negatives). A real-data model (572 lenscat lenses vs 2,500
GZD DECaLS galaxies) reached 0.9988 ROC-AUC, but (i) re-encoding both classes to a common
JPEG format left the score at 0.9974, and (ii) the model assigned random Legacy Survey sky
a median P(lens) of 0.98 — higher than the real lenses. The model had learned the
**survey**, not lensing. Independently of the classifiers, a model-free geometric analysis
confirms the physical signal: lensed images are 4.0× more tangentially aligned than
non-lenses, and the measured arc radius correlates with the Einstein radius at r = 0.48.
Conclusion: the lensing signal is real and measurable, but any learned score must be
produced with same-survey, same-format, same-size negatives to be valid.

---

## Further improvements (what would make this a real paper)

1. **Same-survey negatives (the fix that matters).** Re-run training with
   *random Legacy Survey cutouts* as negatives against the lenscat positives (the fetch
   script already works — `scripts/fetch_lenscat.py` + the random-sky variant). This
   removes the survey confound and gives the first defensible lens-detection number.
2. **Star/blank filtering.** Random fields contain stars and empty sky. Filter to
   extended (galaxy-like) objects — e.g. a light-concentration cut (flux in inner 20%
   vs total) — so the task is "lens vs non-lens galaxy", not "galaxy vs star".
3. **Sky-field-grouped splits.** Split by field/pointing so two cutouts of the same sky
   region never straddle train/test (guards against near-duplicate leakage).
4. **Use the geometry prior in the architecture, not as a straitjacket.** Our PolarNet
   was restrictive; instead add the polar/log-polar resampling as an *auxiliary input
   channel* or a lightweight rotation-equivariant branch, rather than replacing the
   backbone.
5. **Multi-band.** Euclid gives VIS + Y/J/H; lensing arcs separate from galaxy light in
   colour. Train on stacked multi-band cutouts (or per-band early fusion).
6. **Self-supervised pretraining** on the 343k unlabelled GZD galaxies before the small
   real-lens fine-tune — the standard recipe for label-poor astronomy.
7. **Saliency / interpretability.** Gradient-CAM or attention maps to show *why* a model
   calls something a lens (and to confirm it is looking at arcs, not the image border
   or a pipeline artifact).
8. **An honest-benchmark methods note.** Write up the two leak classes as a methodological
   contribution: "arcsinh normalisation does not remove file-format or survey bias" —
   a cautionary result for the lens-finding literature.
