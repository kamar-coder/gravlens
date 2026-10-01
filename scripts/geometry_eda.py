#!/usr/bin/env python3
"""Geometry EDA for strong-lensing data.

Understand the PHYSICS/GEOMETRY of lens images before choosing an architecture.

A strong lens is NOT just "bright blob vs not". Its signature is geometric:
  (1) a massive foreground galaxy near the center (roughly circular), and
  (2) a background source stretched into TANGENTIAL arcs / multiple images /
      an Einstein ring, sitting at a characteristic radius = Einstein radius
      theta_E.

So the testable claims we verify here, directly from the Silver simulated data:
  A. Lensed images have an extra bright annulus at large radius vs no-lens.
  B. The bright annulus sits at a radius PROPORTIONAL to theta_E
     (arc radius in px should correlate ~1.0 with theta_E in arcsec).
  C. Lensed structure is TANGENTIAL: high radial gradient, low angular
     gradient, in polar coordinates (vs isotropic blobs in no-lens).

These measured facts MOTIVATE the architecture (polar/log-polar transform +
rotation equivariance) instead of guessing.

Run (from repo root, on the pod where raw .npy live):
  python scripts/geometry_eda.py --subset data/silver/pristine_bright \
      --out_dir results/geometry_eda --n_lens 400 --n_nolens 400
"""
import argparse
import json
from pathlib import Path

import numpy as np


def arcsinh_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    med = float(np.median(x))
    scale = float(np.percentile(np.abs(x - med), 90.0)) + 1e-6
    return np.arcsinh((x - med) / scale)


def polar_resample(img: np.ndarray, n_theta: int = 128, n_r: int = 64,
                   center=None) -> np.ndarray:
    """Resample square image to polar (theta, r) via bilinear interpolation.

    Returns array of shape (n_theta, n_r): rows = angle (0..360), cols = radius.
    A tangential arc becomes a vertical bar in this view.
    """
    H, W = img.shape
    cy, cx = (H / 2.0, W / 2.0) if center is None else center
    r_max = min(cy, cx, H - cy, W - cx) - 1.0
    theta = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    r = np.linspace(0.0, r_max, n_r)
    TH, RR = np.meshgrid(theta, r, indexing="ij")
    xs = cx + RR * np.cos(TH)
    ys = cy + RR * np.sin(TH)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    x0 = np.clip(x0, 0, W - 2)
    y0 = np.clip(y0, 0, H - 2)
    x1, y1 = x0 + 1, y0 + 1
    out = (img[y0, x0] * (1 - fx) * (1 - fy)
           + img[y0, x1] * fx * (1 - fy)
           + img[y1, x0] * (1 - fx) * fy
           + img[y1, x1] * fx * fy)
    return out.astype(np.float32)  # (n_theta, n_r)


def radial_profile(img: np.ndarray, n_r: int = 62, center=None):
    """Mean flux in annuli; returns (radii, profile)."""
    H, W = img.shape
    cy, cx = (H / 2.0, W / 2.0) if center is None else center
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = min(cy, cx, H - cy, W - cx) - 1.0
    edges = np.linspace(0.0, r_max, n_r + 1)
    radii = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_r, np.float32)
    for i in range(n_r):
        m = (rr >= edges[i]) & (rr < edges[i + 1])
        prof[i] = img[m].mean() if m.any() else 0.0
    return radii, prof


def tangential_alignment(img: np.ndarray, n_theta: int = 128, n_r: int = 64,
                         center=None) -> float:
    """mean|grad_r| / (mean|grad_theta| + eps) in polar coords.

    An arc is bright along theta (small |d/dtheta|) and sharp across r
    (large |d/dr|) -> ratio > 1. An isotropic blob -> ~1.
    """
    p = polar_resample(img, n_theta, n_r, center)  # (T, R)
    grad_r = np.abs(np.diff(p, axis=1))    # across radius
    grad_t = np.abs(np.diff(p, axis=0))    # along angle
    return float(grad_r.mean() / (grad_t.mean() + 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True,
                    help="dir with images.npy, no_lens.npy, lensed.npy, theta_Es.npy")
    ap.add_argument("--out_dir", default="results/geometry_eda")
    ap.add_argument("--n_lens", type=int, default=400)
    ap.add_argument("--n_nolens", type=int, default=400)
    args = ap.parse_args()

    sub = Path(args.subset)
    images = np.load(sub / "images.npy", mmap_mode="r")
    no_lens = np.load(sub / "no_lens.npy", mmap_mode="r")
    lensed = np.load(sub / "lensed.npy").astype(bool)
    theta_E = np.load(sub / "theta_Es.npy")

    lens_idx = np.flatnonzero(lensed)[: args.n_lens]
    nolens_idx = np.arange(min(len(no_lens), args.n_nolens))

    H, W = images.shape[1], images.shape[2]
    center = (H / 2.0, W / 2.0)
    n_r = 62

    # ---- A) mean radial profiles: lensed vs no-lens ----
    prof_lens = np.zeros(n_r, np.float64)
    prof_nolens = np.zeros(n_r, np.float64)
    radii = None
    for i in lens_idx:
        radii, p = radial_profile(arcsinh_norm(images[i]), n_r, center)
        prof_lens += p
    for i in nolens_idx:
        _, p = radial_profile(arcsinh_norm(no_lens[i]), n_r, center)
        prof_nolens += p
    prof_lens /= len(lens_idx)
    prof_nolens /= len(nolens_idx)

    # ---- B) arc radius (px) vs theta_E (arcsec), lensed only ----
    # The central lens galaxy is BRIGHTER than the arc, so a naive "brightest
    # annulus" finds the galaxy, not the ring. The lensing signal is the
    # NON-circular (azimuthally asymmetric) component: subtract the azimuthal
    # mean and find the radius where the asymmetric flux peaks.
    n_pol_r = 64
    r_edge = np.linspace(0.0, min(H, W) / 2.0 - 1.0, n_pol_r)
    arc_radius_px, thetaE_vals, arc_ratio = [], [], []
    for i in lens_idx:
        im = arcsinh_norm(images[i])
        P = polar_resample(im, 128, n_pol_r, center)               # (T, R)
        asym = np.abs(P - P.mean(axis=0, keepdims=True)).mean(axis=0)  # (R,)
        start = int(np.searchsorted(r_edge, 6.0))  # skip inner 6 px (galaxy)
        peak = int(start + np.argmax(asym[start:]))
        arc_radius_px.append(float(r_edge[peak]))
        thetaE_vals.append(float(theta_E[i]))
        arc_ratio.append(tangential_alignment(im, center=center))

    corr = float(np.corrcoef(arc_radius_px, thetaE_vals)[0, 1])

    # ---- C) tangential alignment: lensed vs no-lens ----
    ar_nolens = [tangential_alignment(arcsinh_norm(no_lens[i]), center=center)
                 for i in nolens_idx[:200]]

    summary = {
        "n_lens": int(len(lens_idx)),
        "n_nolens": int(len(nolens_idx)),
        "image_size": [int(H), int(W)],
        "radial_profile_radius_px": [round(float(x), 3) for x in radii],
        "radial_profile_lens": [round(float(x), 4) for x in prof_lens],
        "radial_profile_nolens": [round(float(x), 4) for x in prof_nolens],
        # the key geometric facts:
        "arc_radius_px_median": round(float(np.median(arc_radius_px)), 3),
        "arc_radius_px_p25_p75": [round(float(np.percentile(arc_radius_px, 25)), 3),
                                  round(float(np.percentile(arc_radius_px, 75)), 3)],
        "theta_E_arcsec_range": [round(float(theta_E.min()), 4),
                                 round(float(theta_E.max()), 4)],
        "corr_arc_radius_vs_thetaE_pearson": round(corr, 4),
        "tangential_alignment_lens_mean": round(float(np.mean(arc_ratio)), 4),
        "tangential_alignment_nolens_mean": round(float(np.mean(ar_nolens)), 4),
        "tangential_alignment_ratio": round(float(np.mean(arc_ratio)) /
                                            (float(np.mean(ar_nolens)) + 1e-9), 4),
    }
    print(json.dumps(summary, indent=2))

    # ---- D) visual: cartesian vs polar montage ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    for k, ax in enumerate(axes.flat):
        i = lens_idx[k]
        im = arcsinh_norm(images[i])
        if k % 2 == 0:
            ax.imshow(im, cmap="viridis")
            ax.set_title(f"cartesian  θE={theta_E[i]:.2f}″")
        else:
            ax.imshow(polar_resample(im, 128, 64, center), aspect="auto",
                      cmap="viridis")
            ax.set_title("polar (θ rows × r cols)")
        ax.axis("off")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "polar_montage.png", dpi=110, bbox_inches="tight")
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
