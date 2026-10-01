"""Image loading, transforms, sharded dataset, and augmentation.

Preprocessing produces float16 shards on disk (see scripts/preprocess.py).
Training reads those shards with memory-mapped arrays (no RAM blow-up).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

try:
    from astropy.io import fits as pyfits
    HAS_ASTROPY = True
except Exception:  # pragma: no cover
    HAS_ASTROPY = False

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".npy", ".npz", ".fits", ".fit", ".h5", ".hdf5"}


def load_2d(path) -> np.ndarray:
    """Load any supported image format into a 2D float32 array."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        with np.load(path) as z:
            arr = z[z.files[0]]
    elif ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        from PIL import Image
        return np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    elif ext in (".fits", ".fit"):
        if not HAS_ASTROPY:
            raise RuntimeError("astropy is required to read FITS files")
        with pyfits.open(path) as hdul:
            # Euclid/CASTLES FITS vary: multi-band cubes, multi-extension HDUs,
            # or an empty primary HDU. Pick the largest 2D image present.
            best = None
            for hdu in hdul:
                d = hdu.data
                if d is None:
                    continue
                d = np.asarray(d, dtype=np.float32)
                while d.ndim > 2:  # collapse cube/stack to 2D
                    d = d[0]
                if d.ndim == 2 and (best is None or d.size > best.size):
                    best = d
            if best is None:
                raise ValueError(f"no 2D image found in {path}")
            arr = best
    elif ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            arr = f[list(f.keys())[0]][...]
    else:
        raise ValueError(f"unsupported image extension: {ext} ({path})")

    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 2:  # collapse leading singleton / stack dims
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected 2D image, got shape {arr.shape} from {path}")
    return arr


def resize_center(x: np.ndarray, size: int) -> np.ndarray:
    """Center-crop to square, then resize to (size, size)."""
    from PIL import Image
    h, w = x.shape
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    x = x[top:top + s, left:left + s]
    x = Image.fromarray(x).resize((size, size), Image.BILINEAR)
    return np.asarray(x, dtype=np.float32)


def arcsinh_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Robust per-image normalisation: median-subtract, percentile-scale, arcsinh.

    Handles the huge dynamic range of astronomical images while keeping faint
    arcs visible. Deterministic, no statistics shared across images.
    """
    x = x.astype(np.float32)
    med = float(np.median(x))
    scale = float(np.percentile(np.abs(x - med), 90.0)) + eps
    return np.arcsinh((x - med) / scale)


def transform(x: np.ndarray, size: int, repeat3: bool = True) -> np.ndarray:
    x = resize_center(x, size)
    x = arcsinh_normalize(x)
    x = x[None, ...]  # (1, H, W)
    if repeat3:
        x = np.repeat(x, 3, axis=0)  # (3, H, W) for ImageNet-pretrained backbones
    return x


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian PSF blur via grouped conv (separable kernel). x: (B, C, H, W)."""
    size = max(3, int(2 * round(3 * sigma) + 1))
    if size % 2 == 0:
        size += 1
    t = torch.arange(size, dtype=x.dtype, device=x.device) - (size - 1) / 2.0
    g = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).view(1, 1, size, size).repeat(x.shape[1], 1, 1, 1)
    pad = size // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(x, k, groups=x.shape[1])


def augment(x: torch.Tensor, sim_to_real: bool = True) -> torch.Tensor:
    """Physically-valid augmentations: rotation/reflection invariance, plus
    (sim_to_real=True) telescope-like degradation to close the sim->real gap:
    Gaussian PSF blur, additive detector noise, and 2x pixelation.

    x: (B, C, H, W) float tensor (CPU or CUDA).
    """
    # geometric invariances (always)
    if torch.rand(1) < 0.5:
        x = torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(-2, -1))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=(-1,))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=(-2,))

    if sim_to_real:
        # PSF blur (random width)
        if torch.rand(1) < 0.6:
            x = _gaussian_blur(x, 0.3 + 1.4 * torch.rand(1).item())
        # additive detector noise, sigma ~1-5% of the image std
        if torch.rand(1) < 0.6:
            s = x.std() + 1e-6
            x = x + torch.randn_like(x) * (s * (0.01 + 0.04 * torch.rand(1).item()))
        # pixelation: downsample 2x then bilinear up (coarser pixel scale)
        if torch.rand(1) < 0.4:
            H, W = x.shape[-2:]
            x = F.interpolate(F.interpolate(x, size=(H // 2, W // 2), mode="area"),
                              size=(H, W), mode="bilinear", align_corners=False)
    return x


class ShardDataset(torch.utils.data.Dataset):
    """Memory-mapped dataset over preprocessed shards.

    Expects a directory of `shard_XXXXX_x.npy` (float16, N x H x W) and
    `shard_XXXXX_y.npy` (int8, N) files.
    """

    def __init__(self, shard_dir, repeat3: bool = True):
        shard_dir = Path(shard_dir)
        x_files = sorted(shard_dir.glob("shard_*_x.npy"))
        y_files = sorted(shard_dir.glob("shard_*_y.npy"))
        if not x_files:
            raise FileNotFoundError(f"no shards found in {shard_dir}")
        assert len(x_files) == len(y_files), "mismatched x/y shard counts"
        self.xs = [np.load(f, mmap_mode="r") for f in x_files]
        self.ys = [np.load(f, mmap_mode="r") for f in y_files]
        self.counts = [int(len(y)) for y in self.ys]
        self.offsets = np.cumsum([0] + self.counts[:-1]).astype(np.int64)
        self.n = int(sum(self.counts))
        self.repeat3 = repeat3

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        shard = int(np.searchsorted(self.offsets, i, side="right") - 1)
        j = i - self.offsets[shard]
        x = self.xs[shard][j].astype(np.float32)[None, ...]  # (1, H, W)
        if self.repeat3:
            x = np.repeat(x, 3, axis=0)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.ys[shard][j])


def iter_image_files(directory):
    """Yield image files in a directory (recursive), sorted."""
    d = Path(directory)
    if not d.is_dir():
        return
    for p in sorted(d.rglob("*")):
        if p.suffix.lower() in _IMAGE_EXTS:
            yield p
