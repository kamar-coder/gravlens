"""Model factory: ImageNet-pretrained backbones + a custom polar (physics-
informed) lensing network, all with a 1-logit head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import (
    resnet18, resnet34, resnet50,
    efficientnet_b0,
    vit_b_16,
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    EfficientNet_B0_Weights, ViT_B_16_Weights,
)

MODEL_NAMES = ("resnet18", "resnet34", "resnet50", "efficientnet_b0", "vit_b16", "polarnet", "polarnet2")


def get_model(name: str, pretrained: bool = True, image_size: int = 224) -> nn.Module:
    """Return a binary classifier (single output logit)."""
    if name == "resnet18":
        w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "resnet34":
        w = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet34(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "resnet50":
        w = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "efficientnet_b0":
        w = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif name == "vit_b16":
        w = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = vit_b_16(weights=w, image_size=image_size)
        m.heads.head = nn.Linear(m.heads.head.in_features, 1)
    elif name == "polarnet":
        return PolarNet(in_ch=3)
    elif name == "polarnet2":
        return PolarNet2(in_ch=3)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return m


def freeze_backbone(model: nn.Module):
    """Freeze every parameter except the final classification head.

    ResNet head is `fc`, EfficientNet head is `classifier`, ViT head is `heads`.
    """
    for n, p in model.named_parameters():
        p.requires_grad = (n.startswith("fc")
                           or n.startswith("classifier")
                           or n.startswith("heads"))
    return [p for p in model.parameters() if p.requires_grad]


def _polar_grid(H, W, n_theta, n_r, device):
    """Sampling grid for torch.grid_sample: maps polar (theta, r) -> (x, y).

    Output shape (n_theta, n_r, 2) with coordinates in [-1, 1].
    theta (angle) runs down the rows, r (radius) runs across the columns.
    """
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    r_max = min(cy, cx, H - 1 - cy, W - 1 - cx)
    theta = torch.linspace(0.0, 2 * torch.pi, n_theta, device=device)
    r = torch.linspace(0.0, r_max, n_r, device=device)
    TH, RR = torch.meshgrid(theta, r, indexing="ij")  # (n_theta, n_r)
    xs = cx + RR * torch.cos(TH)
    ys = cy + RR * torch.sin(TH)
    gx = 2.0 * xs / max(W - 1, 1) - 1.0
    gy = 2.0 * ys / max(H - 1, 1) - 1.0
    return torch.stack([gx, gy], dim=-1)  # (n_theta, n_r, 2)


def _cyclic_theta_conv(x, conv, pad_r, pad_theta):
    """Conv2d with zero-padding in r (width) and CIRCULAR padding in theta
    (height). Circular theta => exact rotation equivariance: rotating the input
    is a cyclic shift of the output, so the logit is rotation-invariant."""
    x = F.pad(x, (pad_r, pad_r, 0, 0))                           # zero-pad radius
    x = F.pad(x, (0, 0, pad_theta, pad_theta), mode="circular")  # wrap theta
    return conv(x)


class PolarNet(nn.Module):
    """Physics-informed lensing classifier (trained from scratch).

    Encodes the geometry we measured on the data:
      1. polar resample        ->  tangential arcs become vertical bars,
      2. subtract azimuthal mean -> isolate the NON-circular (arc) signal,
      3. angular-long / radial-narrow kernels + circular theta padding
         ->  rotation-equivariant, arc-shaped feature detection.
    """

    def __init__(self, n_theta: int = 96, n_r: int = 64, in_ch: int = 3,
                 width: int = 64):
        super().__init__()
        self.n_theta, self.n_r = n_theta, n_r
        self.conv1 = nn.Conv2d(in_ch, width, (7, 3))
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, 2 * width, (7, 3))
        self.bn2 = nn.BatchNorm2d(2 * width)
        self.conv3 = nn.Conv2d(2 * width, 2 * width, (7, 3))
        self.bn3 = nn.BatchNorm2d(2 * width)
        self.head = nn.Linear(2 * width, 1)
        self._grid_cache = None  # plain attribute, NOT saved in state_dict

    def forward(self, x):
        B, C, H, W = x.shape
        key = (H, W, x.device)
        if self._grid_cache is None or self._grid_cache[0] != key:
            self._grid_cache = (key, _polar_grid(H, W, self.n_theta, self.n_r, x.device))
        grid = self._grid_cache[1].unsqueeze(0).expand(B, -1, -1, -1)
        P = F.grid_sample(x, grid, mode="bilinear", align_corners=True)
        # P: (B, C, theta, r)  ->  theta is the row (height) axis, r the width.
        sym = P.mean(dim=2, keepdim=True)   # azimuthal mean (circular part)
        asym = P - sym                       # arcs / multiple images
        h = F.relu(self.bn1(_cyclic_theta_conv(asym, self.conv1, 1, 3)))
        h = F.relu(self.bn2(_cyclic_theta_conv(h, self.conv2, 1, 3)))
        h = F.relu(self.bn3(_cyclic_theta_conv(h, self.conv3, 1, 3)))
        h = h.mean(dim=(2, 3))               # pool over theta and r
        return self.head(h)                   # (B, 1) — train.py squeezes dim 1


def _flux_centroid(x, size: int = 16):
    """Differentiable 'center of brightness' on a downsampled image.

    Downsampling makes the centroid track the large-scale lens galaxy rather
    than the thin arc, so it is robust. Returns (cy, cx) in pixel coords.
    """
    B, C, H, W = x.shape
    I = x.mean(dim=1, keepdim=True)                       # (B, 1, H, W)
    I = F.interpolate(I, size=(size, size), mode="bilinear",
                      align_corners=False).squeeze(1)      # (B, s, s)
    I = torch.relu(I) + 1e-3
    yy = torch.arange(size, device=x.device, dtype=x.dtype).view(1, size, 1)
    xx = torch.arange(size, device=x.device, dtype=x.dtype).view(1, 1, size)
    cy = (I * yy).sum(dim=(1, 2)) / I.sum(dim=(1, 2))
    cx = (I * xx).sum(dim=(1, 2)) / I.sum(dim=(1, 2))
    return cy / (size - 1) * (H - 1), cx / (size - 1) * (W - 1)


def _polar_grid_batch(H, W, n_theta, n_r, cy, cx, device):
    """Per-sample polar grid centered on the estimated lens center (cy, cx)."""
    B = cy.shape[0]
    r_max = min(H, W) / 2.0 - 1.0
    theta = torch.linspace(0.0, 2 * torch.pi, n_theta, device=device)
    r = torch.linspace(0.0, r_max, n_r, device=device)
    TH, RR = torch.meshgrid(theta, r, indexing="ij")       # (T, R)
    xs = cx[:, None, None] + RR[None] * torch.cos(TH)[None]
    ys = cy[:, None, None] + RR[None] * torch.sin(TH)[None]
    gx = 2.0 * xs / max(W - 1, 1) - 1.0
    gy = 2.0 * ys / max(H - 1, 1) - 1.0
    return torch.stack([gx, gy], dim=-1)                   # (B, T, R, 2)


class PolarNet2(nn.Module):
    """PolarNet v2 — ADAPTIVE center (fixes v1's off-center assumption).

    v1 polar-resampled around the image center, which is true for Silver sims
    but often FALSE for real cutouts. v2 estimates the lens center from the
    flux centroid (downsampled, robust to the arc) and polar-resamples around
    it, so off-center real lenses are handled.
    """

    def __init__(self, n_theta: int = 96, n_r: int = 64, in_ch: int = 3,
                 width: int = 96):
        super().__init__()
        self.n_theta, self.n_r = n_theta, n_r
        self.conv1 = nn.Conv2d(in_ch, width, (7, 3))
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, 2 * width, (7, 3))
        self.bn2 = nn.BatchNorm2d(2 * width)
        self.conv3 = nn.Conv2d(2 * width, 2 * width, (7, 3))
        self.bn3 = nn.BatchNorm2d(2 * width)
        self.head = nn.Linear(2 * width, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        cy, cx = _flux_centroid(x)
        grid = _polar_grid_batch(H, W, self.n_theta, self.n_r, cy, cx, x.device)
        P = F.grid_sample(x, grid, mode="bilinear", align_corners=True)
        # P: (B, C, theta, r)
        sym = P.mean(dim=2, keepdim=True)   # azimuthal mean (circular part)
        asym = P - sym                       # arcs / multiple images
        h = F.relu(self.bn1(_cyclic_theta_conv(asym, self.conv1, 1, 3)))
        h = F.relu(self.bn2(_cyclic_theta_conv(h, self.conv2, 1, 3)))
        h = F.relu(self.bn3(_cyclic_theta_conv(h, self.conv3, 1, 3)))
        h = h.mean(dim=(2, 3))
        return self.head(h)                   # (B, 1)
