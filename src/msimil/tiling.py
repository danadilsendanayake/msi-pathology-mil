"""Tissue detection and patch-grid generation.

Steps:
1. Make a low-res thumbnail.
2. Find tissue with Otsu thresholding on HSV saturation (stained tissue is
   saturated; glass background is white/grey), then clean up with morphology.
3. Lay a non-overlapping grid of patches at the target magnification and keep
   patches whose footprint is mostly tissue.

Coordinates are stored at level 0 so any later step can re-read the pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .slide import Slide


@dataclass
class TileConfig:
    target_mpp: float = 0.5  # ~20x magnification
    patch_size: int = 224  # output pixels per patch
    min_tissue: float = 0.5  # fraction of patch that must be tissue
    thumb_size: int = 2048
    max_patches: int | None = None  # random subsample cap (None = keep all)
    seed: int = 0


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu's method on uint8 values, no extra dependencies."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    bins = np.arange(256)
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu0_num = np.cumsum(hist * bins)
    mu_total = mu0_num[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu0_num / w0
        mu1 = (mu_total - mu0_num) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between = np.nan_to_num(between)
    return float(np.argmax(between))


def tissue_mask(thumb: Image.Image) -> np.ndarray:
    """Boolean mask (H, W) of tissue in a thumbnail."""
    hsv = np.asarray(thumb.convert("HSV"))
    sat = hsv[..., 1]
    val = hsv[..., 2]
    t = max(otsu_threshold(sat), 15.0)  # floor guards against near-empty slides
    mask = (sat > t) & (val > 30)  # val>30 drops black pen/ink and edges
    # Morphological clean-up: close small holes, drop specks.
    m = Image.fromarray((mask * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # close
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))  # open
    return np.asarray(m) > 127


def patch_coords(slide: Slide, cfg: TileConfig) -> tuple[np.ndarray, int]:
    """Return (coords[N,2] level-0 top-left xy, src_size level-0 patch side)."""
    W, H = slide.dimensions
    src_size = max(1, int(round(cfg.patch_size * cfg.target_mpp / slide.mpp)))

    thumb = slide.thumbnail(cfg.thumb_size)
    mask = tissue_mask(thumb)
    sx = mask.shape[1] / W
    sy = mask.shape[0] / H

    xs = np.arange(0, W - src_size + 1, src_size)
    ys = np.arange(0, H - src_size + 1, src_size)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 2), dtype=np.int64), src_size

    # Integral image => O(1) tissue fraction per patch.
    integ = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    gx, gy = np.meshgrid(xs, ys)
    x0 = np.clip((gx * sx).astype(int), 0, mask.shape[1])
    y0 = np.clip((gy * sy).astype(int), 0, mask.shape[0])
    x1 = np.clip(((gx + src_size) * sx).astype(int), 0, mask.shape[1])
    y1 = np.clip(((gy + src_size) * sy).astype(int), 0, mask.shape[0])
    x1 = np.maximum(x1, x0 + 1)
    y1 = np.maximum(y1, y0 + 1)
    area = (x1 - x0) * (y1 - y0)
    tissue = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    frac = tissue / area

    keep = frac >= cfg.min_tissue
    coords = np.stack([gx[keep], gy[keep]], axis=1).astype(np.int64)

    if cfg.max_patches is not None and len(coords) > cfg.max_patches:
        rng = np.random.default_rng(cfg.seed)
        idx = np.sort(rng.choice(len(coords), cfg.max_patches, replace=False))
        coords = coords[idx]
    return coords, src_size
