"""Patch-level quality control.

The tissue mask is computed on a low-res thumbnail, so some kept patches are
still junk at full resolution: out-of-focus regions, mostly-glass edges, and
marker pen. Feeding junk to the model adds noise to every bag; filtering it
is a cheap, reliable accuracy win.
"""
from __future__ import annotations

import numpy as np


def laplacian_variance(rgb: np.ndarray) -> float:
    """Focus measure: variance of the Laplacian of the grey image (low = blurry)."""
    g = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def white_fraction(rgb: np.ndarray, thresh: int = 220) -> float:
    return float(np.all(rgb > thresh, axis=-1).mean())


def pen_fraction(rgb: np.ndarray) -> float:
    """Fraction of pixels that look like blue/green/black marker, not H&E.
    H&E is pink-purple: red channel is high relative to green."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    blue = (b > r + 30) & (b > g + 10)
    green = (g > r + 20) & (g > b)
    black = (r < 60) & (g < 60) & (b < 60)
    return float((blue | green | black).mean())


def patch_ok(rgb: np.ndarray, min_focus: float = 15.0, max_white: float = 0.6, max_pen: float = 0.2) -> bool:
    return (
        white_fraction(rgb) <= max_white
        and pen_fraction(rgb) <= max_pen
        and laplacian_variance(rgb) >= min_focus
    )
