"""Macenko stain normalisation (Macenko et al., ISBI 2009).

H&E colour varies a lot between hospitals (stain batches, scanners). Models
can latch onto that colour instead of the morphology, and TCGA is known to have
this site bias. Macenko estimates each slide's haematoxylin and eosin colour
vectors and re-maps them to a fixed reference, so every slide "looks" stained
in the same lab.

The stain matrix is fitted ONCE per slide (on thumbnail tissue pixels) and
then applied to every patch, which is far more stable than fitting per patch.
"""
from __future__ import annotations

import numpy as np

# Reference H&E stain vectors and max concentrations (from the original
# Macenko implementation, widely used as a default target).
HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MAX_C_REF = np.array([1.9705, 1.0308])


class MacenkoNormalizer:
    def __init__(self, Io: int = 240, alpha: float = 1.0, beta: float = 0.15):
        self.Io, self.alpha, self.beta = Io, alpha, beta
        self.HE = None
        self.maxC = None

    def _od(self, rgb: np.ndarray) -> np.ndarray:
        rgb = rgb.reshape(-1, 3).astype(np.float64)
        return -np.log((rgb + 1) / self.Io)

    def fit(self, rgb: np.ndarray, mask: np.ndarray | None = None) -> "MacenkoNormalizer":
        """rgb: [H, W, 3] uint8 (e.g. a thumbnail); mask: optional tissue mask [H, W]."""
        od = self._od(rgb)
        if mask is not None:
            od = od[mask.reshape(-1)]
        od = od[np.all(od > self.beta, axis=1)]  # drop near-transparent pixels
        if len(od) < 100:
            return self  # not enough tissue: leave unfitted (identity transform)

        _, eigvecs = np.linalg.eigh(np.cov(od.T))
        plane = eigvecs[:, 1:3]  # two largest eigenvectors
        proj = od @ plane
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        lo, hi = np.percentile(phi, [self.alpha, 100 - self.alpha])
        v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
        v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
        # Haematoxylin is the vector with the larger red OD component.
        HE = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)
        HE *= np.sign(HE.sum(0, keepdims=True))  # keep vectors positive
        HE /= np.linalg.norm(HE, axis=0, keepdims=True)

        C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
        self.HE = HE
        self.maxC = np.maximum(np.percentile(C, 99, axis=1), 1e-6)
        return self

    @property
    def fitted(self) -> bool:
        return self.HE is not None

    def transform(self, rgb: np.ndarray) -> np.ndarray:
        """Normalise an [H, W, 3] uint8 patch. Identity if not fitted."""
        if not self.fitted:
            return rgb
        h, w, _ = rgb.shape
        od = self._od(rgb)
        C = np.linalg.lstsq(self.HE, od.T, rcond=None)[0]
        C *= (MAX_C_REF / self.maxC)[:, None]
        out = self.Io * np.exp(-HE_REF @ C)
        return np.clip(out.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
