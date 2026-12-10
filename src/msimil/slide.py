"""Uniform access to whole-slide images.

Real TCGA slides (.svs) are read with OpenSlide. Ordinary images (.png/.jpg/.tif)
fall back to Pillow so you can try the pipeline on small images without OpenSlide.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # slides are huge; we trust our own inputs

WSI_SUFFIXES = {".svs", ".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif", ".tif", ".tiff"}


class Slide:
    """Minimal slide interface: dimensions, microns-per-pixel, read_region, thumbnail."""

    def __init__(self, path: str | Path, default_mpp: float = 0.5):
        self.path = Path(path)
        self._osr = None
        self._img = None
        if self.path.suffix.lower() in WSI_SUFFIXES:
            try:
                import openslide  # noqa: WPS433 (optional dependency)

                self._osr = openslide.OpenSlide(str(self.path))
            except Exception:  # not a pyramidal file or openslide missing
                self._osr = None
        if self._osr is None:
            self._img = Image.open(self.path).convert("RGB")

        self.mpp = self._read_mpp(default_mpp)

    # ------------------------------------------------------------------ meta
    def _read_mpp(self, default: float) -> float:
        if self._osr is not None:
            props = self._osr.properties
            for key in ("openslide.mpp-x", "aperio.MPP"):
                if key in props:
                    try:
                        return float(props[key])
                    except ValueError:
                        pass
        return default

    @property
    def dimensions(self) -> tuple[int, int]:
        if self._osr is not None:
            return self._osr.dimensions
        return self._img.size

    # ---------------------------------------------------------------- pixels
    def read_region(self, x: int, y: int, size: int) -> Image.Image:
        """Read a `size`x`size` RGB region at level 0, top-left (x, y)."""
        if self._osr is not None:
            return self._osr.read_region((x, y), 0, (size, size)).convert("RGB")
        return self._img.crop((x, y, x + size, y + size))

    def read_patch(self, x: int, y: int, src_size: int, out_size: int) -> Image.Image:
        """Read a level-0 patch of `src_size` and resize to `out_size`.

        Uses the best pyramid level so we don't load full-resolution pixels
        when downsampling (big speedup on 40x slides).
        """
        if self._osr is not None and src_size > out_size:
            ds = src_size / out_size
            level = self._osr.get_best_level_for_downsample(ds)
            lvl_ds = self._osr.level_downsamples[level]
            lvl_size = int(round(src_size / lvl_ds))
            img = self._osr.read_region((x, y), level, (lvl_size, lvl_size)).convert("RGB")
        else:
            img = self.read_region(x, y, src_size)
        if img.size != (out_size, out_size):
            img = img.resize((out_size, out_size), Image.BILINEAR)
        return img

    def thumbnail(self, max_size: int = 2048) -> Image.Image:
        if self._osr is not None:
            return self._osr.get_thumbnail((max_size, max_size)).convert("RGB")
        img = self._img.copy()
        img.thumbnail((max_size, max_size))
        return img

    def close(self) -> None:
        if self._osr is not None:
            self._osr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.uint8)
