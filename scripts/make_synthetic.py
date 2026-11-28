"""Generate a synthetic dataset so you can test the whole pipeline in minutes.

Two things are created:
1. Feature bags (data/synthetic/features/*.h5): MSS bags are pure noise;
   MSI-H bags hide a small fraction (default 3%) of 'signal' patches. Mean
   pooling dilutes that signal, attention can find it, so ABMIL should clearly
   beat the mean-pool baseline. That's the whole argument for MIL in one toy.
2. A few fake 'slides' (data/synthetic/slides/*.png): pink tissue blobs on a
   white background, to exercise tiling, feature extraction, heatmaps and the
   web demo without downloading real data.

    python scripts/make_synthetic.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter


def make_bags(out: Path, n_patients=200, dim=64, pos_frac=0.3, signal_frac=0.03,
              batch_effect=0.5, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    fdir = out / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in range(n_patients):
        label = int(rng.random() < pos_frac)
        for s in range(rng.integers(1, 3)):  # 1-2 slides per patient
            n = int(rng.integers(300, 1500))
            feats = rng.normal(size=(n, dim)).astype(np.float32)
            # Slide-level 'staining/scanner batch effect': a random shift shared by
            # every patch of the slide. Real TCGA has this (site-specific staining).
            # It swamps the averaged signal, so mean pooling struggles.
            feats += rng.normal(scale=batch_effect, size=dim).astype(np.float32)
            side = int(np.sqrt(n)) + 1
            coords = np.stack([np.arange(n) % side, np.arange(n) // side], 1) * 224
            if label:
                k = max(1, int(n * signal_frac))
                idx = rng.choice(n, k, replace=False)
                feats[idx] += 5.0 * direction  # tumour-like 'MSI morphology'
            sid = f"SYN-{p:04d}-S{s}"
            with h5py.File(fdir / f"{sid}.h5", "w") as f:
                f.create_dataset("features", data=feats.astype(np.float16))
                f.create_dataset("coords", data=coords.astype(np.int64))
                f.attrs.update(src_size=224, patch_size=224, mpp=0.5, width=side * 224,
                               height=side * 224, encoder="synthetic", slide=sid)
            rows.append({"slide_id": sid, "patient_id": f"SYN-{p:04d}", "label": label})
    df = pd.DataFrame(rows)
    df.to_csv(out / "labels.csv", index=False)
    print(f"[synthetic] {len(df)} bags, {df.patient_id.nunique()} patients, "
          f"{int(df.label.sum())} positive slides -> {out}")


def make_slides(out: Path, n=4, size=3000, seed=0):
    rng = np.random.default_rng(seed)
    sdir = out / "slides"
    sdir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = Image.new("RGB", (size, size), (243, 241, 245))
        d = ImageDraw.Draw(img)
        for _ in range(6):
            cx, cy = rng.integers(400, size - 400, 2)
            rx, ry = rng.integers(200, 600, 2)
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(214, 140, 182))
        arr = np.asarray(img.filter(ImageFilter.GaussianBlur(3))).astype(np.int16)
        arr += rng.integers(-25, 25, arr.shape, dtype=np.int16)  # texture
        # purple 'nuclei' dots
        tissue = arr[..., 1] < 200
        dots = (rng.random(arr.shape[:2]) < 0.01) & tissue
        arr[dots] = (90, 40, 130)
        Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(sdir / f"SYNSLIDE-{i}.png")
    print(f"[synthetic] {n} fake slides -> {sdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--patients", type=int, default=200)
    ap.add_argument("--signal-frac", type=float, default=0.03)
    a = ap.parse_args()
    out = Path(a.out)
    make_bags(out, n_patients=a.patients, signal_frac=a.signal_frac)
    make_slides(out)
