"""Bag datasets and leakage-safe splits.

The labels CSV must have columns: slide_id, patient_id, label (0=MSS, 1=MSI-H).
Features live at <features_dir>/<slide_id>.h5.

Two split modes:
- group_by="patient": no patient in two splits. One TCGA patient can have
  several slides; mixing them lets the model recognise the patient instead of
  the biology and inflates AUROC.
- group_by="site": no *hospital* in two splits (TCGA tissue-source site, the
  2 characters after "TCGA-"). Harder and more honest: it measures how the model
  does on a hospital it has never seen, which is what deployment looks like.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset


def site_of(patient_id: str) -> str:
    """TCGA-AA-3511 -> 'AA'. Non-TCGA IDs fall back to the patient ID itself."""
    parts = str(patient_id).split("-")
    return parts[1] if len(parts) >= 3 and parts[0] == "TCGA" else str(patient_id)


def _n_patches(h5_path: Path) -> int:
    with h5py.File(h5_path, "r") as f:
        return int(f["features"].shape[0])


def load_labels(csv_path: str | Path, features_dir: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"slide_id", "patient_id", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    df["label"] = df["label"].astype(int)
    if "site_id" not in df.columns:
        df["site_id"] = df["patient_id"].map(site_of)
    if features_dir is not None:
        exists = df["slide_id"].map(lambda s: (Path(features_dir) / f"{s}.h5").exists())
        n_drop = int((~exists).sum())
        if n_drop:
            print(f"[data] {n_drop} slides have no feature file yet; skipping them.")
        df = df[exists].reset_index(drop=True)
        n_patches = df["slide_id"].map(lambda s: _n_patches(Path(features_dir) / f"{s}.h5"))
        if (n_patches == 0).any():
            print(f"[data] {int((n_patches == 0).sum())} slides have 0 patches (no tissue passed QC); skipping them.")
            df = df[n_patches > 0].reset_index(drop=True)
    return df


def patient_folds(df: pd.DataFrame, n_folds: int = 5, val_frac: float = 0.15, seed: int = 0,
                  group_by: str = "patient"):
    """Yield (train_idx, val_idx, test_idx) per fold, grouped (by patient or site)
    and stratified by label. Validation is carved out of the training groups."""
    col = {"patient": "patient_id", "site": "site_id"}[group_by]
    y, g = df["label"].values, df[col].values
    n_groups = len(np.unique(g))
    if n_groups < n_folds + 2:
        raise ValueError(f"Only {n_groups} distinct {group_by}s; need at least {n_folds + 2} for "
                         f"{n_folds}-fold CV. Use fewer folds or group_by=patient.")
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (trval, test) in enumerate(outer.split(df, y, g)):
        n_inner = max(2, min(int(round(1 / val_frac)), len(np.unique(g[trval]))))
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + fold)
        tr_rel, va_rel = next(inner.split(trval, y[trval], g[trval]))
        yield trval[tr_rel], trval[va_rel], test


class BagDataset(Dataset):
    """Returns (features [N, D] float32, label int, slide_id).

    Training-time augmentation (feature space, so it's free):
    - max_patches: random subsample of large bags (bounds memory)
    - instance_drop: randomly drop this fraction of patches every step, so the
      model can't rely on any single patch
    - feat_noise: Gaussian noise (relative to the per-dim std) on every feature
    - bag_shift: one random offset added to ALL patches of the bag. Slide-level
      offsets are what stain/scanner differences look like in feature space;
      randomising them stops the model memorising slides (or hospitals) by
      their "colour" and forces it to use patch-level morphology. It's the
      feature-space version of colour augmentation.
    """

    def __init__(self, df: pd.DataFrame, features_dir: str | Path, max_patches: int | None = None,
                 train: bool = False, instance_drop: float = 0.0, feat_noise: float = 0.0,
                 bag_shift: float = 0.0):
        self.df = df.reset_index(drop=True)
        self.dir = Path(features_dir)
        self.max_patches = max_patches
        self.train = train
        self.instance_drop = instance_drop
        self.feat_noise = feat_noise
        self.bag_shift = bag_shift

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with h5py.File(self.dir / f"{row.slide_id}.h5", "r") as f:
            feats = f["features"][:].astype(np.float32)
        if self.train:
            n = len(feats)
            keep = n
            if self.instance_drop > 0:
                keep = max(1, int(round(n * (1 - self.instance_drop))))
            if self.max_patches:
                keep = min(keep, self.max_patches)
            if keep < n:
                feats = feats[np.random.choice(n, keep, replace=False)]
            if self.feat_noise > 0 or self.bag_shift > 0:
                std = feats.std(0, keepdims=True) + 1e-6
            if self.feat_noise > 0:
                feats = feats + np.random.randn(*feats.shape).astype(np.float32) * self.feat_noise * std
            if self.bag_shift > 0:
                feats = feats + np.random.randn(1, feats.shape[1]).astype(np.float32) * self.bag_shift * std
        return torch.from_numpy(feats), int(row.label), row.slide_id
