"""Bag datasets and leakage-safe, patient-level splits.

The labels CSV must have columns: slide_id, patient_id, label (0=MSS, 1=MSI-H).
Features live at <features_dir>/<slide_id>.h5.

Why patient-level splits? One TCGA patient can have several slides. If slides
of the same patient land in train AND test, the model can recognise the
patient instead of the biology and your AUROC is inflated.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset


def load_labels(csv_path: str | Path, features_dir: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"slide_id", "patient_id", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    df["label"] = df["label"].astype(int)
    if features_dir is not None:
        exists = df["slide_id"].map(lambda s: (Path(features_dir) / f"{s}.h5").exists())
        n_drop = int((~exists).sum())
        if n_drop:
            print(f"[data] {n_drop} slides have no feature file yet; skipping them.")
        df = df[exists].reset_index(drop=True)
    return df


def patient_folds(df: pd.DataFrame, n_folds: int = 5, val_frac: float = 0.15, seed: int = 0):
    """Yield (train_idx, val_idx, test_idx) per fold, grouped by patient and
    stratified by label. Validation is carved out of the training patients."""
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y, g = df["label"].values, df["patient_id"].values
    for fold, (trval, test) in enumerate(outer.split(df, y, g)):
        n_inner = max(2, int(round(1 / val_frac)))
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + fold)
        tr_rel, va_rel = next(inner.split(trval, y[trval], g[trval]))
        yield trval[tr_rel], trval[va_rel], test


class BagDataset(Dataset):
    """Returns (features [N, D] float32, label int, slide_id)."""

    def __init__(self, df: pd.DataFrame, features_dir: str | Path, max_patches: int | None = None, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.dir = Path(features_dir)
        self.max_patches = max_patches
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with h5py.File(self.dir / f"{row.slide_id}.h5", "r") as f:
            feats = f["features"][:]
        if self.train and self.max_patches and len(feats) > self.max_patches:
            # Random patch subsampling = cheap augmentation + bounded memory.
            idx = np.random.choice(len(feats), self.max_patches, replace=False)
            feats = feats[idx]
        return torch.from_numpy(feats.astype(np.float32)), int(row.label), row.slide_id
