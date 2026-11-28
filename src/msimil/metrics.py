"""Evaluation helpers: AUROC with bootstrap CIs and patient-level aggregation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve,
)


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def bootstrap_auc(y, p, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC and 95% CI, resampling cases with replacement."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = (np.percentile(aucs, [2.5, 97.5]) if aucs else (np.nan, np.nan))
    return safe_auc(y, p), float(lo), float(hi)


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def patient_level(pred: pd.DataFrame) -> pd.DataFrame:
    """Average slide probabilities per patient (the clinically relevant unit)."""
    return pred.groupby("patient_id").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()


def summarize(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    auc, lo, hi = bootstrap_auc(y, p)
    out = {"auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi, "n": int(len(y)), "n_pos": int(y.sum())}
    if len(np.unique(y)) == 2:
        out["auprc"] = float(average_precision_score(y, p))
        yhat = (p >= threshold).astype(int)
        out["balanced_acc"] = float(balanced_accuracy_score(y, yhat))
        out["sensitivity"] = float(yhat[y == 1].mean())
        out["specificity"] = float(1 - yhat[y == 0].mean())
        out["threshold"] = float(threshold)
    return out
