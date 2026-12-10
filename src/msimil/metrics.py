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


def fit_temperature(logits, y) -> float:
    """Temperature scaling (Guo et al., 2017): find T so that sigmoid(logit / T)
    gives well-calibrated probabilities. Doesn't change ranking (AUROC), but
    makes "0.8" actually mean ~80%. Grid search on the validation set: robust
    for tiny sets where gradient-based fitting can blow up."""
    z, y = np.asarray(logits, float), np.asarray(y, float)
    if len(np.unique(y)) < 2:
        return 1.0
    best_T, best_nll = 1.0, np.inf
    for T in np.logspace(-1, 1.3, 120):  # 0.1 .. 20
        p = np.clip(1 / (1 + np.exp(-z / T)), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    return best_T


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    t = float(thr[np.argmax(tpr - fpr)])
    # roc_curve's first threshold is +inf; it wins when no cut beats chance.
    return t if np.isfinite(t) else 0.5


def patient_level(pred: pd.DataFrame) -> pd.DataFrame:
    """Average slide probabilities per patient (the clinically relevant unit)."""
    agg = {"label": ("label", "first"), "prob": ("prob", "mean")}
    if "threshold" in pred.columns:
        agg["threshold"] = ("threshold", "first")
    return pred.groupby("patient_id").agg(**agg).reset_index()


def summarize(y, p, threshold=0.5) -> dict:
    """threshold: a scalar, or one threshold per case (e.g. per CV fold)."""
    y, p, threshold = np.asarray(y), np.asarray(p), np.asarray(threshold, float)
    auc, lo, hi = bootstrap_auc(y, p)
    out = {"auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi, "n": int(len(y)), "n_pos": int(y.sum())}
    if len(np.unique(y)) == 2:
        out["auprc"] = float(average_precision_score(y, p))
        yhat = (p >= threshold).astype(int)
        out["balanced_acc"] = float(balanced_accuracy_score(y, yhat))
        out["sensitivity"] = float(yhat[y == 1].mean())
        out["specificity"] = float(1 - yhat[y == 0].mean())
        out["threshold"] = float(threshold.mean())
        out["brier"] = float(np.mean((p - y) ** 2))
        out["ece"] = expected_calibration_error(y, p)
    return out
