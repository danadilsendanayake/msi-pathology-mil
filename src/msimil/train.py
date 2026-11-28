"""Training loop with patient-level cross-validation and early stopping."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import BagDataset, load_labels, patient_folds
from .features import pick_device
from .metrics import patient_level, safe_auc, summarize, youden_threshold
from .model import build_model


@dataclass
class TrainConfig:
    labels_csv: str = "data/labels.csv"
    features_dir: str = "data/features/resnet50_trunc"
    out_dir: str = "runs/abmil"
    model: str = "abmil"
    in_dim: int | None = None  # inferred from features if None
    embed_dim: int = 512
    attn_dim: int = 256
    dropout: float = 0.25
    lr: float = 2e-4
    weight_decay: float = 1e-4
    epochs: int = 40
    patience: int = 10
    max_patches: int | None = 8000
    n_folds: int = 5
    folds_to_run: list[int] | None = None  # e.g. [0] for a quick run
    seed: int = 0
    device: str = "auto"
    extra: dict = field(default_factory=dict)


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _infer_dim(features_dir: str, slide_id: str) -> int:
    import h5py

    with h5py.File(Path(features_dir) / f"{slide_id}.h5", "r") as f:
        return int(f["features"].shape[1])


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    for x, y, sid in loader:
        logits = model(x.to(device))
        prob = torch.softmax(logits, -1)[0, 1].item()
        rows.append({"slide_id": sid[0], "label": int(y.item()), "prob": prob})
    return pd.DataFrame(rows)


def train_one_fold(cfg: TrainConfig, df: pd.DataFrame, tr, va, te, fold: int, device) -> dict:
    fold_dir = Path(cfg.out_dir) / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed + fold)

    dtr, dva, dte = df.iloc[tr], df.iloc[va], df.iloc[te]
    # Leakage check: no patient appears in two splits.
    pt = [set(d.patient_id) for d in (dtr, dva, dte)]
    assert not (pt[0] & pt[1] or pt[0] & pt[2] or pt[1] & pt[2]), "patient leakage!"

    mk = lambda d, train: DataLoader(  # noqa: E731
        BagDataset(d, cfg.features_dir, cfg.max_patches, train=train),
        batch_size=1, shuffle=train, num_workers=0,
    )
    ltr, lva, lte = mk(dtr, True), mk(dva, False), mk(dte, False)

    model = build_model(
        cfg.model, in_dim=cfg.in_dim, embed_dim=cfg.embed_dim, attn_dim=cfg.attn_dim, dropout=cfg.dropout
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    # MSI-H is ~15% of colorectal cancers: weight the loss so the model
    # doesn't just predict "MSS" for everything.
    n_pos = max(1, int(dtr.label.sum()))
    n_neg = max(1, len(dtr) - n_pos)
    weight = torch.tensor([1.0, n_neg / n_pos], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    best_auc, best_epoch, bad, history = -1.0, -1, 0, []
    ckpt = fold_dir / "best.pt"
    for epoch in range(cfg.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _ in ltr:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        val = predict(model, lva, device)
        val_auc = safe_auc(val.label, val.prob)
        score = val_auc if not np.isnan(val_auc) else -total
        history.append({"epoch": epoch, "train_loss": total / len(ltr), "val_auroc": val_auc})
        print(f"  fold {fold} epoch {epoch:02d}  loss {total/len(ltr):.4f}  val AUROC {val_auc:.3f}  ({time.time()-t0:.1f}s)")
        if score > best_auc:
            best_auc, best_epoch, bad = score, epoch, 0
            torch.save({"model": model.state_dict(), "config": asdict(cfg)}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  early stop at epoch {epoch} (best {best_epoch})")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    val = predict(model, lva, device)
    thr = youden_threshold(val.label, val.prob) if val.label.nunique() == 2 else 0.5
    test = predict(model, lte, device).merge(df[["slide_id", "patient_id"]], on="slide_id")
    test["fold"] = fold
    test.to_csv(fold_dir / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)

    pat = patient_level(test)
    res = {
        "fold": fold, "best_epoch": best_epoch, "threshold": thr,
        "slide": summarize(test.label, test.prob, thr),
        "patient": summarize(pat.label, pat.prob, thr),
    }
    (fold_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"  fold {fold} TEST patient AUROC {res['patient']['auroc']:.3f}")
    return res


def run_cv(cfg: TrainConfig) -> dict:
    device = pick_device(cfg.device)
    df = load_labels(cfg.labels_csv, cfg.features_dir)
    if len(df) == 0:
        raise SystemExit("No slides with features found. Run feature extraction first.")
    if cfg.in_dim is None:
        cfg.in_dim = _infer_dim(cfg.features_dir, df.slide_id.iloc[0])
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"[train] {len(df)} slides, {df.patient_id.nunique()} patients, "
          f"{int(df.label.sum())} MSI-H slides, device={device}, in_dim={cfg.in_dim}")

    results, all_preds = [], []
    for fold, (tr, va, te) in enumerate(patient_folds(df, cfg.n_folds, seed=cfg.seed)):
        if cfg.folds_to_run is not None and fold not in cfg.folds_to_run:
            continue
        print(f"[fold {fold}] train {len(tr)}  val {len(va)}  test {len(te)}")
        results.append(train_one_fold(cfg, df, tr, va, te, fold, device))
        all_preds.append(pd.read_csv(out / f"fold{fold}" / "test_predictions.csv"))

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_csv(out / "oof_predictions.csv", index=False)
    pat = patient_level(preds)
    per_fold = [r["patient"]["auroc"] for r in results]
    summary = {
        "pooled_patient": summarize(pat.label, pat.prob),
        "fold_patient_auroc_mean": float(np.nanmean(per_fold)),
        "fold_patient_auroc_std": float(np.nanstd(per_fold)),
        "folds": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _plot_roc(pat, out / "roc_patient.png")
    print(f"[done] patient AUROC {summary['fold_patient_auroc_mean']:.3f} "
          f"± {summary['fold_patient_auroc_std']:.3f} across folds; results in {out}")
    return summary


def _plot_roc(pat: pd.DataFrame, path: Path):
    if pat.label.nunique() < 2:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(pat.label, pat.prob)
    auc = safe_auc(pat.label, pat.prob)
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
    ax.plot(fpr, tpr, lw=2, label=f"ABMIL (AUROC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="MSI-H vs MSS, patient level (out-of-fold)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
