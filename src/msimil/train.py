"""Training loop with grouped cross-validation, early stopping, EMA weights and
temperature calibration."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .data import BagDataset, load_labels, patient_folds
from .features import pick_device
from .metrics import fit_temperature, patient_level, safe_auc, summarize, youden_threshold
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
    warmup_epochs: int = 0
    patience: int = 10
    n_restarts: int = 1  # train several inits per fold, keep best on validation
    select: str = "best"  # best = early-stop on val AUROC | last = keep final (EMA) weights
    max_patches: int | None = 8000
    # --- regularisation / augmentation (all off = original behaviour)
    instance_drop: float = 0.0  # drop this fraction of patches per step
    feat_noise: float = 0.0  # Gaussian feature noise, relative to per-dim std
    bag_shift: float = 0.0  # random per-bag offset (feature-space stain augmentation)
    label_smoothing: float = 0.0
    ema_decay: float = 0.0  # e.g. 0.99; 0 disables weight averaging
    # --- evaluation
    group_by: str = "patient"  # patient | site
    calibrate: bool = True  # temperature-scale probabilities on the val set
    n_folds: int = 5
    folds_to_run: list[int] | None = None  # e.g. [0] for a quick run
    seed: int = 0
    device: str = "auto"
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        # PyYAML (YAML 1.1) reads "1e-4" as a *string*; coerce numeric fields so
        # `--lr 1e-4` or `lr: 1e-4` in a config works instead of crashing AdamW.
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, str) and f.type in ("float", "int", "int | None"):
                setattr(self, f.name, int(v) if f.type.startswith("int") else float(v))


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
def predict(model: nn.Module, loader: DataLoader, device, temperature: float = 1.0) -> pd.DataFrame:
    """Per-slide logit (log-odds of MSI-H) and calibrated probability."""
    model.eval()
    rows = []
    for x, y, sid in loader:
        logits = model(x.to(device))[0]
        z = (logits[1] - logits[0]).item()
        rows.append({"slide_id": sid[0], "label": int(y.item()), "logit": z,
                     "prob": 1 / (1 + math.exp(-z / temperature))})
    return pd.DataFrame(rows)


def _lr_lambda(cfg: TrainConfig):
    def f(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        t = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))
    return f


def _fit(cfg: TrainConfig, ltr, lva, n_pos: int, n_neg: int, device, seed: int, ckpt: Path, tag: str):
    """One training run. Saves the selected weights to `ckpt`.
    Returns (val score of the saved weights, selected epoch, history)."""
    set_seed(seed)
    model = build_model(
        cfg.model, in_dim=cfg.in_dim, embed_dim=cfg.embed_dim, attn_dim=cfg.attn_dim, dropout=cfg.dropout
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    # EMA keeps a running average of the weights: smoother, usually better
    # generalising than the raw weights on small, noisy datasets.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay)) if cfg.ema_decay > 0 else None
    eval_model = lambda: ema.module if ema is not None else model  # noqa: E731

    # MSI-H is ~15% of colorectal cancers: weight the loss so the model
    # doesn't just predict "MSS" for everything.
    weight = torch.tensor([1.0, n_neg / n_pos], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)

    best, best_epoch, bad, history = -float("inf"), -1, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _ in ltr:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update_parameters(model)
            total += loss.item()
        sched.step()
        val = predict(eval_model(), lva, device)
        val_auc = safe_auc(val.label, val.logit)
        score = val_auc if not np.isnan(val_auc) else -total
        history.append({"epoch": epoch, "train_loss": total / len(ltr), "val_auroc": val_auc,
                        "lr": opt.param_groups[0]["lr"], "run": tag})
        print(f"  {tag} epoch {epoch:02d}  loss {total/len(ltr):.4f}  val AUROC {val_auc:.3f}  ({time.time()-t0:.1f}s)")
        if cfg.select == "last":
            best, best_epoch = score, epoch
            torch.save({"model": eval_model().state_dict(), "config": asdict(cfg)}, ckpt)
            continue
        # Never select a checkpoint during warmup: an untrained model can get a
        # lucky AUROC on a small validation set and never be beaten.
        if epoch < cfg.warmup_epochs and epoch < cfg.epochs - 1:
            continue
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            torch.save({"model": eval_model().state_dict(), "config": asdict(cfg)}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  early stop at epoch {epoch} (best {best_epoch})")
                break
    return best, best_epoch, history


def train_one_fold(cfg: TrainConfig, df: pd.DataFrame, tr, va, te, fold: int, device) -> dict:
    fold_dir = Path(cfg.out_dir) / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    dtr, dva, dte = df.iloc[tr], df.iloc[va], df.iloc[te]
    # Leakage check: no patient (and, in site mode, no site) in two splits.
    cols = ["patient_id"] + (["site_id"] if cfg.group_by == "site" else [])
    for c in cols:
        s = [set(d[c]) for d in (dtr, dva, dte)]
        assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]), f"{c} leakage!"

    def mk(d, train):
        ds = BagDataset(d, cfg.features_dir, cfg.max_patches, train=train,
                        instance_drop=cfg.instance_drop if train else 0.0,
                        feat_noise=cfg.feat_noise if train else 0.0,
                        bag_shift=cfg.bag_shift if train else 0.0)
        return DataLoader(ds, batch_size=1, shuffle=train, num_workers=0)

    ltr, lva, lte = mk(dtr, True), mk(dva, False), mk(dte, False)
    n_pos = max(1, int(dtr.label.sum()))
    n_neg = max(1, len(dtr) - n_pos)

    # Restarts: MIL on small cohorts sometimes falls into memorising slides
    # instead of learning the signal, depending on the random init. The
    # validation set reliably spots this (val AUROC stays ~0.5), so train a few
    # inits on the SAME split and keep the best on validation. Test is untouched.
    ckpt = fold_dir / "best.pt"
    best_score, best_epoch, history, chosen = -float("inf"), -1, [], 0
    for r in range(cfg.n_restarts):
        tmp = fold_dir / f"restart{r}.pt"
        tag = f"fold {fold}" + (f" run {r}" if cfg.n_restarts > 1 else "")
        score, ep, hist = _fit(cfg, ltr, lva, n_pos, n_neg, device, cfg.seed + 1000 * r + fold, tmp, tag)
        history += hist
        if score > best_score:
            best_score, best_epoch, chosen = score, ep, r
            tmp.replace(ckpt)
        else:
            tmp.unlink()
    if cfg.n_restarts > 1:
        print(f"  fold {fold}: kept run {chosen} (val AUROC {best_score:.3f})")

    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(
        cfg.model, in_dim=cfg.in_dim, embed_dim=cfg.embed_dim, attn_dim=cfg.attn_dim, dropout=cfg.dropout
    ).to(device)
    model.load_state_dict(state["model"])
    val = predict(model, lva, device)
    T = fit_temperature(val.logit.values, val.label.values) if cfg.calibrate else 1.0
    val["prob"] = 1 / (1 + np.exp(-val.logit / T))
    thr = youden_threshold(val.label, val.prob) if val.label.nunique() == 2 else 0.5
    state.update(temperature=T, threshold=thr)
    torch.save(state, ckpt)

    test = predict(model, lte, device, T).merge(df[["slide_id", "patient_id", "site_id"]], on="slide_id")
    test["fold"] = fold
    test["threshold"] = thr
    test.to_csv(fold_dir / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)

    pat = patient_level(test)
    res = {
        "fold": fold, "best_epoch": best_epoch, "restart": chosen, "val_auroc": best_score,
        "temperature": T, "threshold": thr,
        "slide": summarize(test.label, test.prob, thr),
        "patient": summarize(pat.label, pat.prob, thr),
    }
    (fold_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"  fold {fold} TEST patient AUROC {res['patient']['auroc']:.3f}  (T={T:.2f})")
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
    print(f"[train] {len(df)} slides, {df.patient_id.nunique()} patients, {df.site_id.nunique()} sites, "
          f"{int(df.label.sum())} MSI-H slides, device={device}, in_dim={cfg.in_dim}, split by {cfg.group_by}")

    results, all_preds = [], []
    for fold, (tr, va, te) in enumerate(patient_folds(df, cfg.n_folds, seed=cfg.seed, group_by=cfg.group_by)):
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
        # each patient is judged by the threshold of the fold that tested it
        "pooled_patient": summarize(pat.label, pat.prob, pat.threshold.values),
        "fold_patient_auroc_mean": float(np.nanmean(per_fold)),
        "fold_patient_auroc_std": float(np.nanstd(per_fold)),
        "folds": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _plot_roc(pat, out / "roc_patient.png", cfg.model)
    print(f"[done] patient AUROC {summary['fold_patient_auroc_mean']:.3f} "
          f"± {summary['fold_patient_auroc_std']:.3f} across folds; results in {out}")
    return summary


def _plot_roc(pat: pd.DataFrame, path: Path, name: str):
    if pat.label.nunique() < 2:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(pat.label, pat.prob)
    auc = safe_auc(pat.label, pat.prob)
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUROC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="MSI-H vs MSS, patient level (out-of-fold)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
