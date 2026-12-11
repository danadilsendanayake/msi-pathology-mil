"""Check that attention finds the hidden signal on the synthetic benchmark.

On synthetic data we know which patches carry the MSI-H signal, so we can test
the interpretability claim directly: do the patches the model attends to most
match the true signal patches? Every slide is scored by the fold model that
never saw it in training (its out-of-fold model).

    python scripts/make_synthetic.py
    python scripts/train.py --config configs/synthetic.yaml
    python scripts/make_attention_figure.py --run runs/synthetic_abmil

The ground truth is recovered from the features: make_synthetic.py adds
5 x `direction` to signal patches, and `direction` is the first draw of
default_rng(seed), so it can be regenerated exactly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.features import load_bag  # noqa: E402
from msimil.inference import ensemble_predict, load_member  # noqa: E402


def signal_mask(feats: np.ndarray, seed: int, signal_frac: float) -> np.ndarray:
    """make_synthetic.py plants exactly max(1, int(n * signal_frac)) signal patches,
    each shifted by +5 along `direction`: they are the top projections."""
    direction = np.random.default_rng(seed).normal(size=feats.shape[1])
    direction /= np.linalg.norm(direction)
    proj = feats.astype(np.float32) @ direction
    k = max(1, int(len(feats) * signal_frac))
    mask = np.zeros(len(feats), bool)
    mask[np.argsort(-proj)[:k]] = True
    return mask


def to_grid(coords: np.ndarray, values: np.ndarray, patch: int) -> np.ndarray:
    xy = coords // patch
    grid = np.full((xy[:, 1].max() + 1, xy[:, 0].max() + 1), np.nan)
    grid[xy[:, 1], xy[:, 0]] = values
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/synthetic_abmil")
    ap.add_argument("--features_dir", default="data/synthetic/features")
    ap.add_argument("--seed", type=int, default=0, help="seed passed to make_synthetic.py")
    ap.add_argument("--signal_frac", type=float, default=0.03, help="as passed to make_synthetic.py")
    ap.add_argument("--out", default="docs/attention_synthetic.png")
    args = ap.parse_args()

    run = Path(args.run)
    oof = pd.read_csv(run / "oof_predictions.csv")
    pos = oof[oof.label == 1]
    members = {f: load_member(run / f"fold{f}" / "best.pt", "cpu") for f in sorted(oof.fold.unique())}

    # Score every held-out MSI-H slide: of the top-k attended patches
    # (k = number of true signal patches), how many are true signal?
    rows = []
    for r in pos.itertuples():
        feats, coords, attrs = load_bag(Path(args.features_dir) / f"{r.slide_id}.h5")
        truth = signal_mask(feats, args.seed, args.signal_frac)
        res = ensemble_predict([members[r.fold]], feats, "cpu")
        k = int(truth.sum())
        top = np.argsort(-res["attention"])[:k]
        rows.append(dict(slide_id=r.slide_id, fold=r.fold, k=k, prob=res["prob"],
                         precision_at_k=truth[top].mean(), n=len(feats)))
    df = pd.DataFrame(rows)
    chance = (df.k / df.n).mean()
    print(f"{len(df)} held-out MSI-H slides: precision@k mean {df.precision_at_k.mean():.3f}, "
          f"median {df.precision_at_k.median():.3f} (chance {chance:.3f})")

    # Figure: the median slide, so it is typical rather than cherry-picked.
    ex = df.iloc[(df.precision_at_k - df.precision_at_k.median()).abs().argsort().iloc[0]]
    feats, coords, attrs = load_bag(Path(args.features_dir) / f"{ex.slide_id}.h5")
    truth = signal_mask(feats, args.seed, args.signal_frac)
    # Raw softmax attention (not rank-normalised) so the peaks stand out.
    with torch.no_grad():
        _, att = members[ex.fold].model(torch.from_numpy(feats.astype(np.float32)), return_attention=True)
    att = att.numpy().ravel()
    att = att / att.max()
    patch = int(attrs["patch_size"])
    sig_xy = coords[truth] // patch

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    axes[0].imshow(to_grid(coords, truth.astype(float), patch), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title(f"Ground truth: {int(truth.sum())} signal patches of {len(feats)}")
    axes[1].imshow(to_grid(coords, att, patch), cmap="inferno", vmin=0, vmax=1)
    axes[1].scatter(sig_xy[:, 0], sig_xy[:, 1], s=70, facecolors="none", edgecolors="cyan", linewidths=1)
    axes[1].set_title(f"Model attention, true signal circled (precision@k = {ex.precision_at_k:.2f})",
                      fontsize=10)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"Synthetic MSI-H slide {ex.slide_id}, held-out fold {ex.fold}, "
                 f"P(MSI-H) = {ex.prob:.2f}\n"
                 f"Across {len(df)} held-out MSI-H slides: mean precision@k = "
                 f"{df.precision_at_k.mean():.2f} (chance {chance:.2f})", fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
