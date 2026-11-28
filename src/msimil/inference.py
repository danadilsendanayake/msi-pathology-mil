"""Inference with a fold ensemble.

Cross-validation leaves you with 5 models, each trained on a different 80% of
patients. Averaging their (calibrated) predictions on a new slide is free
accuracy: errors of individual models partly cancel out, and the result is
more stable than any single fold.

`load_ensemble` accepts either a single checkpoint (fold0/best.pt) or a run
directory (runs/abmil_uni2), in which case every fold*/best.pt is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import build_model


class Member:
    def __init__(self, model, temperature: float, threshold: float, config: dict):
        self.model, self.temperature, self.threshold, self.config = model, temperature, threshold, config


def load_member(ckpt_path, device) -> Member:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ck["config"]
    m = build_model(c["model"], in_dim=c["in_dim"], embed_dim=c["embed_dim"],
                    attn_dim=c["attn_dim"], dropout=c["dropout"])
    m.load_state_dict(ck["model"])
    return Member(m.to(device).eval(), float(ck.get("temperature", 1.0)),
                  float(ck.get("threshold", 0.5)), c)


def load_ensemble(path, device) -> list[Member]:
    path = Path(path)
    if path.is_dir():
        ckpts = sorted(path.glob("fold*/best.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No fold*/best.pt under {path}")
    else:
        ckpts = [path]
    return [load_member(c, device) for c in ckpts]


def _rank01(a: np.ndarray) -> np.ndarray:
    return a.argsort().argsort() / max(1, len(a) - 1)


@torch.no_grad()
def ensemble_predict(members: list[Member], feats: np.ndarray, device) -> dict:
    """Returns mean calibrated probability, per-member probs, a consensus
    attention map (mean of per-model rank-normalised attention), and the mean
    decision threshold."""
    x = torch.from_numpy(feats.astype(np.float32)).to(device)
    probs, attns = [], []
    for mb in members:
        logits, a = mb.model(x, return_attention=True)
        z = (logits[0, 1] - logits[0, 0]).item()
        probs.append(1 / (1 + np.exp(-z / mb.temperature)))
        attns.append(_rank01(a.cpu().numpy()))
    return {
        "prob": float(np.mean(probs)),
        "member_probs": [float(p) for p in probs],
        "attention": np.mean(attns, axis=0),
        "threshold": float(np.mean([m.threshold for m in members])),
    }
