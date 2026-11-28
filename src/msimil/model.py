"""Gated attention-based MIL (Ilse et al., 2018, "Attention-based Deep
Multiple Instance Learning").

A slide is a bag of N patch embeddings h_i. The model learns a weight a_i per
patch, pools z = sum_i a_i * h_i, and classifies z. The weights a_i double as
an interpretability map: which tissue regions drove the prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # h: [N, dim] -> [N]
        return self.w(self.v(h) * self.u(h)).squeeze(-1)


class ABMIL(nn.Module):
    def __init__(
        self,
        in_dim: int = 1024,
        embed_dim: int = 512,
        attn_dim: int = 256,
        n_classes: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attn = GatedAttention(embed_dim, attn_dim, dropout)
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """x: [N, in_dim] (one bag) or [1, N, in_dim]."""
        if x.dim() == 3:
            assert x.shape[0] == 1, "ABMIL processes one bag at a time"
            x = x[0]
        h = self.embed(x)  # [N, E]
        a_logits = self.attn(h)  # [N]
        a = F.softmax(a_logits, dim=0)
        z = torch.sum(a.unsqueeze(-1) * h, dim=0)  # [E]
        logits = self.head(z).unsqueeze(0)  # [1, C]
        if return_attention:
            return logits, a_logits
        return logits


class MeanPoolMIL(nn.Module):
    """Baseline: average all patches. If ABMIL can't beat this, something's off."""

    def __init__(self, in_dim: int = 1024, embed_dim: int = 512, n_classes: int = 2, dropout: float = 0.25, **_):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, x, return_attention: bool = False):
        if x.dim() == 3:
            x = x[0]
        h = self.embed(x)
        logits = self.head(h.mean(0)).unsqueeze(0)
        if return_attention:
            return logits, torch.zeros(x.shape[0], device=x.device)
        return logits


MODELS = {"abmil": ABMIL, "meanpool": MeanPoolMIL}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Options: {list(MODELS)}")
    return MODELS[name](**kwargs)
