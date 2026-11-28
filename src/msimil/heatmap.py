"""Attention heatmaps: paint each patch's attention score onto the slide thumbnail."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .slide import Slide


@torch.no_grad()
def attention_scores(model, feats: np.ndarray, device) -> tuple[float, np.ndarray]:
    model.eval()
    x = torch.from_numpy(feats.astype(np.float32)).to(device)
    logits, a = model(x, return_attention=True)
    prob = torch.softmax(logits, -1)[0, 1].item()
    return prob, a.cpu().numpy()


def _colormap(v: np.ndarray) -> np.ndarray:
    """v in [0,1] -> RGB uint8 using matplotlib's 'inferno' if available."""
    try:
        import matplotlib

        return (matplotlib.colormaps["inferno"](v)[..., :3] * 255).astype(np.uint8)
    except Exception:  # simple fallback: blue -> red
        return np.stack([v * 255, np.zeros_like(v), (1 - v) * 255], -1).astype(np.uint8)


def render_heatmap(
    thumb: Image.Image,
    coords: np.ndarray,
    scores: np.ndarray,
    src_size: int,
    slide_dims: tuple[int, int],
    alpha: float = 0.5,
) -> Image.Image:
    """Overlay per-patch scores on a thumbnail. Scores are rank-normalised so
    the map shows *relative* importance (raw softmax weights are tiny)."""
    W, H = slide_dims
    tw, th = thumb.size
    sx, sy = tw / W, th / H
    if len(scores) == 0:
        return thumb
    ranks = scores.argsort().argsort() / max(1, len(scores) - 1)
    heat = np.zeros((th, tw), np.float32)
    seen = np.zeros((th, tw), bool)
    for (x, y), r in zip(coords, ranks):
        x0, y0 = int(x * sx), int(y * sy)
        x1, y1 = max(x0 + 1, int((x + src_size) * sx)), max(y0 + 1, int((y + src_size) * sy))
        heat[y0:y1, x0:x1] = r
        seen[y0:y1, x0:x1] = True
    base = np.asarray(thumb.convert("RGB")).astype(np.float32)
    color = _colormap(heat).astype(np.float32)
    out = base.copy()
    out[seen] = (1 - alpha) * base[seen] + alpha * color[seen]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def top_patches(slide_path, coords, scores, src_size, patch_size=224, k=8) -> list[Image.Image]:
    """The k most-attended patches at full resolution, for a 'what did it look at' panel."""
    order = np.argsort(scores)[::-1][:k]
    with Slide(slide_path) as s:
        return [s.read_patch(int(coords[i][0]), int(coords[i][1]), src_size, patch_size) for i in order]


def save_panel(heat: Image.Image, patches: list[Image.Image], prob: float, path: str | Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(patches)
    fig = plt.figure(figsize=(12, 6), dpi=130)
    ax = fig.add_axes([0.0, 0.0, 0.6, 0.92])
    ax.imshow(heat)
    ax.axis("off")
    ax.set_title(f"P(MSI-H) = {prob:.2f}   (bright = high attention)")
    cols = 2
    rows = max(1, int(np.ceil(k / cols)))
    for i, p in enumerate(patches):
        a = fig.add_axes([0.62 + (i % cols) * 0.19, 0.92 - (i // cols + 1) * (0.9 / rows), 0.18, 0.9 / rows - 0.01])
        a.imshow(p)
        a.axis("off")
    fig.text(0.62, 0.95, "Top-attended patches", fontsize=11)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
