"""Render an attention heatmap + top-attended patches for one slide.

    python scripts/make_heatmap.py --ckpt runs/abmil/fold0/best.pt \
        --slide data/slides/TCGA-XX.svs --features data/features/resnet50_trunc/TCGA-XX.h5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.features import load_bag, pick_device  # noqa: E402
from msimil.heatmap import attention_scores, render_heatmap, save_panel, top_patches  # noqa: E402
from msimil.model import build_model  # noqa: E402
from msimil.slide import Slide  # noqa: E402


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ck["config"]
    m = build_model(c["model"], in_dim=c["in_dim"], embed_dim=c["embed_dim"],
                    attn_dim=c["attn_dim"], dropout=c["dropout"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--slide", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    device = pick_device()
    model = load_model(args.ckpt, device)
    feats, coords, attrs = load_bag(args.features)
    prob, scores = attention_scores(model, feats, device)
    with Slide(args.slide) as s:
        thumb = s.thumbnail(2048)
    heat = render_heatmap(thumb, coords, scores, int(attrs["src_size"]), (int(attrs["width"]), int(attrs["height"])))
    patches = top_patches(args.slide, coords, scores, int(attrs["src_size"]), int(attrs["patch_size"]), args.top_k)
    out = Path(args.out or f"heatmaps/{Path(args.features).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_panel(heat, patches, prob, out)
    print(f"P(MSI-H) = {prob:.3f}  ->  {out}")


if __name__ == "__main__":
    main()
