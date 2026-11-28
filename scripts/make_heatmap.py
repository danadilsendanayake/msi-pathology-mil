"""Render an attention heatmap + top-attended patches for one slide.

    # whole 5-fold ensemble (recommended)
    python scripts/make_heatmap.py --model runs/abmil_uni2 \
        --slide data/slides/TCGA-XX.svs --features data/features/uni2/TCGA-XX.h5
    # or a single fold
    python scripts/make_heatmap.py --model runs/abmil_uni2/fold0/best.pt ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.features import load_bag, pick_device  # noqa: E402
from msimil.heatmap import render_heatmap, save_panel, top_patches  # noqa: E402
from msimil.inference import ensemble_predict, load_ensemble  # noqa: E402
from msimil.slide import Slide  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", "--ckpt", dest="model", required=True,
                    help="run directory (uses all folds) or a single best.pt")
    ap.add_argument("--slide", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    device = pick_device()
    members = load_ensemble(args.model, device)
    feats, coords, attrs = load_bag(args.features)
    res = ensemble_predict(members, feats, device)
    with Slide(args.slide) as s:
        thumb = s.thumbnail(2048)
    src = int(attrs["src_size"])
    heat = render_heatmap(thumb, coords, res["attention"], src, (int(attrs["width"]), int(attrs["height"])))
    patches = top_patches(args.slide, coords, res["attention"], src, int(attrs["patch_size"]), args.top_k)
    out = Path(args.out or f"heatmaps/{Path(args.features).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_panel(heat, patches, res["prob"], out)
    call = "MSI-H" if res["prob"] >= res["threshold"] else "MSS"
    print(f"P(MSI-H) = {res['prob']:.3f}  -> {call}  ({len(members)} models)  ->  {out}")


if __name__ == "__main__":
    main()
