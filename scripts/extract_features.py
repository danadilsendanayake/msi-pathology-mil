"""Tile every slide and save patch embeddings to <out>/<encoder>/<slide_id>.h5.

    python scripts/extract_features.py --slides data/slides --encoder resnet50_trunc
    python scripts/extract_features.py --slides data/slides --encoder uni2 --stain-norm   # after HF login

Already-extracted slides are skipped, so you can stop and resume any time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.features import ENCODERS, build_encoder, extract_slide, pick_device  # noqa: E402
from msimil.tiling import TileConfig  # noqa: E402

EXTS = {".svs", ".tif", ".tiff", ".ndpi", ".png", ".jpg", ".jpeg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", default="data/slides")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--encoder", default="resnet50_trunc", choices=ENCODERS)
    ap.add_argument("--mpp", type=float, default=0.5, help="target microns/pixel (0.5 ~ 20x)")
    ap.add_argument("--patch-size", type=int, default=224)
    ap.add_argument("--min-tissue", type=float, default=0.5)
    ap.add_argument("--max-patches", type=int, default=None, help="random cap per slide")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stain-norm", action="store_true", help="Macenko stain normalisation")
    ap.add_argument("--no-quality-filter", action="store_true", help="keep blurry/pen/glass patches")
    args = ap.parse_args()

    slides = sorted(p for p in Path(args.slides).iterdir() if p.suffix.lower() in EXTS)
    if not slides:
        sys.exit(f"No slides found in {args.slides}")
    out_dir = Path(args.out) / (args.encoder + ("_macenko" if args.stain_norm else ""))
    device = pick_device(args.device)
    model, dim, mean, std = build_encoder(args.encoder)
    model = model.to(device).eval()
    cfg = TileConfig(target_mpp=args.mpp, patch_size=args.patch_size,
                     min_tissue=args.min_tissue, max_patches=args.max_patches)
    print(f"[extract] {len(slides)} slides -> {out_dir}  encoder={args.encoder} ({dim}-d) device={device}")

    for i, p in enumerate(slides, 1):
        slide_id = p.name.rsplit(".", 1)[0]
        dest = out_dir / f"{slide_id}.h5"
        if dest.exists():
            print(f"  [{i}/{len(slides)}] skip {slide_id} (done)")
            continue
        t0 = time.time()
        try:
            n = extract_slide(p, dest, model, args.encoder, mean, std, cfg, device, args.batch_size,
                              stain_norm=args.stain_norm, quality_filter=not args.no_quality_filter)
            print(f"  [{i}/{len(slides)}] {slide_id}: {n} patches in {time.time()-t0:.0f}s")
        except Exception as e:
            print(f"  [{i}/{len(slides)}] FAILED {slide_id}: {e}")


if __name__ == "__main__":
    main()
