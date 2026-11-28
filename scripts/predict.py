"""Predict MSI status for new slides with the trained fold ensemble.

    python scripts/predict.py --model runs/abmil_uni2 --encoder uni2 --stain-norm \
        --slides path/to/new_slides --out predictions.csv

Use the same encoder and --stain-norm setting the model was trained with.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.features import ENCODERS, build_encoder, extract_slide, load_bag, pick_device  # noqa: E402
from msimil.inference import ensemble_predict, load_ensemble  # noqa: E402
from msimil.tiling import TileConfig  # noqa: E402

EXTS = {".svs", ".tif", ".tiff", ".ndpi", ".png", ".jpg", ".jpeg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="run directory or single best.pt")
    ap.add_argument("--encoder", required=True, choices=ENCODERS)
    ap.add_argument("--slides", required=True, help="a slide file or a folder of slides")
    ap.add_argument("--stain-norm", action="store_true")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    members = load_ensemble(args.model, device)
    enc, _, mean, std = build_encoder(args.encoder)
    enc = enc.to(device).eval()
    src = Path(args.slides)
    slides = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for p in slides:
            h5 = Path(td) / f"{p.stem}.h5"
            n = extract_slide(p, h5, enc, args.encoder, mean, std, TileConfig(), device, stain_norm=args.stain_norm)
            if n == 0:
                rows.append({"slide": p.name, "n_patches": 0, "prob_msi_h": None, "call": "no tissue"})
                continue
            res = ensemble_predict(members, load_bag(h5)[0], device)
            call = "MSI-H" if res["prob"] >= res["threshold"] else "MSS"
            rows.append({"slide": p.name, "n_patches": n, "prob_msi_h": round(res["prob"], 4), "call": call})
            print(f"{p.name}: P(MSI-H)={res['prob']:.3f} -> {call}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
