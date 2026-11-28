"""Local web demo: upload a slide -> MSI-H probability + attention heatmap.

    # PowerShell
    # MSIMIL_MODEL = a run directory (5-fold ensemble) or a single best.pt
    $env:MSIMIL_MODEL="runs/abmil_resnet50"; $env:MSIMIL_ENCODER="resnet50_trunc"
    # add  $env:MSIMIL_STAIN_NORM="1"  if the model was trained on --stain-norm features
    uvicorn app.server:app --port 8000
    # then open http://localhost:8000

The encoder and stain setting must match what the model was trained on.
"""
from __future__ import annotations

import base64
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msimil.features import build_encoder, extract_slide, load_bag, pick_device  # noqa: E402
from msimil.heatmap import render_heatmap, top_patches  # noqa: E402
from msimil.inference import ensemble_predict, load_ensemble  # noqa: E402
from msimil.slide import Slide  # noqa: E402
from msimil.tiling import TileConfig  # noqa: E402

CKPT = os.environ.get("MSIMIL_MODEL", os.environ.get("MSIMIL_CKPT", "runs/abmil_resnet50"))
STAIN_NORM = os.environ.get("MSIMIL_STAIN_NORM", "0") == "1"
ENCODER = os.environ.get("MSIMIL_ENCODER", "resnet50_trunc")
MAX_PATCHES = int(os.environ.get("MSIMIL_MAX_PATCHES", "4000"))

app = FastAPI(title="MSI-from-H&E demo")
_state: dict = {}


def _load():
    if not _state:
        device = pick_device()
        if not Path(CKPT).exists():
            raise HTTPException(500, f"Model not found: {CKPT}. Train a model or set MSIMIL_MODEL.")
        enc, _, mean, std = build_encoder(ENCODER)
        _state.update(device=device, members=load_ensemble(CKPT, device),
                      enc=enc.to(device).eval(), mean=mean, std=std)
    return _state


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"model": CKPT, "model_exists": Path(CKPT).exists(), "encoder": ENCODER, "stain_norm": STAIN_NORM}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    s = _load()
    suffix = Path(file.filename or "slide.png").suffix.lower()
    if suffix not in {".svs", ".tif", ".tiff", ".ndpi", ".png", ".jpg", ".jpeg"}:
        raise HTTPException(400, f"Unsupported file type {suffix}")
    with tempfile.TemporaryDirectory() as td:
        slide_path = Path(td) / f"upload{suffix}"
        with open(slide_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        h5 = Path(td) / "feats.h5"
        n = extract_slide(slide_path, h5, s["enc"], ENCODER, s["mean"], s["std"],
                          TileConfig(max_patches=MAX_PATCHES), s["device"], progress=False,
                          stain_norm=STAIN_NORM)
        if n == 0:
            raise HTTPException(422, "No tissue found in this image.")
        feats, coords, attrs = load_bag(h5)
        res = ensemble_predict(s["members"], feats, s["device"])
        prob, scores = res["prob"], res["attention"]
        with Slide(slide_path) as sl:
            thumb = sl.thumbnail(1600)
        heat = render_heatmap(thumb, coords, scores, int(attrs["src_size"]),
                              (int(attrs["width"]), int(attrs["height"])))
        tops = top_patches(slide_path, coords, scores, int(attrs["src_size"]), int(attrs["patch_size"]), 6)
    return {
        "prob_msi_h": prob,
        "call": "MSI-H" if prob >= res["threshold"] else "MSS",
        "n_models": len(s["members"]),
        "n_patches": n,
        "heatmap_png": _b64(heat),
        "thumbnail_png": _b64(thumb),
        "top_patches_png": [_b64(p) for p in tops],
        "disclaimer": "Research demo only. Not a medical device; not for diagnosis.",
    }
