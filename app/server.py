"""Local web demo: upload a slide -> MSI-H probability + attention heatmap.

    # PowerShell
    $env:MSIMIL_CKPT="runs/abmil_resnet50/fold0/best.pt"; $env:MSIMIL_ENCODER="resnet50_trunc"
    uvicorn app.server:app --port 8000
    # then open http://localhost:8000

The encoder must be the same one the checkpoint was trained on.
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
sys.path.insert(0, str(ROOT / "scripts"))

from make_heatmap import load_model  # noqa: E402
from msimil.features import build_encoder, extract_slide, load_bag, pick_device  # noqa: E402
from msimil.heatmap import attention_scores, render_heatmap, top_patches  # noqa: E402
from msimil.slide import Slide  # noqa: E402
from msimil.tiling import TileConfig  # noqa: E402

CKPT = os.environ.get("MSIMIL_CKPT", "runs/abmil_resnet50/fold0/best.pt")
ENCODER = os.environ.get("MSIMIL_ENCODER", "resnet50_trunc")
MAX_PATCHES = int(os.environ.get("MSIMIL_MAX_PATCHES", "4000"))

app = FastAPI(title="MSI-from-H&E demo")
_state: dict = {}


def _load():
    if not _state:
        device = pick_device()
        if not Path(CKPT).exists():
            raise HTTPException(500, f"Checkpoint not found: {CKPT}. Train a model or set MSIMIL_CKPT.")
        enc, _, mean, std = build_encoder(ENCODER)
        _state.update(device=device, model=load_model(CKPT, device),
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
    return {"ckpt": CKPT, "ckpt_exists": Path(CKPT).exists(), "encoder": ENCODER}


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
                          TileConfig(max_patches=MAX_PATCHES), s["device"], progress=False)
        if n == 0:
            raise HTTPException(422, "No tissue found in this image.")
        feats, coords, attrs = load_bag(h5)
        prob, scores = attention_scores(s["model"], feats, s["device"])
        with Slide(slide_path) as sl:
            thumb = sl.thumbnail(1600)
        heat = render_heatmap(thumb, coords, scores, int(attrs["src_size"]),
                              (int(attrs["width"]), int(attrs["height"])))
        tops = top_patches(slide_path, coords, scores, int(attrs["src_size"]), int(attrs["patch_size"]), 6)
    return {
        "prob_msi_h": prob,
        "n_patches": n,
        "heatmap_png": _b64(heat),
        "thumbnail_png": _b64(thumb),
        "top_patches_png": [_b64(p) for p in tops],
        "disclaimer": "Research demo only. Not a medical device; not for diagnosis.",
    }
