"""Fast tests: model shapes, leakage-free splits, tiling, and that ABMIL learns.

    pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msimil.data import patient_folds  # noqa: E402
from msimil.model import ABMIL, MeanPoolMIL  # noqa: E402
from msimil.slide import Slide  # noqa: E402
from msimil.tiling import TileConfig, otsu_threshold, patch_coords  # noqa: E402


def test_abmil_shapes_and_attention_sum():
    m = ABMIL(in_dim=32, embed_dim=16, attn_dim=8)
    x = torch.randn(50, 32)
    logits, a = m(x, return_attention=True)
    assert logits.shape == (1, 2)
    assert a.shape == (50,)
    assert torch.allclose(torch.softmax(a, 0).sum(), torch.tensor(1.0))
    assert m(x.unsqueeze(0)).shape == (1, 2)


def test_meanpool_shapes():
    assert MeanPoolMIL(in_dim=32, embed_dim=16)(torch.randn(10, 32)).shape == (1, 2)


def test_patient_folds_no_leakage():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(60):
        lab = int(rng.random() < 0.3)
        for s in range(rng.integers(1, 4)):
            rows.append({"slide_id": f"p{p}s{s}", "patient_id": f"p{p}", "label": lab})
    df = pd.DataFrame(rows)
    seen_test = set()
    for tr, va, te in patient_folds(df, n_folds=5):
        P = [set(df.iloc[i].patient_id) for i in (tr, va, te)]
        assert not (P[0] & P[1]) and not (P[0] & P[2]) and not (P[1] & P[2])
        assert df.iloc[te].label.nunique() == 2  # stratified
        seen_test |= P[2]
    assert seen_test == set(df.patient_id)  # every patient tested exactly once


def test_otsu_bimodal():
    v = np.concatenate([np.full(500, 20), np.full(500, 200)]).astype(np.uint8)
    assert 20 <= otsu_threshold(v) < 200


def test_tiling_finds_tissue_only(tmp_path):
    img = Image.new("RGB", (2000, 2000), (245, 245, 245))
    ImageDraw.Draw(img).rectangle([0, 0, 999, 999], fill=(200, 110, 170))  # tissue top-left
    p = tmp_path / "s.png"
    img.save(p)
    with Slide(p) as s:
        coords, src = patch_coords(s, TileConfig(patch_size=100, target_mpp=0.5))
    assert src == 100 and len(coords) > 0
    assert (coords < 1000).all(), "patches found in background"
    assert len(coords) >= 0.8 * 100  # ~10x10 tissue patches


def test_abmil_learns_needle_in_haystack():
    """Positive bags contain 3% signal patches. ABMIL must separate them."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = 32
    direc = torch.tensor(rng.normal(size=d), dtype=torch.float32)
    direc /= direc.norm()

    def bag(pos):
        x = torch.randn(400, d)
        if pos:
            x[:12] += 4 * direc
        return x

    data = [(bag(i % 2 == 1), i % 2) for i in range(80)]
    m = ABMIL(in_dim=d, embed_dim=32, attn_dim=16, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(15):
        for x, y in data:
            loss = torch.nn.functional.cross_entropy(m(x), torch.tensor([y]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    from sklearn.metrics import roc_auc_score

    test = [(bag(i % 2 == 1), i % 2) for i in range(40)]
    with torch.no_grad():
        probs = [torch.softmax(m(x), -1)[0, 1].item() for x, _ in test]
    assert roc_auc_score([y for _, y in test], probs) > 0.9


@pytest.mark.parametrize("enc", ["random"])
def test_feature_extraction_roundtrip(tmp_path, enc):
    from msimil.features import build_encoder, extract_slide, load_bag

    img = Image.new("RGB", (1200, 1200), (245, 245, 245))
    ImageDraw.Draw(img).ellipse([200, 200, 1000, 1000], fill=(200, 110, 170))
    p = tmp_path / "s.png"
    img.save(p)
    model, dim, mean, std = build_encoder(enc)
    n = extract_slide(p, tmp_path / "s.h5", model.eval(), enc, mean, std,
                      TileConfig(patch_size=112), torch.device("cpu"), batch_size=16, progress=False)
    feats, coords, attrs = load_bag(tmp_path / "s.h5")
    assert n == len(feats) == len(coords) > 0
    assert feats.shape[1] == dim
    assert attrs["encoder"] == enc
