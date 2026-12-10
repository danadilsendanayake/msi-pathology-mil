"""Tests for the accuracy upgrades: stain normalisation, QC filter, calibration,
site-holdout splits, augmentation and the fold ensemble."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msimil.data import BagDataset, patient_folds, site_of  # noqa: E402
from msimil.metrics import expected_calibration_error, fit_temperature  # noqa: E402
from msimil.quality import laplacian_variance, patch_ok  # noqa: E402
from msimil.stain import MacenkoNormalizer  # noqa: E402


def _he_image(seed=0, size=256):
    """Fake H&E: pink stroma with purple 'nuclei'."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (225, 160, 195), np.float32)  # eosin pink
    for _ in range(120):
        y, x = rng.integers(0, size, 2)
        r = rng.integers(3, 7)
        yy, xx = np.ogrid[:size, :size]
        img[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = (95, 55, 140)  # haematoxylin purple
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)



def _beer_lambert(HE, n=256, seed=0):
    """Physically simulated H&E tile: random stain concentrations through a
    given stain matrix (Beer-Lambert law), like a real scanner sees it."""
    rng = np.random.default_rng(seed)
    C = np.stack([rng.gamma(2, 0.35, n * n), rng.gamma(2, 0.25, n * n)])
    img = 240 * np.exp(-(HE @ C))
    return np.clip(img.T.reshape(n, n, 3) + rng.normal(0, 2, (n, n, 3)), 0, 255).astype(np.uint8)


def test_macenko_recovers_stains_and_harmonises_labs():
    he_a = np.array([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]])
    he_b = np.array([[0.50, 0.25], [0.80, 0.75], [0.33, 0.61]])  # a differently-staining lab
    he_a, he_b = he_a / np.linalg.norm(he_a, axis=0), he_b / np.linalg.norm(he_b, axis=0)
    a, b = _beer_lambert(he_a), _beer_lambert(he_b)  # same tissue, two labs
    na, nb = MacenkoNormalizer().fit(a), MacenkoNormalizer().fit(b)
    assert np.abs(na.HE[:, 0] - he_a[:, 0]).max() < 0.05  # haematoxylin vector recovered
    ta, tb = na.transform(a), nb.transform(b)
    assert ta.shape == a.shape and ta.dtype == np.uint8
    diff = lambda x, y: np.abs(x.astype(float) - y.astype(float)).mean()  # noqa: E731
    assert diff(ta, tb) < 0.5 * diff(a, b)


def test_macenko_unfitted_is_identity():
    blank = np.full((64, 64, 3), 245, np.uint8)  # glass only: can't fit
    n = MacenkoNormalizer().fit(blank)
    assert not n.fitted
    assert np.array_equal(n.transform(blank), blank)


def test_quality_filter():
    sharp = _he_image(1, 224)
    blurry = np.asarray(Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(6)))
    glass = np.full((224, 224, 3), 240, np.uint8)
    pen = sharp.copy()
    pen[:, :120] = (30, 60, 200)  # blue marker over half the patch
    assert laplacian_variance(sharp) > laplacian_variance(blurry)
    assert patch_ok(sharp)
    assert not patch_ok(blurry)
    assert not patch_ok(glass)
    assert not patch_ok(pen)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    true_logit = (y * 2 - 1) * 1.0 + rng.normal(0, 1.5, len(y))
    over = true_logit * 5  # an overconfident model
    T = fit_temperature(over, y)
    p_raw = 1 / (1 + np.exp(-over))
    p_cal = 1 / (1 + np.exp(-over / T))
    assert T > 2
    assert expected_calibration_error(y, p_cal) < expected_calibration_error(y, p_raw)


def test_site_of():
    assert site_of("TCGA-AA-3511") == "AA"
    assert site_of("SYN-0001") == "SYN-0001"


def test_site_folds_no_site_leakage():
    rng = np.random.default_rng(0)
    rows = []
    for site in [f"S{i}" for i in range(12)]:
        for p in range(6):
            lab = int(rng.random() < 0.35)
            rows.append({"slide_id": f"{site}-{p}", "patient_id": f"TCGA-{site}-{p:04d}", "label": lab})
    df = pd.DataFrame(rows)
    df["site_id"] = df.patient_id.map(site_of)
    for tr, va, te in patient_folds(df, n_folds=4, group_by="site"):
        S = [set(df.iloc[i].site_id) for i in (tr, va, te)]
        assert not (S[0] & S[1] or S[0] & S[2] or S[1] & S[2])


def test_bag_augmentation(tmp_path):
    import h5py

    feats = np.random.randn(1000, 16).astype(np.float16)
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f.create_dataset("features", data=feats)
    df = pd.DataFrame([{"slide_id": "s", "patient_id": "p", "label": 1}])
    x_eval, _, _ = BagDataset(df, tmp_path)[0]
    x_aug, _, _ = BagDataset(df, tmp_path, train=True, instance_drop=0.3, feat_noise=0.1)[0]
    assert x_eval.shape == (1000, 16)  # no augmentation at eval time
    assert x_aug.shape == (700, 16)


def test_ensemble_from_run_dir(tmp_path):
    from msimil.inference import ensemble_predict, load_ensemble
    from msimil.model import ABMIL

    cfg = {"model": "abmil", "in_dim": 16, "embed_dim": 8, "attn_dim": 4, "dropout": 0.0}
    for k in range(3):
        (tmp_path / f"fold{k}").mkdir()
        torch.manual_seed(k)
        m = ABMIL(16, 8, 4, dropout=0.0)
        torch.save({"model": m.state_dict(), "config": cfg, "temperature": 1.5, "threshold": 0.4},
                   tmp_path / f"fold{k}" / "best.pt")
    members = load_ensemble(tmp_path, torch.device("cpu"))
    assert len(members) == 3
    res = ensemble_predict(members, np.random.randn(50, 16).astype(np.float32), torch.device("cpu"))
    assert 0 <= res["prob"] <= 1 and len(res["member_probs"]) == 3
    assert res["attention"].shape == (50,)
    assert abs(res["prob"] - np.mean(res["member_probs"])) < 1e-9
    assert abs(res["threshold"] - 0.4) < 1e-9


def test_extract_with_stain_norm_and_qc(tmp_path):
    from msimil.features import build_encoder, extract_slide, load_bag
    from msimil.tiling import TileConfig

    img = Image.new("RGB", (1200, 1200), (245, 245, 245))
    tissue = Image.fromarray(_he_image(2, 800))
    mask = Image.new("L", (800, 800), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 799, 799], fill=255)
    img.paste(tissue, (200, 200), mask)
    p = tmp_path / "s.png"
    img.save(p)
    model, dim, mean, std = build_encoder("random")
    n = extract_slide(p, tmp_path / "s.h5", model.eval(), "random", mean, std, TileConfig(patch_size=112),
                      torch.device("cpu"), batch_size=16, progress=False, stain_norm=True, quality_filter=True)
    feats, coords, attrs = load_bag(tmp_path / "s.h5")
    assert n == len(feats) == len(coords) > 0
    assert attrs["stain_norm"] and attrs["quality_filter"]


def test_config_coerces_yaml_scientific_notation():
    import yaml

    from msimil.train import TrainConfig

    cfg = TrainConfig(lr=yaml.safe_load("1e-4"), max_patches=yaml.safe_load("4000"))
    assert cfg.lr == 1e-4 and isinstance(cfg.lr, float)
    assert cfg.max_patches == 4000


def test_youden_threshold_is_finite():
    from msimil.metrics import youden_threshold

    assert youden_threshold([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.5


def test_summarize_per_case_thresholds():
    from msimil.metrics import summarize

    y, p = np.array([1, 1, 0, 0]), np.array([0.3, 0.9, 0.2, 0.6])
    out = summarize(y, p, np.array([0.25, 0.25, 0.7, 0.7]))
    assert out["sensitivity"] == 1.0 and out["specificity"] == 1.0


def test_load_labels_skips_empty_bags(tmp_path):
    import h5py

    from msimil.data import load_labels

    for sid, n in [("a", 5), ("b", 0)]:
        with h5py.File(tmp_path / f"{sid}.h5", "w") as f:
            f.create_dataset("features", data=np.zeros((n, 4), np.float16))
    pd.DataFrame({"slide_id": ["a", "b"], "patient_id": ["p1", "p2"], "label": [0, 1]}).to_csv(
        tmp_path / "labels.csv", index=False)
    assert list(load_labels(tmp_path / "labels.csv", tmp_path).slide_id) == ["a"]
