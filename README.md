# MSI from H&E: predicting a tumour's genetics from its microscope slide

Microsatellite instability (MSI-H) is a genetic trait in about 15% of colorectal
cancers. It decides whether a patient is likely to respond to immunotherapy, and
finding it normally takes a separate molecular lab test. This project trains a model
to predict MSI status **directly from the routine H&E slide** that every patient
already has, and shows **which tissue regions drove the prediction**.

```
 whole-slide image (~100k x 100k px)
        │  tissue detection (Otsu on saturation)
        ▼
 thousands of 224px patches at 20x
        │  frozen encoder (ResNet-50 or UNI foundation model)
        ▼
 bag of patch embeddings  [N x 1024]
        │  gated attention MIL  ← learns which patches matter
        ▼
 P(MSI-H)  +  attention heatmap
```

**Why it's interesting (and what to say in interviews)**
- **Gigapixel inputs**: you can't feed a slide to a CNN, so you build a tiling + embedding pipeline.
- **Weak supervision**: one label per slide, thousands of unlabelled patches → multiple-instance learning (Ilse et al., 2018).
- **Foundation models**: swap ImageNet ResNet for UNI (pathology-pretrained) and compare.
- **Rigorous evaluation**: patient-level CV (no leakage), bootstrap CIs, a mean-pool baseline, out-of-fold ROC.
- **Interpretability + demo**: attention heatmaps and a web app.

---

## 1. Set up (Windows / PowerShell)

```powershell
cd $HOME\Downloads\msi-pathology-mil
python -m venv .venv
.venv\Scripts\Activate.ps1
# PyTorch first — pick the CUDA build if you have an NVIDIA GPU: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pytest -q          # 7 tests, ~10 s
```
(macOS/Linux: `source .venv/bin/activate`; everything else is the same.)

## 2. Prove the pipeline works on synthetic data (5 minutes, no downloads)

```powershell
python scripts/make_synthetic.py
python scripts/train.py --config configs/synthetic.yaml
python scripts/train.py --config configs/synthetic.yaml --model meanpool --out_dir runs/synthetic_meanpool
```
The synthetic MSI-H slides hide 3% "signal" patches under a slide-level staining
batch effect. Results from the test run:

| Model | Patient AUROC (5-fold) |
|---|---|
| Mean pooling (baseline) | 0.58 ± 0.11 |
| **Gated-attention MIL** | **1.00 ± 0.00** |

Averaging dilutes a rare signal; attention finds it. That's the whole case for MIL in one experiment.

## 3. Real data: TCGA colorectal cancer

```powershell
# a) Slide list + MSI labels (GDC + cBioPortal, public, no login)
python scripts/fetch_tcga.py
# b) Download a small balanced subset first (~40 slides, capped at 30 GB)
python scripts/fetch_tcga.py --download 40 --max-gb 30
# c) Tile + embed (resumable; ~2-5 min/slide on a GPU, much slower on CPU)
python scripts/extract_features.py --slides data/slides --encoder resnet50_trunc
# d) Train with patient-level 5-fold CV
python scripts/train.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml --model meanpool --out_dir runs/meanpool_resnet50
```
Outputs in `runs/<name>/`: `summary.json` (AUROC with 95% CI, sensitivity,
specificity), `roc_patient.png`, per-fold checkpoints and predictions.

**Labels:** MSI-H if the MANTIS score ≥ 0.4, otherwise MSS (MSIsensor ≥ 10 is the fallback).
Primary tumour slides only. MSI-H is ~15% of cases, so the download step oversamples it
and training uses a class-weighted loss.

**Scaling up:** the full cohort is ~600 slides and several hundred GB. Use NCI's
[gdc-client](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) with
`data/gdc_manifest.txt`, then put all slides in `data/slides` and use `data/labels_all.csv` as `labels_csv`.
With 40 slides, expect noisy results (wide CIs). That's normal; the CI tells you so.

## 4. Upgrade the encoder to UNI (the big accuracy jump)

1. Accept the terms at <https://huggingface.co/MahmoodLab/UNI> and run `huggingface-cli login`.
2. `python scripts/extract_features.py --slides data/slides --encoder uni`
3. `python scripts/train.py --features_dir data/features/uni --out_dir runs/abmil_uni`

Put ResNet vs UNI × mean-pool vs ABMIL in a 2×2 table in your write-up.

## 5. Heatmaps and the web demo

```powershell
python scripts/make_heatmap.py --ckpt runs/abmil_resnet50/fold0/best.pt `
  --slide data/slides/<slide>.svs --features data/features/resnet50_trunc/<slide>.h5

$env:MSIMIL_CKPT="runs/abmil_resnet50/fold0/best.pt"; $env:MSIMIL_ENCODER="resnet50_trunc"
uvicorn app.server:app --port 8000      # open http://localhost:8000
```

## Project layout
```
src/msimil/   slide.py (WSI I/O) · tiling.py (tissue mask, patch grid) · features.py (encoders)
              model.py (ABMIL, mean-pool) · data.py (bags, patient folds) · train.py · metrics.py · heatmap.py
scripts/      fetch_tcga.py · extract_features.py · train.py · make_heatmap.py · make_synthetic.py
app/          FastAPI server + single-page UI
configs/      default.yaml (TCGA) · synthetic.yaml
tests/        pytest suite (shapes, leakage-free splits, tiling, ABMIL learns)
```

## Pitfalls this repo already handles
- **Patient leakage:** splits are grouped by patient, and every fold asserts no overlap.
- **Class imbalance:** weighted loss, AUROC/AUPRC instead of accuracy, threshold picked on validation (Youden), not test.
- **Huge bags:** random patch subsampling during training (`max_patches`) bounds memory.
- **Interrupted runs:** feature extraction skips finished slides, and files are written atomically.

## Next steps (stretch goals)
1. **Site bias check:** TCGA slides carry hospital-specific staining. Hold out whole tissue-source sites (barcode chars 6–7) and see how much AUROC drops. Add Macenko stain normalisation and compare.
2. **External validation:** test on a cohort not used in training (e.g. CPTAC-COAD on the same GDC portal).
3. **Other targets:** BRAF/KRAS mutations or survival (Cox loss) with the same features.
4. **Tooling:** Weights & Biases logging, a Dockerfile, and a short write-up with your 2×2 results table.

## Background reading
- Kather et al., *Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer*, Nature Medicine 2019.
- Ilse, Tomczak & Welling, *Attention-based Deep Multiple Instance Learning*, ICML 2018.
- Lu et al., *Data-efficient and weakly supervised computational pathology on whole-slide images* (CLAM), Nature BME 2021.
- Chen et al., *Towards a general-purpose foundation model for computational pathology* (UNI), Nature Medicine 2024.

*Research and educational project. Not a medical device; not for clinical use.*
