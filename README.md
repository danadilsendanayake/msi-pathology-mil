# MSI from H&E: predicting a tumour's genetics from its microscope slide

Microsatellite instability (MSI-H) is a genetic trait in about 15% of colorectal
cancers. It decides whether a patient is likely to respond to immunotherapy, and
finding it normally takes a separate molecular lab test. This project trains a model
to predict MSI status **directly from the routine H&E slide** that every patient
already has, and shows **which tissue regions drove the prediction**.

> **About this project.** I am building this as a self-directed learning project in
> computational pathology, reimplementing the approach of Kather et al. (Nature
> Medicine, 2019) with modern tools.
>
> **Status:** the full pipeline is implemented, tested (20 unit tests), and validated on
> synthetic data, where attention MIL reaches 0.998 AUROC against 0.64 for a mean-pooling
> baseline (details below). Experiments on real TCGA slides are in progress.

```
 whole-slide image (~100k x 100k px)
        │  tissue detection (Otsu) → patch QC (blur / glass / pen filter)
        ▼
 thousands of 224px patches at 20x  ── optional Macenko stain normalisation
        │  frozen encoder: ResNet-50 · UNI · UNI2-h · H-optimus-0
        ▼
 bag of patch embeddings  [N x 1024/1536]
        │  gated attention MIL (+ feature augmentation, EMA, label smoothing)
        ▼
 5-fold ensemble → calibrated P(MSI-H)  +  attention heatmap
```

**What makes this problem hard**
- **Gigapixel inputs**: you can't feed a slide to a CNN, so you build a tiling + QC + embedding pipeline.
- **Weak supervision**: one label per slide, thousands of unlabelled patches → multiple-instance learning (Ilse et al., 2018).
- **Foundation models**: supports an ImageNet ResNet and three pathology foundation models as encoders (comparison planned).
- **Batch effects**: stain normalisation, slide-offset augmentation, and *site-holdout* evaluation on unseen hospitals.
- **Rigorous evaluation**: grouped CV (no leakage), bootstrap CIs, calibration (ECE, Brier), a mean-pool baseline.
- **Interpretability + demo**: consensus attention heatmaps and a web app.

---

## 1. Set up (Windows / PowerShell)

```powershell
cd $HOME\Desktop\msi-pathology-mil
python -m venv .venv
.venv\Scripts\Activate.ps1
# PyTorch first — pick the CUDA build if you have an NVIDIA GPU: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pytest -q          # 20 tests, about a minute on CPU
```

## 2. Prove the pipeline works on synthetic data (no downloads)

```powershell
python scripts/make_synthetic.py
python scripts/train.py --config configs/synthetic.yaml
python scripts/train.py --config configs/synthetic.yaml --model meanpool --out_dir runs/synthetic_meanpool
```
MSI-H synthetic slides hide 3% "signal" patches under a slide-level staining batch effect:

| Model | Patient AUROC (5-fold) |
|---|---|
| Mean pooling (baseline) | 0.64 ± 0.10 |
| **Gated-attention MIL** | **0.998 ± 0.003** |

Averaging dilutes a rare signal; attention finds it.

**Does attention point at the right patches?** On synthetic data we know which
patches carry the signal, so we can check. Each slide is scored by the fold model that
never trained on it. Across 91 held-out MSI-H slides, **82% of the top-attended patches
are true signal patches** (chance: 3%). Below is the median slide, not a hand-picked one:

![Attention vs. ground-truth signal on a held-out synthetic slide](docs/attention_synthetic.png)

```powershell
python scripts/make_attention_figure.py --run runs/synthetic_abmil
```
Real-slide heatmaps (`scripts/make_heatmap.py`) will be added once the TCGA runs finish.

### Harder benchmark: old vs new training recipe
Fewer patients and only 1.5% signal patches (commands in `configs/synthetic_hard.yaml`).
Mean of 2 seeds:

| Training recipe | Patient AUROC (fold mean) | Pooled out-of-fold AUROC |
|---|---|---|
| Original (early stopping, no augmentation) | 0.42 | 0.45 |
| **Improved** (instance dropout, feature noise, label smoothing, warmup, EMA, final weights) | **0.88** | **0.96** |

Debugging this surfaced two real failure modes, now handled:
1. **Lucky epoch-0 checkpoints**: on a small validation set an *untrained* model can score well by chance and never be beaten. Checkpoints are no longer selected during warmup, and `select: last` keeps the final EMA weights instead.
2. **Memorisation instead of learning**: in about 1 in 5 folds the model fits the training slides by memorising them. The signal is provably learnable on those folds (an oracle scores 1.00), so this is optimisation, and validation AUROC flags it reliably (it stays near 0.5). `n_restarts: 3` retrains such folds from new initialisations and keeps the best on validation.

## 3. Real data: TCGA colorectal cancer

```powershell
# a) Slide list + MSI labels (GDC + cBioPortal, public, no login)
python scripts/fetch_tcga.py
# b) Download a small balanced subset first (~40 slides, capped at 30 GB)
python scripts/fetch_tcga.py --download 40 --max-gb 30
# c) Tile + QC + embed (resumable; ~2-5 min/slide on a GPU, much slower on CPU)
python scripts/extract_features.py --slides data/slides --encoder resnet50_trunc
# d) Train with patient-level 5-fold CV (improved recipe is the default)
python scripts/train.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml --model meanpool --out_dir runs/meanpool_resnet50
```
Outputs in `runs/<name>/`: `summary.json` (AUROC with 95% CI, AUPRC, sensitivity,
specificity, Brier, ECE), `roc_patient.png`, and per-fold checkpoints (with their
calibration temperature and decision threshold) and predictions.

**Labels:** MSI-H if the MANTIS score ≥ 0.4, otherwise MSS (MSIsensor ≥ 10 is the fallback).
Primary tumour slides only. MSI-H is ~15% of cases, so the download step oversamples it
and training uses a class-weighted loss.

**Scaling up:** the full cohort is ~600 slides and several hundred GB. Use NCI's
[gdc-client](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) with
`data/gdc_manifest.txt`, then put all slides in `data/slides` and use `data/labels_all.csv`.
With 40 slides expect wide confidence intervals; more slides helps more than anything else.

## 4. Accuracy upgrades: what to run and why

| Upgrade | How | Why it helps |
|---|---|---|
| **Better encoder** (biggest win) | `--encoder uni2` or `--encoder hoptimus0` | Pretrained on 100M+ pathology tiles, so features already encode tissue morphology. ImageNet ResNet has never seen tissue. |
| **Stain normalisation** | add `--stain-norm` | TCGA slides come from dozens of hospitals with different stain colours; Macenko maps them to one reference. |
| **Patch QC** | on by default | Blurry, glass and pen-marked patches add noise to every bag. |
| **Training recipe** | default in `configs/default.yaml` | Feature augmentation + EMA + label smoothing: see benchmark above. |
| **Fold ensemble** | pass a run *directory* to `--model` | Averages the 5 CV models; more accurate and stable than any one fold. |
| **Calibration** | on by default | Temperature scaling makes "0.8" mean ~80%. Doesn't change AUROC. |

Foundation models are gated: accept the terms on each Hugging Face page
([UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0),
[UNI](https://huggingface.co/MahmoodLab/UNI)), then run `huggingface-cli login` once.
H-optimus-0 has 1.1B parameters, so use a GPU with ~6 GB+ free.

```powershell
python scripts/extract_features.py --slides data/slides --encoder uni2 --stain-norm
python scripts/train.py --features_dir data/features/uni2_macenko --out_dir runs/abmil_uni2
```

**Planned comparison:** rows = encoder (ResNet-50, UNI2-h, H-optimus-0),
columns = mean-pool vs ABMIL, each with and without `--stain-norm`.

### Honest evaluation: unseen hospitals
```powershell
python scripts/train.py --features_dir data/features/uni2_macenko --group_by site --out_dir runs/uni2_site
```
This keeps whole TCGA tissue-source sites out of training. Expect AUROC to drop versus
patient-level splits; the size of the drop measures how much the model was leaning on
hospital-specific staining. If it drops a lot, try `--bag_shift 0.3`. You need enough
sites (at least folds + 2), so use the full cohort for this.

## 5. Predict, heatmaps, and the web demo

```powershell
# New slides, 5-fold ensemble
python scripts/predict.py --model runs/abmil_uni2 --encoder uni2 --stain-norm --slides path\to\slides

# Heatmap (consensus attention across folds)
python scripts/make_heatmap.py --model runs/abmil_uni2 `
  --slide data/slides/<slide>.svs --features data/features/uni2_macenko/<slide>.h5

# Web app
$env:MSIMIL_MODEL="runs/abmil_uni2"; $env:MSIMIL_ENCODER="uni2"; $env:MSIMIL_STAIN_NORM="1"
uvicorn app.server:app --port 8000      # open http://localhost:8000
```
Always use the same encoder and stain setting the model was trained with.

## Project layout
```
src/msimil/   slide.py (WSI I/O) · tiling.py (tissue mask, patch grid) · quality.py (patch QC)
              stain.py (Macenko) · features.py (encoders) · model.py (ABMIL, mean-pool)
              data.py (bags, augmentation, patient/site folds) · train.py · metrics.py
              inference.py (fold ensemble) · heatmap.py
scripts/      fetch_tcga.py · extract_features.py · train.py · predict.py · make_heatmap.py · make_synthetic.py
              make_attention_figure.py (attention vs ground truth, synthetic)
docs/         figures used in this README
app/          FastAPI server + single-page UI
configs/      default.yaml (TCGA) · synthetic.yaml · synthetic_hard.yaml
tests/        20 tests: shapes, leakage-free splits, tiling, QC, Macenko, calibration, ensemble
```

## Pitfalls this repo already handles
- **Patient / site leakage:** splits are grouped, and every fold asserts no overlap.
- **Class imbalance:** weighted loss, AUROC/AUPRC instead of accuracy, threshold picked on validation (Youden), never test.
- **Lucky checkpoints:** no selection during warmup; final EMA weights by default.
- **Huge bags:** random patch subsampling (`max_patches`) bounds memory.
- **Interrupted runs:** feature extraction skips finished slides; files are written atomically.

## Next steps (stretch goals)
1. **External validation:** test on CPTAC-COAD (same GDC portal), a cohort never used in training.
2. **Other targets:** BRAF/KRAS mutations or survival (Cox loss) with the same features.
3. **Stronger aggregators:** TransMIL or CLAM; compare against ABMIL on identical features.
4. **Tooling:** Weights & Biases logging and a Dockerfile.

## Background reading
- Kather et al., *Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer*, Nature Medicine 2019.
- Ilse, Tomczak & Welling, *Attention-based Deep Multiple Instance Learning*, ICML 2018.
- Macenko et al., *A method for normalizing histology slides for quantitative analysis*, ISBI 2009.
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Lu et al., *Data-efficient and weakly supervised computational pathology on whole-slide images* (CLAM), Nature BME 2021.
- Chen et al., *Towards a general-purpose foundation model for computational pathology* (UNI), Nature Medicine 2024.

## AI use declaration
I chose the approach, defined the experimental pipeline, and directed the development
of this project. AI coding assistants were used to accelerate implementation, including
writing code, debugging and refactoring. I ran the experiments and verified the reported
results, and I am reviewing every component in depth.

*Research and educational project. Not a medical device; not for clinical use.*
