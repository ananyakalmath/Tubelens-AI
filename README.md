# Tubelens AI — A Multimodal Tuberculosis Analysis System

A research pipeline for analysing chest X-ray images from the **TBX11K**
dataset. This is a backend-only, script/notebook-driven research project —
there is no UI or web dashboard. (An earlier version of this README stated
"no application server will ever be added"; as of this phase that has not
been revisited one way or the other — it remains out of scope for now, not
ruled out permanently.)

## Objective

Given a chest X-ray, the pipeline:

1. **Classifies Active TB-related vs. Non-TB** — implemented, trained,
   evaluated. (Active TB-related = Active TB + Active-and-Latent TB;
   Non-TB = Healthy + Sick-but-Non-TB; Latent-only TB is excluded.)
2. ~~Localizes TB abnormalities using bounding-box predictions~~ — **not
   implemented** (`src/localization/` is an empty module; no suitable
   trained localization model exists, so this is not attempted rather than
   faked).
3. **Estimates prediction confidence** — implemented (temperature-scaling
   calibration, validation-only).
4. **Explains predictions via Grad-CAM** — implemented (CNN-branch final
   conv stage).
5. **Generates a structured report**, including a narrowly-scoped
   VLM-generated component describing Grad-CAM saliency location — implemented.

## Architecture

```
Chest X-ray Input
  -> Preprocessing (resize/normalize; implemented)
  -> Hybrid CNN + Tiny ViT feature extraction (implemented, from-scratch)
  -> Adaptive gated feature fusion (implemented)
  -> Auxiliary ViT supervision (training-time only; implemented)
  -> Active TB-related / Non-TB classification (implemented, SWA-averaged)
  -> Grad-CAM explainability (implemented)
  -> Structured evidence fusion (implemented)
  -> VLM-based narrative (saliency location only; implemented, graceful fallback)
  -> Structured report output (Markdown; implemented)
```

**Deliberately NOT in this pipeline, despite existing elsewhere in the repo:**
U-Net lung segmentation and WGAN-GP Active-TB image synthesis are both fully
trained, standalone components (see `src/segmentation/`, `src/gan/`,
`outputs/checkpoints/unet_lung_segmentation/`, `outputs/checkpoints/gan/`),
but the frozen classifier was trained with `segmentation_enabled: false` and
`gan_augmentation_enabled: false` — it expects raw, whole chest X-rays.
Feeding it U-Net-segmented input now would be inconsistent with what the
frozen weights actually learned. Neither is wired into the pipeline above;
this is a verified, deliberate choice, not an oversight.

## Project structure

```
Tubelens-AI/
├── configs/                     # All paths & hyperparameters — never hardcode in src/
│   ├── config.yaml              # Master configuration (dataset, model, training, experiment)
│   └── report_template.yaml     # Structured sections for VLM report generation
├── data/
│   ├── raw/                     # Unmodified TBX11K images & annotations (not committed)
│   ├── processed/                # Preprocessed/resized/normalized images (not committed)
│   └── splits/                  # train/val/test manifest files (not committed)
├── notebooks/                    # Exploratory analysis & visual sanity checks (no app UI)
├── src/
│   ├── dataset/                  # TBX11K loading, parsing annotations, split generation
│   ├── preprocessing/             # Resizing, normalization, CLAHE, DICOM/PNG handling
│   ├── segmentation/              # Lung-field extraction (segmentation prior to feature extraction)
│   ├── augmentation/               # Albumentations pipelines + targeted GAN augmentation
│   ├── models/                     # CNN backbone, ViT backbone, fusion, classification/localization heads
│   ├── training/                   # Training loops, optimizers, schedulers (not yet run)
│   ├── evaluation/                 # Metrics: accuracy, AUC, sensitivity/specificity, IoU/mAP
│   ├── localization/               # Bounding-box abnormality localization logic
│   ├── explainability/             # Grad-CAM and evidence-overlay generation
│   ├── reporting/                  # VLM-based structured report generation
│   └── utils/                      # config loading, logging, reproducibility (seeding, env snapshot)
├── experiments/                  # Per-run experiment artifacts (config snapshot, results)
├── outputs/
│   ├── checkpoints/               # Saved model weights (not committed)
│   ├── metrics/                    # Evaluation results (CSV/JSON)
│   ├── visualizations/             # Grad-CAM overlays, confusion matrices, plots
│   └── reports/                    # Generated structured reports
├── scripts/
│   └── verify_environment.py      # Environment / hardware / config sanity check
├── tests/                         # Unit tests (pytest)
├── logs/                          # Run logs (not committed)
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment

This project targets:

- **Python**: 3.10+ (developed and verified against the locally detected
  Python **3.13.3**, via Homebrew on macOS).
- **Hardware**: Detected locally as **Apple Silicon (Apple M3, arm64)** —
  no NVIDIA/CUDA GPU present. PyTorch will use the **MPS** (Metal
  Performance Shaders) backend for GPU acceleration on this machine, with
  automatic CPU fallback for any op MPS does not yet support.

> If you move this project to a different machine (e.g. a CUDA Linux
> server), re-run `scripts/verify_environment.py` and install the PyTorch
> build appropriate for that machine instead (see below).

### Installation

The local Python (Homebrew-managed) is an "externally managed"
environment, so packages must be installed inside a virtual environment:

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install PyTorch + Torchvision
#    - Apple Silicon (MPS) and CPU-only machines: the standard PyPI wheels
#      already include MPS support, no special index needed.
python -m pip install torch torchvision

#    - If instead you have an NVIDIA GPU (CUDA) machine, install from the
#      CUDA-specific index instead, e.g. for CUDA 12.1:
#      python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install the remaining dependencies
python -m pip install -r requirements.txt
```

### Verify the environment

```bash
source .venv/bin/activate
python scripts/verify_environment.py
```

This checks the Python version, confirms every required package imports
correctly, detects CUDA/MPS/CPU and runs a tiny tensor smoke test on the
recommended device, confirms `configs/config.yaml` loads, and confirms the
expected directory structure is present. It does **not** touch any dataset,
pretrained model, or training loop.

## Configuration

All paths and hyperparameters live in [`configs/config.yaml`](configs/config.yaml),
organized into sections: `project`, `dataset`, `preprocessing`,
`augmentation`, `model`, `explainability`, `reporting`, `training`,
`evaluation`, and `experiment`. Load it from Python via:

```python
from src.utils.config import load_config
cfg = load_config()  # defaults to configs/config.yaml
```

Dataset paths currently point at `data/raw/TBX11K/...` but **the dataset
has not yet been downloaded or verified** — `src/utils/config.py` provides
`require_path_exists()` so any script that needs a real file fails with a
clear error instead of silently assuming it exists.

## Reproducibility & logging

- `src/utils/reproducibility.py` — `set_seed()` seeds Python/NumPy/PyTorch
  (CPU, CUDA, MPS) RNGs from `project.seed` in the config, and
  `get_environment_snapshot()` / `save_environment_snapshot()` record the
  Python/PyTorch version, device availability, and git commit hash
  alongside experiment outputs.
- `src/utils/logging_utils.py` — `get_logger()` gives every script/notebook
  a consistently formatted logger that writes to both the console and a
  timestamped file under `logs/`.

## Running tests

```bash
source .venv/bin/activate
pytest tests/
```

## Status

**Implemented, trained, and evaluated:**
- TBX11K dataset labeling, group-aware leakage-checked splits, preprocessing.
- Hybrid CNN + Tiny ViT (from scratch), adaptive gated fusion, auxiliary ViT
  supervision — `src/models/hybrid_cnn_vit_v2.py`.
- Full training loop with per-epoch monitoring —
  `src/training/classifier_trainer_v2.py`.
- Stochastic Weight Averaging (2-point, from the original run's best+last
  checkpoints) — the current selected model.
- Official, one-time final test-set evaluation of the selected model
  (`experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/`).
- Grad-CAM explainability (`src/explainability/gradcam.py`), structured
  evidence + report generation (`src/reporting/report_builder.py`), and a
  narrowly-scoped VLM narrative component
  (`src/reporting/vlm_narrative.py`, HuggingFaceTB/SmolVLM-256M-Instruct)
  with tested graceful fallback when unavailable.
- An end-to-end pipeline script tying all of the above together
  (`scripts/run_end_to_end_pipeline.py`).

**Not implemented:** bounding-box localization, severity scoring, a VLM-based
free-text clinical narrative (the VLM's role is deliberately limited to
describing Grad-CAM saliency location, never diagnosis), any UI or
application server.

**Existing but not integrated into the classifier pipeline:** U-Net lung
segmentation, WGAN-GP Active-TB synthesis (see Architecture above for why).

Do not expect any script beyond
`scripts/run_end_to_end_pipeline.py` and the training/evaluation scripts
listed above to produce real results — they do, and are exercised by
`pytest tests/` (241 passing as of this phase) plus the experiment
artifacts under `experiments/`.

## Running the Live Demo

Tubelens AI includes an interactive Streamlit application for demonstrating the trained Hybrid CNN-ViT V2 (SWA) classifier.

### Launch locally

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Launch the application:

```bash
streamlit run scripts/demo_app.py
```

Alternatively, use:

```bash
.venv/bin/streamlit run scripts/demo_app.py
```

Open http://localhost:8501 in your browser.

Ensure the trained model checkpoint and required configuration files are available. This launches the application locally; it is not publicly hosted.
