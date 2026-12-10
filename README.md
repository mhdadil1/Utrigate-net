# UTriGate-Net: Brain Tumor Segmentation (TensorFlow / Keras 3)

A from-scratch TensorFlow/Keras 3 implementation of **UTriGate-Net**, a 3D multi-modal brain tumor
segmentation network, together with a BraTS 2019 training and evaluation pipeline.
Final-year B.Tech project (Computer Science and Engineering, AI), TKM Institute of Technology.

> **Reference paper:** T. Zhou et al., *"UTriGate-Net: Uncertainty-aware brain tumor segmentation via
> triaxial context encoding and gated modality fusion"*, Expert Systems with Applications 321 (2026) 132258.
> DOI: 10.1016/j.eswa.2026.132258. This repository is an independent re-implementation of that
> architecture. It is not the authors' code.

## What is implemented

| Component | Where | Paper section |
|---|---|---|
| Triaxial Context Encoding (TCE) block: axial / coronal / sagittal asymmetric depthwise-separable dilated convolutions | `utrigate_net.py` | 3.3 |
| Dynamic weighted fusion (DyFusion) of the three branches | `utrigate_net.py` | 3.3 |
| Gated Modality Fusion (GMF) with shared gating and multi-scale dilated refinement | `utrigate_net.py` | 3.4 |
| Four parallel modality encoders, six levels, deep-supervision decoder | `utrigate_net.py` | 3.2 |
| Uncertainty-Regularized Weighted Loss (URWL) | `utrigate_net.py` | 3.5 |
| Dice and HD95 metrics, BraTS empty-mask conventions | `utrigate_net.py`, `train_brats.py` | 4.2 |
| Data pipeline: NIfTI to cached float16 volumes, tumour-centred patch sampling, flips | `train_brats.py` | 4.1 |
| Full-volume sliding-window inference with Gaussian weighting | `train_brats.py` | 4.2 |

Output channels are the three BraTS regions: Whole Tumour (WT), Tumour Core (TC) and Enhancing Tumour (ET),
each predicted with an independent sigmoid.

Deviations from the paper (for example smaller patches and filters for a 4 GB GPU, and a more stable
class-weighting rule in URWL) are switchable and documented in the `--help` output and the code docstrings.

## Current status

This is work in progress. The pipeline runs end to end, but the model has **not** been trained at a scale
that reproduces the paper's results.

First sanity run (`results/first_run/`): 5 BraTS 2019 cases (4 train / 1 validation), 10 epochs,
64x64x64 patches, filters 4-128 (38.4 M parameters), mixed precision, Adam (lr 5e-4).

| Evaluation | WT | TC | ET |
|---|---|---|---|
| Patch-level validation Dice, best epoch (tumour-centred patch) | 0.452 | 0.348 | 0.276 |
| Full-volume Dice (%), 1 validation case | 7.2 | 2.8 | 2.3 |
| Full-volume HD95 (mm), 1 validation case | 77.7 | 84.2 | 84.1 |

These numbers come from a tiny training set and are only a check that the pipeline works. They say nothing
about the architecture's real performance. Training on the full BraTS 2019 training set (335 cases) is the
next step. See `docs/progress_report.txt` for the debugging notes.

## Setup

```bash
git clone https://github.com/<your-username>/UTriGate-Net.git
cd UTriGate-Net
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10+ and TensorFlow 2.16+ (Keras 3) are required.

## Usage

Quick check that everything builds and trains (no dataset needed):

```bash
python utrigate_net.py                 # builds the model, runs one training step
python train_brats.py --synthetic --low_vram --epochs 2
```

Training on BraTS 2019 (download the data yourself from the
[BraTS challenge](https://www.med.upenn.edu/cbica/brats2019/data.html); it is not included here):

```bash
# 4 GB GPU preset: 64^3 patches, filters 4-128, mixed precision
python train_brats.py --data_dir path/to/MICCAI_BraTS_2019_Data_Training --low_vram --epochs 200

# Evaluate the best checkpoint on full volumes
python train_brats.py --data_dir path/to/MICCAI_BraTS_2019_Data_Training --low_vram --eval_only
```

Run `python train_brats.py --help` for all options.

## Repository layout

```
utrigate_net.py     model, URWL loss, Dice / HD95 metrics
train_brats.py      data pipeline, training loop, sliding-window evaluation
requirements.txt    dependencies
results/first_run/  metrics and training history of the first sanity run
docs/               progress report
```

## Acknowledgements

Architecture and loss design from Zhou et al. (2026). Data: BraTS 2019 (Menze et al., Bakas et al.).
