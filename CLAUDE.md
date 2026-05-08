# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Offline handwritten signature verification research project. Goal: detect forged signatures using deep learning (Siamese networks). Preprocessing is done; model training is the next phase.

## Environment Setup

No `requirements.txt` exists. Install dependencies manually:

```bash
pip install opencv-python numpy matplotlib pandas scikit-learn jupyter
```

Run notebooks:

```bash
jupyter notebook
```

## Key Datasets

| Dataset | Writers | Script | Location |
|---------|---------|--------|----------|
| CEDAR | 55 | English | `CEDAR/full_org/`, `CEDAR/full_forg/` |
| BHSig260 | 260 | Bengali + Hindi | `BHSig260-Bengali/`, `BHSig260-Hindi/` |
| UTSig | ~115 | Persian | `UTSig/Genuine/`, `UTSig/Forgery/` |

Pre-split train/test directories exist for each dataset: `CEDAR_split/`, `BHSig_split/`, `UTSig_split/`.

## Architecture

### Preprocessing Pipeline (`CEDAR/CEDAR_Preprocessing.ipynb`)

Single notebook (1,345 lines) implementing the full pipeline:

1. Parse filenames → `(writer_id, sample_id)` from patterns like `original_5_12.png`
2. Grayscale → Denoise → Binarize (Otsu) → Morphological ops → Bounding-box crop
3. Resize to **155×220** with aspect-ratio-preserving padding → Normalize to [0, 1]
4. Batch-process all images → save as `.npy` files in `CEDAR/preprocessed/`
5. Writer-based train/test split: **38 writers train / 17 writers test** (no writer appears in both)
6. Generate positive pairs (genuine–genuine, label=1) and negative pairs (genuine–forged, label=0)

Output arrays: `X_genuine.npy` (1320, 155, 220), `X_forged.npy` (1320, 155, 220), corresponding `y_*.npy` writer ID arrays (~171 MB each).

### Pair-Based Learning Design

The model is designed as a **Siamese network**: two identical branches share weights, inputs are signature pairs, output is a similarity score. Train: ~1,520 pairs; Test: ~510 pairs.

### Cross-Dataset Generalization Experiments (`combination/`)

Three setups testing whether a model trained on combined datasets generalizes to an unseen dataset:
- `Deney_1`: CEDAR + UTSig → test on BHSig
- `Deney_2`: BHSig + UTSig → test on CEDAR
- `Deney_3`: CEDAR + BHSig → test on UTSig

## Current Status

Preprocessing complete. The repository does not yet contain model training code — that is the expected next step. Reference papers are in `*_MAKALE/` folders and root PDFs.
