# Regularized Transformer for rs-fMRI Epilepsy Classification and Biomarker Discovery

[![medRxiv](https://img.shields.io/badge/medRxiv-2025.09.02.25334737-B31B1B)](https://www.medrxiv.org/content/10.1101/2025.09.02.25334737v1)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official code for the paper:

> **Interpretable Transformer Models for rs-fMRI Epilepsy Classification and Biomarker Discovery**
> Andrew Jeyabose Sundar et al.
> *medRxiv*, 2025. Under review at *Scientific Reports*.
> https://www.medrxiv.org/content/10.1101/2025.09.02.25334737v1

---

## Overview

This repository contains the implementation of a **Regularized Transformer** for
classifying epilepsy vs. healthy controls from resting-state fMRI (rs-fMRI)
time-series data, along with a comprehensive comparative study against nine
alternative deep learning architectures.

The model operates directly on parcellated rs-fMRI time series extracted via
fMRIPrep using the Schaefer 200-ROI atlas (Yeo 7-network parcellation), without
requiring a separate ICA decomposition or connectivity matrix construction step.

**Key contributions:**

- A regularized Transformer encoder with learned positional scaling, masked mean
  pooling, and aggressive dropout tuned for small clinical fMRI datasets
- Domain-specific data augmentation: time warping, adaptive noise injection,
  and structured temporal masking
- Subject-stratified 5-fold cross-validation (StratifiedGroupKFold) to prevent
  data leakage across patient scans
- Functional connectivity biomarker extraction: hyperconnected/hypoconnected
  regions, hub analysis, and network-level connectivity profiling
- Systematic comparison against 9 baselines under identical experimental conditions

---

## Architecture

```
Input: Parcellated rs-fMRI time series
       Shape: (B, 200 ROIs, T time steps)
              │
              ▼
  ┌─────────────────────────────┐
  │  Node Embedding             │  Linear(200→128) → GELU → Dropout(0.3)
  │                             │  → Linear(128→64) → LayerNorm
  └─────────────┬───────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │  Positional Encoding        │  Learned pos_embed + trainable scale (pos_scaler)
  └─────────────┬───────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │  Transformer Encoder        │  4 layers, 8 heads, d_model=64
  │  (4 × TransformerLayer)     │  FFN dim=256, GELU, Dropout=0.4
  │                             │  Padding mask from attention mask
  └─────────────┬───────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │  Masked Mean Pooling        │  Ignores padded time steps
  └─────────────┬───────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │  Classification Head        │  Linear(64→32) → GELU → Dropout(0.4)
  │                             │  → LayerNorm → Linear(32→2)
  └─────────────────────────────┘
                │
                ▼
         Log-softmax (2 classes: Control / Epilepsy)
```

**Regularization strategy for small clinical datasets:**
- Dropout 0.3 in embedding, 0.4 in transformer and classifier
- LayerNorm after embedding and within classifier head
- Xavier uniform weight initialization (skipping 1D parameter tensors)
- Gradient clipping (max norm 0.5) during training
- Class-weighted CrossEntropyLoss for epilepsy/control imbalance
- AdamW optimizer with weight decay 1e-4
- ReduceLROnPlateau scheduler (factor=0.5, patience=5)

---

## Data Augmentation

Three stochastic augmentations are applied independently during training
(each with probability p=0.5):

| Augmentation | Description | Motivation |
|---|---|---|
| **Time warping** | Interpolate to scale ×0.8–1.2, resample back | Simulates HRF timing variability |
| **Adaptive noise** | Gaussian noise σ ∈ [0.005, 0.02] | Scanner noise robustness |
| **Structured masking** | Binary mask 10–30% dropout | Corrupted frame robustness |

Padding strategy is also randomised per sample (zero / edge / mean) to prevent
the model from learning a fixed padding artefact.

---

## Comparative Models

The following architectures were trained and evaluated under identical conditions
(same folds, same augmentation, same optimizer setup):

| Model | Description |
|---|---|
| **RegularizedTransformer** | Proposed model (see above) |
| CNN1D | 1D CNN on projected ROI time series |
| CNN2D | 2D CNN treating each time step as spatial image |
| LSTM | Bidirectional LSTM with additive attention |
| GRU | Bidirectional GRU, final hidden state |
| GCN | Graph Convolutional Network on FC graph |
| GAT | Graph Attention Network on FC graph |
| CNN-LSTM | Hybrid spatial CNN + temporal LSTM |
| AttentionOnly | Single-layer multi-head self-attention |
| MLP | Flattened baseline |

Graph models (GCN, GAT) construct a functional connectivity graph per batch
by computing Pearson correlation and thresholding at the 85th–90th percentile
of absolute edge weights.

---

## Biomarker Extraction

After training, the best model is used to extract functional connectivity
biomarkers from an independent epilepsy cohort:

- **Hyperconnected regions**: Top positive correlations in epilepsy group
- **Hypoconnected regions**: Top negative correlations in epilepsy group
- **Hub regions**: ROIs with highest total connection strength (L1 norm of row)
- **Network-level analysis**: Mean within-network connectivity per Yeo network
- **Brain connectivity visualization**: Nilearn connectome plots (lateral, medial,
  dorsal, ventral views) with edge weight proportional to connection strength

Results are saved as:
- `epilepsy_biomarker_analysis.png` — 12-panel comprehensive visualization
- `epilepsy_brain_connectivity_top10.png` — Brain surface plot (top 10 connections)
- `epilepsy_biomarkers.json` — Full biomarker data in machine-readable format

---

## Dataset

**Training/validation:** rs-fMRI data from the MLVFT study (UNC Chapel Hill).
Participants include paediatric epilepsy patients and healthy controls.
Preprocessing via fMRIPrep; parcellation using Schaefer 200-ROI atlas.

**External validation:** Independent epilepsy cohort (UNC Chapel Hill).

> ⚠️ **No patient data is included in this repository.**
> All imaging data remains on secure institutional storage under IRB approval.
> `participants.csv` and `.npy` time-series files are not distributed.
> The code is provided for full pipeline reproducibility.

**Expected data format:**
```
data/
├── participants.csv          # columns: subject, group (Patient/Control), patient_id
└── parcellated_timeseries/
    ├── sub-01_timeseries.npy  # shape: (200, T)  — nodes × time
    ├── sub-02_timeseries.npy
    └── ...
```
Matrices are automatically transposed to (nodes, T) if loaded as (T, nodes).

---

## Repository Structure

```
epilepsy-fmri-transformer/
├── models/
│   ├── transformer.py     # RegularizedTransformer (proposed model)
│   ├── baselines.py       # 9 baseline architectures + MODEL_REGISTRY
│   └── __init__.py
├── training/
│   ├── trainer.py         # train_epoch, evaluate (shared by all models)
│   ├── train.py           # 5-fold CV training script for transformer
│   ├── compare.py         # Comparative study script for all models
│   └── __init__.py
├── data/
│   ├── dataset.py         # fMRI_Dataset, fMRI_Augmenter
│   ├── loader.py          # load_dataset utility
│   └── __init__.py
├── analysis/
│   ├── connectivity.py    # ConnectivityAnalyzer, load_schaefer_atlas
│   └── __init__.py
├── configs/
│   ├── train.yaml         # Transformer training hyperparameters
│   └── compare.yaml       # Comparative study configuration
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/andrew-jeyabose/epilepsy-fmri-transformer.git
cd epilepsy-fmri-transformer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**PyTorch Geometric** requires a separate installation step matching your
CUDA version. See https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

---

## Usage

### 1. Train the Regularized Transformer

```bash
# Edit data paths in configs/train.yaml first
python training/train.py --config configs/train.yaml
```

Outputs saved to `results/transformer/`:
- `best_model_fold{k}.pt` — best checkpoint per fold
- `best_overall_model.pt` — best checkpoint across all folds (highest AUC)
- `fold_results.json` — per-fold and aggregated metrics

### 2. Run the comparative study

```bash
# Edit models list and data paths in configs/compare.yaml
python training/compare.py --config configs/compare.yaml
```

Outputs saved to `results/comparison/`:
- `comparison_<timestamp>.json` — metrics for all models
- `comparison_<timestamp>.png` — accuracy and AUC comparison plot

### 3. Extract connectivity biomarkers

```python
from analysis import ConnectivityAnalyzer, load_schaefer_atlas
import numpy as np

coords, network_labels, region_labels = load_schaefer_atlas()
analyzer = ConnectivityAnalyzer(coords, network_labels, region_labels)

# Load your time-series arrays: list of (200, T) arrays
conn_matrices = analyzer.compute_connectivity_matrices(time_series_list)
avg_conn = np.mean(conn_matrices, axis=0)

analyzer.plot_top_connections_brain(
    avg_conn,
    title="Epilepsy — Top 10 Connections",
    n_connections=10,
    save_path="results/brain_connectivity.png",
)
```

---

## Configuration

Key hyperparameters in `configs/train.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `k_folds` | 5 | Number of stratified group CV folds |
| `num_epochs` | 200 | Maximum training epochs |
| `batch_size` | 8 | Mini-batch size |
| `learning_rate` | 1e-4 | AdamW initial learning rate |
| `weight_decay` | 1e-4 | AdamW L2 regularization |
| `grad_clip` | 0.5 | Max gradient norm |
| `early_stopping_patience` | 15 | Epochs without improvement before stopping |
| `augment_prob` | 0.5 | Per-augmentation application probability |

---

## Citation

If you use this code or build on this work, please cite:

```bibtex
@article{jeyabose2025transformer,
  author  = {Jeyabose Sundar, Andrew and Boerwinkle, Varina L. and Robinson, Belfin and others},
  title   = {Interpretable Transformer Models for rs-fMRI Epilepsy Classification
             and Biomarker Discovery},
  journal = {medRxiv},
  year    = {2025},
  doi     = {10.1101/2025.09.02.25334737},
  url     = {https://www.medrxiv.org/content/10.1101/2025.09.02.25334737v1}
}
```

---

## Related Work

This project is part of a series of deep learning studies on rs-fMRI at UNC Chapel Hill:

- **[fmri-contrastive-pretraining](https://github.com/andrew-jeyabose/fmri-contrastive-pretraining)** —
  Self-supervised SimCLR pre-training on rs-fMRI for foundational brain network embeddings
  *(Published: BioMedical Engineering OnLine, 2025)*

- **[fmri-spatiotemporal-segmentation](https://github.com/andrew-jeyabose/fmri-spatiotemporal-segmentation)** —
  Experimental ST-CNN for joint spatial segmentation and temporal signal modelling
  *(Negative result — published for reproducibility)*

---

## Author

**Andrew Jeyabose Sundar, Ph.D.**
Research Associate, UNC Chapel Hill
[Google Scholar](https://scholar.google.com/citations?user=4td6IKQAAAAJ) ·
[LinkedIn](https://www.linkedin.com/in/andrew-jeyabose/) ·
[andrewj.research@gmail.com](mailto:andrewj.research@gmail.com)

---

## License

MIT License. See [LICENSE](LICENSE) for details.
Note: This license covers the code only. The underlying dataset is not distributed
and remains subject to institutional data sharing agreements and IRB approval.
