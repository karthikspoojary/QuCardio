# QKernel-ECG

**Quantum kernel circuit design for four-class ECG image classification**

[![Python 3.12.3](https://img.shields.io/badge/Python-3.12.3-blue)](https://www.python.org/)
[![Qiskit 1.2.4](https://img.shields.io/badge/Qiskit-1.2.4-purple)](https://qiskit.org/)
[![Aer 0.15.1](https://img.shields.io/badge/Qiskit--Aer-0.15.1-blueviolet)](https://qiskit.github.io/qiskit-aer/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-Frontend-cyan)](https://react.dev/)

Research prototype accompanying the AISEE 2027 paper *"A Systematic Ablation of Quantum Kernel Circuits for Four-Class ECG Image Classification"* (Paper ID 162).

> [!IMPORTANT]
> `QKernel-ECG` is a **research prototype and is not clinically validated**. The repository name `QuCardio` reflects early development naming and is distinct from Prabhu *et al.*'s *QuCardio* paper (*IEEE Access*, 2023).

---

## Contents

- [QKernel-ECG](#qkernel-ecg)
  - [Contents](#contents)
  - [Overview](#overview)
  - [Key findings](#key-findings)
  - [Results](#results)
  - [Pipeline architecture](#pipeline-architecture)
  - [Getting started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
    - [Run locally](#run-locally)
    - [Run with Docker](#run-with-docker)
  - [Datasets and reproducibility](#datasets-and-reproducibility)
    - [Verification scripts](#verification-scripts)
  - [API endpoints](#api-endpoints)
  - [Repository structure](#repository-structure)
  - [Limitations](#limitations)
  - [Citation](#citation)

---

## Overview

`QKernel-ECG` evaluates quantum kernel circuit design (`ZZFeatureMap`, 9 qubits) on 928 four-class 12-lead ECG scans.

| Item | Setting |
|---|---|
| Classes | Normal, Arrhythmia, Acute MI, History of MI |
| Features | Frozen ImageNet ResNet50 (`pool1_pool`) + 9-D randomized truncated SVD |
| Split | 80:20 stratified (`742 / 186`, `random_state=42`) |
| Ablation | 240 distinct configurations (60 circuits × 4 values of `C`) |

---

## Key findings

**Circuit design matters**

- In repeated 5×5-fold CV (fixed seed-42 SVD and scaler), `[0, π]` scaling with circular entanglement gains **5.41 pp** (p_NB = 5.6×10⁻⁵, post hoc) over `[0, 1]` scaling with linear entanglement at `C=5`.
- `[0, π]` shows no clear scaling benefit under full entanglement.
- On Qiskit 1.2.4 (`n=9`), `linear` equals `pairwise` and `circular` equals `sca` to about 10⁻¹⁵, leaving 3 distinct topologies and 60 distinct circuits.

**No advantage over tuned classical models**

- The train-selected QSVC (`[0, π]`, `full`, `r=1`, `C=5`), chosen strictly on the 742 training scans, beats a fixed-setting RBF SVM (84.95%, p_Holm = 0.0208) and a tuned cosine SVM (57.53%).
- Tests are inconclusive against 400-configuration RBF (93.55%) and periodic (94.62%) SVMs, tree ensembles (90.86–91.94%), and 64-D SVD models (95.70%).

**Calibration, noise, shortcuts, and transfer**

- Raw QSVC scores (`T=1`) have top-label ECE of 0.243–0.255. Out-of-fold inverse-temperature scaling in `softmax(T·f(x))` (`T_OOF` = 1.74 deployed, 1.88 train-selected) lowers it to 0.069 and 0.090; the web prototype uses a heuristic `T=4.0` to sharpen narrow confidence margins.
- In Aer density-matrix noise simulation of the deployed circuit, rescaling `C = 5/purity` recovers depolarizing degradation (53.23% → 91.94% at p₂q = 0.05).
- Holdout brightening (+30%), an outer 30-px border-cue check (84.41% RF accuracy), and external tests (Ray and rendered PTB-XL) expose shortcut sensitivity and poor transfer.

---

## Results

Khan dataset: holdout `n = 186`; repeated CV `N = 928`, 25 folds.

| Classifier | Holdout Acc. [95% CI] | Macro F1 | 25-Fold CV (mean ± SD) | p_Holm vs. train-sel. QSVC |
|---|---|---|---|---|
| **QSVC (train-sel.)** `[0,π]`, `full`, `r=1`, `C=5` | **93.01% [89.25–96.24]** | **0.927** | 91.34 ± 2.26% ¹ | — |
| QSVC (dep.†) `[0,π]`, `circular`, `r=2`, `C=5` | 94.62%† [90.86–97.31] | 0.944 | 92.11 ± 1.67%† | — |
| Periodic SVM (400-cfg, cal.) | 94.62% [91.40–97.85] | 0.944 | 89.44 ± 2.44% ² | 1.000 |
| RBF SVM (400-cfg, cal.) | 93.55% [89.78–96.77] | 0.931 | 90.17 ± 2.93% | 1.000 |
| Random Forest (500 trees) | 91.94% [88.17–95.70] | 0.912 | 92.31 ± 1.54% | 1.000 |
| XGBoost / LightGBM (300 trees each) | 90.86% [86.56–94.62] | 0.903 | 91.92 / 91.94% | 1.000 |
| Pegasos QSVC† `[0,1]`, `linear`, `r=2` | 91.94%† [87.63–95.70] | 0.913 | 85.28 ± 2.54%† | — |
| MobileNetV2 (fine-tuned) | 89.78% | 0.898 | — | — |
| RBF SVM (fixed `C=10`, `gamma=scale`, cal.) | 84.95% [79.57–89.78] | 0.841 | 80.47 ± 2.46% | **0.0208** |
| Cosine SVM (28-cfg, cal.) | 57.53% [50.54–64.52] | 0.555 | 60.36 ± 3.22% | < 10⁻¹⁵ |
| RBF SVM / RF (64-D SVD, inner CV) | 95.70% [92.47–98.39] | 0.954 / 0.951 | — | 1.000 / 0.875 |

† Settings chosen with the holdout in view (optimistic).
¹ Circuit re-selected in each fold (36-configuration inner CV). Fixing the train-selected circuit gives 92.63 ± 2.14%.
² 120-configuration inner CV.

Repeated CV fixes the seed-42 SVD and scaler. On a 2213×1572 scan (CPU, Intel i7-13620H), core QSVC inference takes **324.8 ms** and full gated inference takes **1,087.0 ms**.

---

## Pipeline architecture

```text
Uploaded Image
      │
      ▼
┌──────────────────────────────────────┐
│ Upstream Screening (HTTP 422 stop)   │
│ • 11 spatial & FFT heuristics        │
│ • Gate 1: MobileNetV2 ECG detector   │
└──────────────────────────────────────┘
      │ pass
      ▼
┌──────────────────────────────────────┐
│ OpenCV Preprocessing (340×340)       │
│ • Grayscale + contour crop (t=200)   │
│ • t=200 bitwise_not + 1×50 opening   │
│ • INTER_AREA resize + JPEG roundtrip │
└──────────────────────────────────────┘
      │
      ▼  Gate 2: column-autocorrelation & Sobel-axis check (HTTP 422 on fail)
┌──────────────────────────────────────┐
│ Feature Extraction & Reduction       │
│ • ResNet50 pool1_pool (462,400-D)    │
│ • Randomized TruncatedSVD → 9-D      │
│ • Gate 3: Mahalanobis d > 4.59       │  non-blocking OOD flag
│ • MinMaxScaler → [0,1] (×π for QSVC) │
└──────────────────────────────────────┘
      │
      ▼
RBF SVM / Pegasos QSVC† / QSVC (dep.†, T=4.0 softmax)
      │
      ▼
Class + Confidence + OOD Flag
```

---

## Getting started

### Prerequisites

- Python 3.12.3
- Node.js 20.19+ or 22.12+
- Redis *(optional, used for caching; falls back gracefully when unavailable)*

Versions used for the paper: `qiskit 1.2.4`, `qiskit-aer 0.15.1`, `qiskit-machine-learning 0.8.2`, `scikit-learn 1.8.0`, `xgboost 3.4.1`, `lightgbm 4.7.0`.

### Installation

```bash
git clone https://github.com/karthikspoojary/QuCardio.git
cd QuCardio

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cd frontend && npm install && cd ..
```

> [!NOTE]
> Trained `.pkl` models and statevector caches are not committed. Generate them into `backend/models/` and `data/` before starting the backend.

### Run locally

```bash
# Terminal 1: backend on port 8000
cd backend && uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2: frontend on port 5173
cd frontend && npm run dev
```

### Run with Docker

Requires the trained models in `backend/models/`, plus `data/sv_train_qsvc.npz` and `data/sv_train_pegasos.npz`.

```bash
touch backend/audit.db
docker compose up
```

The dashboard is served at `http://localhost:3000`.

---

## Datasets and reproducibility

All datasets referenced in the paper are public and de-identified.

| Dataset | Source | Use |
|---|---|---|
| Khan *et al.* (2021) | Mendeley Data V2, [`10.17632/gwbz3fsgp8.2`](https://doi.org/10.17632/gwbz3fsgp8.2) | Training and holdout; place in `data/raw/` (928 readable scans, 4 classes) |
| Ray (2024) | Mendeley Data V2, [`10.17632/xw9sd3btcs.2`](https://doi.org/10.17632/xw9sd3btcs.2) | External test (`N = 707`, 3 classes) |
| PTB-XL (Wagner *et al.*, 2020) | Rendered as 12-lead ECG images | Transfer: test folds 9–10 (`N = 4,184`); 1,200 training images from folds 1–8 (`1,000` for refitted SVD) |

The paper's inputs come from the fixed-threshold routine in `src/preprocessing/preprocess_inference.py`. `preprocess_ecg.py` is an Otsu-threshold variant and does not reproduce them.

### Verification scripts

```bash
# Train the deployed QSVC ([0, pi], circular, r=2, C=5; 94.62% holdout)
python src/quantum/train_qsvc.py

# Train the train-selected QSVC ([0, pi], full, r=1, C=5; 93.01% holdout)
python src/quantum/train_qsvc.py --entanglement full --reps 1 --class-weight balanced

# Verify Qiskit 1.2.4 (n=9) topology edge sets and statevector equivalence
python scripts/verify_topology_edges.py

# Re-run 400-cfg classical kernels, Holm-McNemar, and 240-cfg ablation 25-fold CV
python scripts/conference_crc_experiments.py

# Re-run centered KTA sweep across 400 nominal configs (100 tuples deduplicated to 60 distinct circuits)
python scripts/run_kta_sweep.py
```

---

## API endpoints

Served by `backend/main.py` at `http://localhost:8000`, with interactive OpenAPI docs at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/`, `/health` | Service info, loaded models, and backend status |
| `POST` | `/predict` | Single-scan classification (QSVC / SVM / Pegasos) with Gate 1–3 checks |
| `POST` | `/predict/batch` | Batch ECG upload inference |
| `POST` | `/predict/all` | Side-by-side comparison of all three prototype models |
| `POST` | `/predict/pdf` | Downloadable PDF summary report (research output) |
| `POST` | `/predict/gradcam` | Grad-CAM spatial saliency visualization |
| `GET` | `/circuit` | Active 9-qubit `ZZFeatureMap` parameters and counts |
| `GET` | `/ablation_data` | Ablation metrics |
| `GET` | `/history/export` | Prediction history export |

---

## Repository structure

```text
QuCardio/
├── config.py                    # Central paths and class mappings
├── requirements.txt             # Python dependencies
├── Dockerfile
├── docker-compose.yml           # Containerized deployment
│
├── backend/
│   ├── main.py                  # FastAPI backend (gates, preprocessing, inference)
│   ├── database.py              # SQLite prediction history store
│   ├── pdf_generator.py         # Prediction report generator
│   └── models/                  # Serialized models and reducers
│
├── frontend/                    # React + Vite web dashboard
│
├── src/
│   ├── preprocessing/           # Image preprocessing
│   ├── features/                # ResNet50 extraction and SVD reduction
│   ├── quantum/                 # QSVC and Pegasos training and tuning
│   ├── classical/               # Classical baselines
│   ├── ablation/                # Encoding, entanglement, feature maps, reps, SVD dims, KTA
│   ├── analysis/                # Statistics, cross-dataset tests, perturbations
│   └── ood/                     # Gate 1–3 OOD detectors and training
│
├── scripts/                     # Verification, experiment, and figure scripts
├── Doc/Conference_CRC/          # Conference paper sources (QKernel_ECG_CRC.tex, bundle)
└── results/                     # Experiment JSON outputs
```

---

## Limitations

- One small collection without patient identifiers, evaluated on a single 80:20 split.
- Class labels carry acquisition cues, and the PTB-XL test relies on proxy labels.
- The architecture and grid followed exploratory holdout runs, so reported accuracies may be optimistic.
- Paired tests with few discordant scans are underpowered.
- No quantum hardware was used, and no quantum speedup is claimed.

---

## Citation

```bibtex
@inproceedings{poojary2027ablation,
  author    = {Karthik S Poojary and Saumya Y M and Vaishnavi B Devadiga and
               Dion Vinston Dsouza and Inesh Jeethan Pinto and Muhammed Shammas},
  title     = {A Systematic Ablation of Quantum Kernel Circuits for
               Four-Class {ECG} Image Classification},
  booktitle = {2027 International Conference on Artificial Intelligence,
               Smart Electronic \& Energy Systems (AISEE 2027)},
  address   = {Mangaluru, India},
  year      = {2027},
  note      = {Paper ID 162}
}
```

The base front end (ResNet50 `pool1_pool` + 9-D SVD) follows:

> S. Prabhu, S. Gupta, G. M. Prabhu, A. V. Dhanuka, and K. V. Bhat, "QuCardio: Application of quantum machine learning for detection of cardiovascular diseases," *IEEE Access*, vol. 11, pp. 136122–136135, 2023. [`10.1109/ACCESS.2023.3338145`](https://doi.org/10.1109/ACCESS.2023.3338145)
