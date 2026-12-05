# Factory Doctor ML

**A vibration-based machine fault classification system for predictive maintenance**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows-0078D4.svg)](https://www.microsoft.com/windows)
[![Competition](https://img.shields.io/badge/Task-Multi--class%20Classification-orange.svg)](./data/PROBLEM_STATEMENT.md)

Factory Doctor ML predicts one of five machine states from one-second vibration signals:

| Label | Meaning |
|---|---|
| `healthy` | The machine is operating normally |
| `imbalance` | A rotating component has off-centre weight |
| `misalignment` | Coupled shafts are not properly aligned |
| `bearing_fault` | Damage or wear is present in a bearing |
| `looseness` | Bolts, base, or another machine fit is loose |

This repository contains a complete V1 through V6 experimentation pipeline, with the final **V6 context-aware stacked ensemble** as the recommended submission.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproducing the Pipeline](#reproducing-the-pipeline)
- [Final V6 Architecture](#final-v6-architecture)
- [Leakage and Validation](#leakage-and-validation)
- [Output Files](#output-files)
- [Reports](#reports)
- [Limitations](#limitations)
- [Contributing](#contributing)

---

## Overview

Each sample contains 2,048 vibration readings recorded at 2,048 Hz, representing one second of accelerometer data. Machine metadata provides additional context such as RPM, load, motor power, machine type, bearing model, sensor location, and operating temperature.

The project evaluates models with **macro-averaged F1 score** across all five classes, ensuring that uncommon faults are not ignored.

Feature engineering combines:

- Time-domain statistics
- FFT and order-domain harmonics
- Hilbert envelope analysis
- Bearing-fault envelope features
- Time-synchronous averaging
- Welch spectral statistics
- Wavelet-packet features
- Shaft-order bins and stationarity features
- Machine-type and sensor-mount context

---

## Dataset

Place the competition-provided files in `data/`:

| File | Shape | Description |
|---|---:|---|
| `train_vibration.npy` | `(20000, 2048)` | Training vibration signals |
| `train_machines.csv` | 20,000 rows | Training machine metadata and labels |
| `test_vibration.npy` | `(10000, 2048)` | Test vibration signals |
| `test_machines.csv` | 10,000 rows | Test machine metadata |
| `bearings.csv` | 6 rows | Bearing fault-frequency orders |
| `sample_submission.csv` | 10,000 rows | Required submission ID order |

The problem statement is available in [data/PROBLEM_STATEMENT.md](./data/PROBLEM_STATEMENT.md).

---

## Key Results

| Version | Validation method | Macro-F1 | Accuracy | OOF errors |
|---|---|---:|---:|---:|
| V1 XGB + LGB | 5-fold OOF | 0.967203 | 0.964700 | 706 |
| V2 LGB + XGB + CAT | 5-fold OOF | 0.968069 | 0.965600 | 688 |
| V5 4-GBDT mix | 5-fold OOF | 0.968576 | 0.966150 | 677 |
| **V6 final hybrid stack** | **Nested 5-fold OOF** | **0.969260** | **0.966900** | **662** |

### Recommended Submission

```text
v6/submission_v6_final_20261205.csv
```

Validation result:

- 10,000 rows
- Correct `id,label` columns
- Exact test-ID order
- Unique IDs
- No missing values
- Only valid lowercase labels
- 99.55% agreement with the V5 submission

---

## Project Structure

```text
factory-doctor-ml/
├── data/
│   ├── PROBLEM_STATEMENT.md
│   ├── bearings.csv
│   ├── sample_submission.csv
│   ├── train_machines.csv
│   └── test_machines.csv
├── features/                 # V1 and V2 cached feature tables
├── models/                   # V1 and V2 model bundles
├── reports/                  # V1/V2 metrics and error reports
├── submissions/              # Validated V1-V5 submissions
├── notebooks/
│   ├── starter_notebook.ipynb
│   └── factory_doctor.ipynb
├── src/
│   ├── features.py           # V1 feature extraction
│   ├── features_v2.py        # V2 feature extraction
│   ├── train.py              # V1 model training
│   ├── train_v2.py           # V2 model training
│   ├── analyze_ensemble.py
│   ├── optimize_v2.py
│   ├── predict.py
│   └── validation.py
├── v5/
│   ├── src/
│   ├── features/
│   ├── models/
│   ├── reports/
│   └── FINAL_V5_REPORT.md
├── v6/
│   ├── src/
│   ├── features/
│   ├── oof/
│   ├── models/
│   ├── reports/
│   ├── config.yaml
│   ├── folds_seed42.npy
│   ├── FINAL_V6_REPORT.md
│   └── submission_v6_final_20261205.csv
├── requirements.txt
└── README.md
```

`venv/`, cached NumPy feature files, CatBoost logs, and large model bundles are local/generated artifacts. They may be excluded from GitHub uploads using `.gitignore`.

---

## Installation

### Requirements

- Windows
- Python 3.10
- 8 GB RAM or more recommended
- LightGBM, XGBoost, CatBoost, scikit-learn, pandas, NumPy, and SciPy

### Create a virtual environment

PowerShell:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the included `venv/` environment is already available:

```powershell
.\venv\Scripts\Activate.ps1
```

Launch Jupyter:

```powershell
jupyter notebook notebooks\starter_notebook.ipynb
```

---

## Quick Start

### Validate the final submission

```powershell
.\venv\Scripts\python.exe -u src\validation.py v6\submission_v6_final_20261205.csv
```

### Inspect the data

```powershell
.\venv\Scripts\python.exe -c "import numpy as np, pandas as pd; x=np.load('data/train_vibration.npy'); m=pd.read_csv('data/train_machines.csv'); print('Signals:', x.shape); print('Machines:', m.shape); print(m.head())"
```

### Run the V1 feature extraction

```powershell
.\venv\Scripts\python.exe -u src\features.py --data-dir data --out-dir features --chunk-size 2000
```

---

## Reproducing the Pipeline

### V2 features

```powershell
.\venv\Scripts\python.exe -u src\features_v2.py --data-dir data --out-dir features --chunk-size 2000
```

### V5 pipeline

```powershell
.\venv\Scripts\python.exe -u v5\src\features_v5.py
.\venv\Scripts\python.exe -u v5\src\train_v5.py
.\venv\Scripts\python.exe -u v5\src\predict_v5.py
```

### V6 pipeline

```powershell
.\venv\Scripts\python.exe -u v6\src\phase0_audit.py
.\venv\Scripts\python.exe -u v6\src\phase1_verify_and_shift.py
.\venv\Scripts\python.exe -u v6\src\phase2_error_analysis.py
.\venv\Scripts\python.exe -u v6\src\phase3_complementary_blending.py
.\venv\Scripts\python.exe -u v6\src\features_v6.py --data-dir data --v5-dir v5\features --out-dir v6\features --chunk-size 2000
.\venv\Scripts\python.exe -u v6\src\phase4_stacking.py
.\venv\Scripts\python.exe -u v6\src\phase5_select.py
.\venv\Scripts\python.exe -u v6\src\phase6_predict.py
```

The final stage writes the submission, OOF probabilities, test probabilities, and meta-model bundle.

---

## Final V6 Architecture

The recommended model is a context-aware hybrid:

### Meta-Learner A — Bagged V6 LightGBM

- Nine V6 base model probability matrices
- Five LightGBM seeds: `42, 100, 2026, 777, 999`
- 120 estimators
- Maximum depth 2
- RPM, load, power, machine type, and sensor mount context

### Meta-Learner B — Curated V5/V6 Logistic Stack

- 13 curated V5/V6 base models
- Logistic regression with `C=0.2`
- RPM, load, power, machine type, and sensor mount context

### Final blend

```text
75% Bagged V6 LightGBM + 25% Curated V5/V6 Logistic Stack
```

The final probability blend does not use fragile class multipliers or nested-CV-selected thresholds.

---

## Leakage and Validation

The project uses the exact 5-fold split stored in [v6/folds_seed42.npy](./v6/folds_seed42.npy).

### Applied safeguards

- Stratified out-of-fold validation
- Leakage-safe feature preprocessing
- Fold-only category encoding
- Fold-only machine-type and sensor-mount group statistics
- Per-signal feature extraction
- Adversarial train/test shift testing
- Nested selection checks for stacking and probability blends
- Submission-ID, shape, null, duplicate, and label validation

Adversarial validation showed an AUC of approximately `0.50313`, indicating no meaningful covariate shift between the training and test feature distributions.

---

## Output Files

The final V6 run generates:

- [v6/submission_v6_final_20261205.csv](./v6/submission_v6_final_20261205.csv)
- `v6/oof/v6_final_nested_oof.npy`
- `v6/oof/v6_final_test_probs.npy`
- `v6/models/v6_final_meta_bundle.joblib`

Additional historical submissions are stored in [submissions/](./submissions/).

---

## Reports

- [Final V6 report](./v6/FINAL_V6_REPORT.md)
- [V6 workspace audit](./v6/WORKSPACE_AUDIT.md)
- [V6 progress log](./v6/PROGRESS.md)
- [Distribution shift report](./v6/DISTRIBUTION_SHIFT_REPORT.md)
- [Error analysis report](./v6/ERROR_ANALYSIS_REPORT.md)
- [Final V5 report](./v5/FINAL_V5_REPORT.md)
- [V1/V2 improvement report](./reports/model_improvement_report.md)

---

## Limitations

- Training labels contain a small amount of known or suspected label noise.
- The OOF score is not a guarantee of public or private leaderboard performance.
- Local package versions can affect binary model artifacts and runtime.
- CatBoost training may create files in `catboost_info/`.
- Full model and feature artefacts can be too large for convenient GitHub storage.

---

## Contributing

Bug fixes and improvements are welcome. Please keep changes reproducible and report:

- The command used
- Random seed
- CV configuration
- Feature changes
- OOF Macro-F1
- Submission validation result

Do not add generated virtual environments, raw datasets, model checkpoints, or caches unless they are intentionally part of the repository release.
