# Bearing Fault Detection via Vibration Analysis and Machine Learning

> **Key finding:** Raw kurtosis becomes unreliable at high sampling rates (48 kHz) because
> healthy bearings exhibit elevated impulsiveness from surface micro-transients.
> Envelope analysis via the Hilbert transform restores reliable fault detection
> across all sampling rates.

A portfolio-quality end-to-end predictive maintenance project using the
[CWRU Bearing Dataset](https://engineering.case.edu/bearingdatacenter).

---

## The Core Problem

Standard vibration health indicators like raw kurtosis can **fail** at high sampling rates:

![Kurtosis Study](reports/figures/03_kurtosis_study.png)

*At 48 kHz, healthy bearing kurtosis can exceed faulty bearing kurtosis — making raw kurtosis
an unreliable fault indicator. Envelope kurtosis (bottom row) correctly separates healthy from
faulty at both sampling rates.*

---

## Pipeline Overview

```
Raw .mat files
     │
     ▼
Signal Preprocessing      ← DC removal, detrending, windowing
     │
     ▼
FFT Analysis              ← Spectrum, bearing fault frequencies (BPFI, BPFO, BSF)
     │
     ▼
Bandpass Filter           ← Isolate structural resonance band (3–8 kHz)
     │
     ▼
Hilbert Envelope          ← Demodulate amplitude modulation from fault impacts
     │
     ▼
Feature Extraction        ← 31 features: time-domain + frequency + envelope
     │
     ┌──────────┬──────────┐
     ▼          ▼          ▼
 Isolation   Autoencoder  Gradient
  Forest                  Boosting
(unsuperv.) (unsuperv.)  (supervised)
     │          │          │
     └──────────┴──────────┘
                │
                ▼
     Evaluation + Bootstrap CI
```

---

## Models

| Model | Type | Training Data | Role |
|-------|------|--------------|------|
| **Isolation Forest** | Unsupervised | Normal only | Baseline anomaly detector |
| **Autoencoder** | Deep unsupervised | Normal only | Representation-based anomaly detection |
| **Gradient Boosting** | Supervised | All labelled | Fault type classification + upper bound |

---

## Results

*[Fill in your results after running the notebooks]*

| Model | AUC-ROC | 95% CI | F1 |
|-------|---------|--------|----|
| Isolation Forest | — | — | — |
| Autoencoder | — | — | — |
| Gradient Boosting | — | — | — |

---

## Project Structure

```
bearing-fault-detection/
├── configs/
│   └── config.yaml              # All hyperparameters and signal parameters
├── data/
│   ├── raw/                     # CWRU .mat files (download separately)
│   │   ├── DOWNLOAD_INSTRUCTIONS.md
│   │   └── cwru_file_id_mapping.csv
│   ├── processed/               # Segmented windows (auto-generated)
│   └── features/                # Extracted feature matrices (auto-generated)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_processing.ipynb
│   ├── 03_kurtosis_study.ipynb  ← Start here for the key finding
│   ├── 04_feature_extraction.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── loader.py            # CWRU .mat loader
│   │   └── segmenter.py         # Window segmentation
│   ├── signal/
│   │   ├── preprocessing.py     # DC removal, detrending
│   │   ├── fft_analysis.py      # FFT, bearing fault frequencies
│   │   ├── filtering.py         # Butterworth bandpass filter
│   │   └── envelope.py          # Hilbert transform envelope analysis
│   ├── features/
│   │   ├── time_domain.py       # RMS, kurtosis, crest factor, ...
│   │   ├── frequency_domain.py  # Spectral entropy, fault freq energy, ...
│   │   ├── envelope_features.py # Envelope kurtosis, envelope spectrum peaks
│   │   └── feature_pipeline.py  # Unified extraction pipeline
│   ├── models/
│   │   ├── isolation_forest.py
│   │   ├── autoencoder.py       # PyTorch autoencoder
│   │   └── gradient_boosting.py # XGBoost classifier
│   └── evaluation/
│       ├── metrics.py           # AUC, F1, confusion matrix
│       ├── bootstrap.py         # Monte Carlo confidence intervals
│       └── visualisation.py     # All project figures
├── tests/
│   ├── test_signal_processing.py
│   ├── test_features.py
│   └── test_models.py
├── reports/
│   ├── figures/                 # All saved plots
│   └── final_report.md          # Technical report
└── configs/
    └── config.yaml
```

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/yourusername/bearing-fault-detection
cd bearing-fault-detection
pip install -r requirements.txt
```

### 2. Download the dataset

Follow the instructions in [`data/raw/DOWNLOAD_INSTRUCTIONS.md`](data/raw/DOWNLOAD_INSTRUCTIONS.md).
Place all `.mat` files in `data/raw/`.

### 3. Run the notebooks in order

```bash
jupyter notebook notebooks/
```

Run notebooks 01 → 06 in order. Each notebook is self-contained and saves
outputs to `data/features/`, `models/`, and `reports/figures/`.

### 4. Run the tests

```bash
pytest tests/ -v
```

Tests use synthetic signals — no dataset download required.

---

## Key Concepts Demonstrated

**Signal processing:**
- FFT-based spectral analysis and bearing fault frequency identification
- Butterworth bandpass filter design targeting structural resonance
- Hilbert transform for envelope demodulation
- Why raw kurtosis fails and how envelope kurtosis fixes it

**Machine learning:**
- Unsupervised anomaly detection (Isolation Forest, Autoencoder)
- Supervised multi-class classification (Gradient Boosting / XGBoost)
- Feature importance for interpretability
- Feature ablation to quantify engineering value

**Evaluation:**
- AUC-ROC, F1, confusion matrices
- Bootstrap confidence intervals (Monte Carlo, 1000 iterations)
- Feature ablation study

---

## Dataset

**Case Western Reserve University Bearing Dataset**
- 4 fault classes: normal, inner race, outer race, ball
- 3 severity levels: 0.007", 0.014", 0.021" fault diameter
- Sampling rates: 12 kHz and 48 kHz
- Bearing: SKF 6205-2RS JEM

Citation:
> K.A. Loparo, "Bearings Vibration Data Set," Case Western Reserve University.
> https://engineering.case.edu/bearingdatacenter

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-blue)
![SciPy](https://img.shields.io/badge/SciPy-1.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)

---

## License

MIT License. Dataset is © Case Western Reserve University — see their
[terms of use](https://engineering.case.edu/bearingdatacenter).
