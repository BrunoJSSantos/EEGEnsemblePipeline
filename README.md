# EEGEnsemblePipeline

**EEGEnsemblePipeline** is a modular Python framework for electroencephalography (EEG) signal preprocessing, exploratory statistical analysis, multi-channel oscilloscope visualization, and brain-computer interface (BCI) classification using a Hard-Voting AI Ensemble (**KNN**, **SVM**, and **ANN/MLP**) for robotic prosthesis control.

Designed around a 5-channel EEG sensor array (**AF3, T7, Pz, T8, AF4** — International 10–20 System, e.g., Emotiv Insight) and the *in vivo* dataset introduced by **J. Santos et al. (2026)**, the pipeline unifies signal cleaning, statistical inspection, and machine learning evaluation into a single interactive CLI suite.

---

## Table of Contents
1. [Project Architecture & Modules](#project-architecture--modules)
2. [Dataset Schema, Attributes & Data Types](#dataset-schema-attributes--data-types)
3. [Experimental Dataset Catalog](#experimental-dataset-catalog)
4. [Installation & Dependencies](#installation--dependencies)
5. [Usage Guide](#usage-guide)
6. [Configuration Constants](#configuration-constants)
7. [Citation & Academic Reference](#citation--academic-reference)

---

## Project Architecture & Modules

| Option | Module Function | Description |
| :--- | :--- | :--- |
| **1** | `filter_and_deduplicate_signal()` | Cleans single-channel raw recordings (comma-to-dot decimal conversion) and removes duplicate consecutive samples. |
| **2** | `run_exploratory_data_analysis()` | Computes descriptive statistics (`mean`, `std`, `min`, `max`) per EEG channel and renders a class-colored Seaborn pairplot. |
| **3** | `train_and_evaluate_ai_committee()` | Trains **KNN**, **SVM**, and **ANN (MLP)** classifiers on a 70/30 train-test split, combines them into a **Hard-Voting Committee**, and outputs Confusion Matrices, Accuracy, RMSE, and prediction histograms. |
| **4** | `evaluate_monte_carlo_accuracy_distribution()` | Runs 10 randomized 70/30 sub-sampling iterations to measure model stability and plots Kernel Density Estimate (KDE) accuracy histograms. |
| **5** | `launch_eeg_visualizer()` | Opens a hardware-accelerated **PyQt5 + PyQtGraph** multi-channel oscilloscope for real-time or offline CSV waveform playback and FFT analysis. |

---

## Dataset Schema, Attributes & Data Types

Because the pipeline covers raw acquisition, oscilloscope playback, and machine learning classification, it supports **three distinct CSV input schemas**:

### 1. Machine Learning & EDA Datasets (Modules 2, 3, and 4)
* **Format:** Comma-separated values (`,`) with a header row.
* **Missing Values:** Rows containing `NaN` or null values are automatically dropped prior to scaling.

| Attribute | Raw CSV Type | Processed Type | Preprocessing & Scaling Rule | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`AF3`** | `string` / `float` | `float64` | Strip `.` separator $\rightarrow$ `float / 1e8` | Left anterior frontal EEG electrode amplitude. |
| **`T7`** | `string` / `float` | `float64` | Strip `.` separator $\rightarrow$ `float / 1e8` | Left temporal EEG electrode amplitude. |
| **`Pz`** | `string` / `float` | `float64` | Strip `.` separator $\rightarrow$ `float / 1e8` | Midline parietal EEG electrode amplitude. |
| **`T8`** | `string` / `float` | `float64` | Strip `.` separator $\rightarrow$ `float / 1e8` | Right temporal EEG electrode amplitude. |
| **`AF4`** | `string` / `float` | `float64` | Strip `.` separator $\rightarrow$ `float / 1e8` | Right anterior frontal EEG electrode amplitude. |
| **`DESEJO`** | `int64` | `int64` | Unmodified (Target label `y`) | Binary mental state / intent class (`0` = baseline/negative, `1` = active intent/positive). |

### 2. Raw Single-Channel Filter Input (Module 1: `pre_filter.csv`)
* **Format:** Single-column text/CSV with 1 header row (ignored on load).
* **Decimal Notation:** European comma format (e.g., `4182,56`).

| Column Index | Raw Type | Output Type (`filtered.csv`) | Transformation |
| :--- | :--- | :--- | :--- |
| **`0` (Signal)** | `string` | `float64` | Replaces `,` with `.`, casts to `float`, and deduplicates via `pandas.unique()`. |

### 3. Oscilloscope Playback Datasets (Module 5: `datasets/<filename>.csv`)
* **Format:** Semicolon-separated values (`;`) with 1 header row, stored inside a local `datasets/` directory.
* **ADC Scaling (`plot_mode=1`):** Optionally multiplies raw sensor counts by `0.512` ($\mu\text{V}/\text{LSB}$).

| Column Index | Attribute | Data Type | Unit / Role |
| :--- | :--- | :--- | :--- |
| **`0`** | `AF3` | `float` | Sensor amplitude (raw counts or $\mu\text{V}$) |
| **`1`** | `T7` | `float` | Sensor amplitude (raw counts or $\mu\text{V}$) |
| **`2`** | `Pz` | `float` | Sensor amplitude (raw counts or $\mu\text{V}$) |
| **`3`** | `T8` | `float` | Sensor amplitude (raw counts or $\mu\text{V}$) |
| **`4`** | `AF4` | `float` | Sensor amplitude (raw counts or $\mu\text{V}$) |
| **`5`** | `Timestamp` | `float` | Sample acquisition timestamp (seconds or milliseconds) |

---

## Experimental Dataset Catalog

The pipeline comes pre-configured with the seven *in vivo* experimental BCI protocol datasets from J. Santos et al. (2026):

1. `1_Dataset_CALIBRACAO_ESTIMULOVISUAL.csv` — Visual stimulus calibration
2. `2_Dataset_CALIBRACAO_ESTIMULOVOCAL.csv` — Vocal/auditory stimulus calibration
3. `3_Dataset_CALIBRACAO_ESTIMULOMISTO.csv` — Mixed visual + vocal calibration
4. `4_Dataset_ACAO_PENSAMENTOPURO.csv` — Pure motor/action imagery (unreinforced)
5. `5_Dataset_ACAO_REFORCADO.csv` — Reinforced action imagery
6. `6_Dataset_SENTIMENTO_PENSAMENTOPURO.csv` — Pure emotional/affective thought (unreinforced)
7. `7_Dataset_SENTIMENTO_REFORCADO.csv` — Reinforced emotional/affective thought

---

## Installation & Dependencies

Ensure **Python 3.8+** is installed, then install the required scientific and GUI packages:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn PyQt5 pyqtgraph
```

> **Note:** If running in a headless server environment without display support, `PyQt5` and `pyqtgraph` can be omitted; Modules 1 through 4 will still run normally.

---

## Usage Guide

1. Place your CSV datasets in the root directory (and semicolon-delimited playback files inside `./datasets/`), or run `python generate_sample_eeg_data.py` to create synthetic test files.
2. Launch the interactive suite from the terminal:

```bash
python eeg_ensemble_pipeline.py
```

3. Select a module (`1`–`5`) and choose the target dataset index when prompted:

```text
========================================================
   EEG SIGNAL ANALYSIS & AI CLASSIFICATION SUITE
========================================================
  1. Signal Filtering & Deduplication (CSV Cleaner)
  2. Exploratory Data Analysis (Pairplot & Statistics)
  3. AI Committee Training & Evaluation (KNN + SVM + ANN)
  4. Monte Carlo Accuracy Distribution (10-Run Histograms)
  5. Real-Time / Offline EEG Oscilloscope (PyQtGraph GUI)
  0. Exit
========================================================
Select a module to execute: 3
```

---

## Configuration Constants

You can customize sensor channels, target column names, or dataset mappings at the top of `eeg_ensemble_pipeline.py`:

```python
EEG_CHANNELS = ["AF3", "T7", "Pz", "T8", "AF4"]
TARGET_COLUMN = "DESEJO"  # Update if renaming the CSV target header (e.g., "INTENT")
```

---

## Citation & Academic Reference

If you use this codebase or the associated *in vivo* EEG datasets in your research, please cite the following work:

> J. Santos, B., Avila, A., Barboza, M., Drigo, E., Leão, T., & Bock, E. (2026). Electroencephalogram Signal Acquisition System with Machine Learning for Robotic Prosthesis Control: In Vivo Dataset. *Artificial Intelligence and Applications*, 4(1), 26–47. https://doi.org/10.47852/bonviewAIA52024252

### BibTeX

```bibtex
@article{JSantos2026EEGProsthesis,
  author  = {J. Santos, B. and Avila, A. and Barboza, M. and Drigo, E. and Le{\~a}o, T. and Bock, E.},
  title   = {Electroencephalogram Signal Acquisition System with Machine Learning for Robotic Prosthesis Control: In Vivo Dataset},
  journal = {Artificial Intelligence and Applications},
  year    = {2026},
  volume  = {4},
  number  = {1},
  pages   = {26--47},
  doi     = {10.47852/bonviewAIA52024252},
  url     = {[https://doi.org/10.47852/bonviewAIA52024252](https://doi.org/10.47852/bonviewAIA52024252)}
}
```
