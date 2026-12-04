"""
================================================================================
Synthetic EEG Dataset Generator for EEGEnsemblePipeline
================================================================================
Description:
    Generates synthetic CSV test files conforming to all three input schemas
    required by `eeg_ensemble_pipeline.py`:
      1. Single-column comma-decimal raw signal (`pre_filter.csv`) for Module 1.
      2. Dot-formatted 5-channel EEG + binary target datasets (root directory)
         for Exploratory Data Analysis (Module 2) and AI Classification
         (Modules 3 & 4).
      3. Semicolon-delimited multi-channel time-series files (`datasets/` folder)
         for the PyQtGraph EEG Oscilloscope (Module 5).
================================================================================
"""

import os
import numpy as np
import pandas as pd

EEG_CHANNELS = ["AF3", "T7", "Pz", "T8", "AF4"]
TARGET_COLUMN = "DESEJO"

DATASET_FILENAMES = [
    "1_Dataset_CALIBRACAO_ESTIMULOVISUAL.csv",
    "2_Dataset_CALIBRACAO_ESTIMULOVOCAL.csv",
    "3_Dataset_CALIBRACAO_ESTIMULOMISTO.csv",
    "4_Dataset_ACAO_PENSAMENTOPURO.csv",
    "5_Dataset_ACAO_REFORCADO.csv",
    "6_Dataset_SENTIMENTO_PENSAMENTOPURO.csv",
    "7_Dataset_SENTIMENTO_REFORCADO.csv",
]


def format_as_dot_separated_string(value: float) -> str:
    """
    Converts a normalized floating-point EEG amplitude (e.g., 42.15348912)
    into the dot-grouped raw integer string format expected by the pipeline's
    preprocessing function (e.g., '4.215.348.912').
    """
    scaled_int = int(round(value * 100_000_000))
    return f"{scaled_int:,}".replace(",", ".")


def generate_raw_filter_csv(filename: str = "pre_filter.csv", num_samples: int = 120) -> None:
    """
    Generates Schema 2: Single-column raw signal file using European comma
    decimal notation and intentional consecutive duplicates for Module 1.
    """
    rng = np.random.default_rng(seed=42)
    base_values = np.round(rng.uniform(4100.0, 4300.0, size=num_samples // 2), 2)

    # Duplicate values intentionally so deduplication produces a clear reduction
    duplicated_stream = np.repeat(base_values, 2)

    with open(filename, "w", encoding="utf-8") as file:
        file.write("Raw_Channel_Amplitude\n")
        for val in duplicated_stream:
            comma_formatted = f"{val:.2f}".replace(".", ",")
            file.write(f"{comma_formatted}\n")

    print(f"[CREATED] '{filename}' ({len(duplicated_stream)} rows, {len(base_values)} unique samples)")


def generate_ml_and_eda_datasets(num_samples_per_class: int = 150) -> None:
    """
    Generates Schema 1: Comma-separated EEG datasets in the root directory
    with separable Gaussian distributions for Class 0 (baseline) and Class 1
    (active intent) so classifiers and pairplots display meaningful structure.
    """
    for idx, filename in enumerate(DATASET_FILENAMES, start=1):
        rng = np.random.default_rng(seed=100 + idx)

        # Class 0: Baseline mental state (~41.5 to 42.2 uV scaled)
        class_0_signals = rng.normal(
            loc=[41.80, 41.20, 41.50, 41.30, 41.85],
            scale=[0.18, 0.15, 0.16, 0.15, 0.18],
            size=(num_samples_per_class, len(EEG_CHANNELS)),
        )
        labels_0 = np.zeros(num_samples_per_class, dtype=int)

        # Class 1: Active cognitive/motor intent (~42.1 to 42.8 uV scaled)
        class_1_signals = rng.normal(
            loc=[42.35, 41.65, 42.05, 41.75, 42.40],
            scale=[0.20, 0.17, 0.18, 0.17, 0.20],
            size=(num_samples_per_class, len(EEG_CHANNELS)),
        )
        labels_1 = np.ones(num_samples_per_class, dtype=int)

        # Combine and shuffle rows
        X_combined = np.vstack([class_0_signals, class_1_signals])
        y_combined = np.concatenate([labels_0, labels_1])

        shuffle_idx = rng.permutation(len(y_combined))
        X_combined = X_combined[shuffle_idx]
        y_combined = y_combined[shuffle_idx]

        # Build DataFrame with dot-separated string representations
        df_dict = {}
        for col_idx, channel in enumerate(EEG_CHANNELS):
            df_dict[channel] = [
                format_as_dot_separated_string(val) for val in X_combined[:, col_idx]
            ]
        df_dict[TARGET_COLUMN] = y_combined

        df = pd.DataFrame(df_dict)
        df.to_csv(filename, index=False)
        print(f"[CREATED] '{filename}' ({len(df)} rows)")


def generate_oscilloscope_playback_datasets(
    output_dir: str = "datasets",
    duration_sec: float = 8.0,
    sampling_rate_hz: int = 128,
) -> None:
    """
    Generates Schema 3: Semicolon-delimited multi-channel time-series CSVs
    inside `./datasets/` for Module 5 (PyQtGraph real-time/offline monitor).
    Synthesizes realistic Alpha (10 Hz) and Beta (20 Hz) EEG oscillations.
    """
    os.makedirs(output_dir, exist_ok=True)
    num_samples = int(duration_sec * sampling_rate_hz)
    timestamps = np.linspace(0.0, duration_sec, num_samples, endpoint=False)

    # Distinct frequency profiles per cortical region (Hz)
    channel_frequencies = {
        "AF3": (10.0, 22.0),  # Frontal: Alpha + Beta
        "T7":  (8.5,  18.0),  # Left Temporal
        "Pz":  (10.5, 14.0),  # Parietal: Strong Alpha
        "T8":  (9.0,  19.0),  # Right Temporal
        "AF4": (11.0, 24.0),  # Right Frontal
    }

    for idx, filename in enumerate(DATASET_FILENAMES, start=1):
        rng = np.random.default_rng(seed=500 + idx)
        filepath = os.path.join(output_dir, filename)

        signals = {}
        for ch_idx, channel in enumerate(EEG_CHANNELS):
            f_alpha, f_beta = channel_frequencies[channel]
            baseline_offset = 4200.0 + (ch_idx * 15.0)
            alpha_wave = 25.0 * np.sin(2 * np.pi * f_alpha * timestamps + idx)
            beta_wave = 10.0 * np.cos(2 * np.pi * f_beta * timestamps)
            gaussian_noise = rng.normal(0.0, 4.5, size=num_samples)

            signals[channel] = np.round(
                baseline_offset + alpha_wave + beta_wave + gaussian_noise, 4
            )

        with open(filepath, "w", encoding="utf-8") as file:
            file.write("AF3;T7;Pz;T8;AF4;Timestamp\n")
            for i in range(num_samples):
                row = (
                    f"{signals['AF3'][i]};"
                    f"{signals['T7'][i]};"
                    f"{signals['Pz'][i]};"
                    f"{signals['T8'][i]};"
                    f"{signals['AF4'][i]};"
                    f"{timestamps[i]:.5f}\n"
                )
                file.write(row)

    print(f"[CREATED] 7 oscilloscope playback files in './{output_dir}/' ({num_samples} samples each)")


if __name__ == "__main__":
    print("========================================================")
    print("   GENERATING SYNTHETIC EEG TEST SUITE")
    print("========================================================")
    generate_raw_filter_csv()
    generate_ml_and_eda_datasets()
    generate_oscilloscope_playback_datasets()
    print("========================================================")
    print("Done! You can now run: python eeg_ensemble_pipeline.py")