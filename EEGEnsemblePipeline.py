"""
================================================================================
EEG Signal Processing, Visualization, and Machine Learning Pipeline
================================================================================
Description:
    Unified framework for electroencephalography (EEG) data preprocessing,
    signal deduplication, exploratory statistical analysis, real-time/offline
    oscilloscope visualization, and ensemble classification (KNN, SVM, ANN).

Target Hardware/Channels:
    5-channel EEG configuration: AF3, T7, Pz, T8, AF4 (e.g., Emotiv Insight).
================================================================================
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning & Evaluation Metrics (Scikit-Learn)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, mean_squared_error

# GUI & Real-Time Signal Plotting Libraries (Optional import guard for headless environments)
try:
    from PyQt5 import QtWidgets, QtCore
    import pyqtgraph as pg
    from pyqtgraph.dockarea import DockArea, Dock
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False

# Suppress non-critical library deprecation/convergence warnings during execution
warnings.filterwarnings("ignore")

# ==============================================================================
# GLOBAL CONFIGURATION CONSTANTS
# ==============================================================================
EEG_CHANNELS = ["AF3", "T7", "Pz", "T8", "AF4"]

# Note: Keep 'DESEJO' if your raw CSV header uses Portuguese, or update to 'INTENT'
TARGET_COLUMN = "DESEJO"

AVAILABLE_DATASETS = {
    "1": "1_Dataset_CALIBRACAO_ESTIMULOVISUAL.csv",
    "2": "2_Dataset_CALIBRACAO_ESTIMULOVOCAL.csv",
    "3": "3_Dataset_CALIBRACAO_ESTIMULOMISTO.csv",
    "4": "4_Dataset_ACAO_PENSAMENTOPURO.csv",
    "5": "5_Dataset_ACAO_REFORCADO.csv",
    "6": "6_Dataset_SENTIMENTO_PENSAMENTOPURO.csv",
    "7": "7_Dataset_SENTIMENTO_REFORCADO.csv",
}


# ==============================================================================
# SHARED DATA PREPROCESSING UTILITY
# ==============================================================================
def load_and_preprocess_eeg_data(filepath: str) -> pd.DataFrame:
    """
    Loads an EEG dataset from a CSV file, drops missing values, and normalizes
    raw string-formatted sensor readings into scaled floating-point values.

    Args:
        filepath (str): Path to the input CSV dataset.

    Returns:
        pd.DataFrame: Cleaned DataFrame with normalized EEG channel amplitudes.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: '{filepath}'")

    # Read CSV and remove rows containing NaN/null values
    data = pd.read_csv(filepath)
    data = data.dropna()

    # Clean dot-separated formatting and scale raw sensor integers by 1e-8
    for channel in EEG_CHANNELS:
        if channel in data.columns:
            if data[channel].dtype == object:
                data[channel] = data[channel].str.replace(".", "", regex=False).astype(float)
            data[channel] = data[channel].astype(float) / 100_000_000.0

    return data


# ==============================================================================
# MODULE 1: RAW SIGNAL FILTERING & DEDUPLICATION
# ==============================================================================
def filter_and_deduplicate_signal(
    input_filename: str = "pre_filter.csv",
    output_filename: str = "filtered.csv"
) -> None:
    """
    Reads a single-column raw signal file using comma decimal separators,
    converts entries to standard floating-point format, removes duplicate
    consecutive samples, and exports the unique signal values to a new CSV.

    Args:
        input_filename (str): Source filename containing raw signal readings.
        output_filename (str): Destination filename for deduplicated values.
    """
    if not input_filename.endswith(".csv"):
        input_filename += ".csv"

    if not os.path.exists(input_filename):
        print(f"[ERROR] Input file '{input_filename}' not found in working directory.")
        return

    raw_samples = []

    # Parse raw lines, skipping the header row (index 0)
    with open(input_filename, "r", encoding="utf-8") as file:
        lines = file.readlines()
        lines.pop(0)  # Discard column header

        for line in lines:
            cleaned_line = line.strip()
            if cleaned_line:
                # Convert European comma decimal separator to standard dot notation
                raw_samples.append(float(cleaned_line.replace(",", ".")))

    signal_array = np.array(raw_samples)
    if signal_array.size > 0:
        print(f"[INFO] First valid sample read: {signal_array[0]}")

    # Extract unique signal values while preserving order of appearance
    unique_samples = pd.unique(signal_array)

    # Write deduplicated samples back to disk
    with open(output_filename, "w+", encoding="utf-8") as out_file:
        for sample in unique_samples:
            out_file.write(f"{sample}\n")

    print(f"[SUCCESS] Filtered signal saved to '{output_filename}' ({len(unique_samples)} unique samples).")


# ==============================================================================
# MODULE 2: EXPLORATORY DATA ANALYSIS (EDA) & DESCRIPTIVE STATISTICS
# ==============================================================================
def run_exploratory_data_analysis(filepath: str) -> None:
    """
    Performs exploratory visual and statistical analysis on the EEG dataset:
    1. Generates a pairwise scatter/density matrix colored by target class.
    2. Computes descriptive statistics (mean, std, min, max) per EEG channel.

    Args:
        filepath (str): Path to the EEG CSV dataset.
    """
    print(f"\n[INFO] Loading dataset for Exploratory Data Analysis: {filepath}")
    data = load_and_preprocess_eeg_data(filepath)

    # Compute and display summary statistics across all EEG sensors
    channel_data = data[EEG_CHANNELS]
    summary_stats = channel_data.agg(["mean", "std", "min", "max"])
    print("\n--- Descriptive Statistics per EEG Channel ---")
    print(summary_stats)

    # Generate pairwise distribution plot separated by target class
    if TARGET_COLUMN in data.columns:
        unique_classes = data[TARGET_COLUMN].unique()
        print(f"\n[INFO] Detected target classes in '{TARGET_COLUMN}': {unique_classes}")
        print("[INFO] Rendering Seaborn Pairplot (close plot window to continue)...")

        sns.pairplot(
            data,
            hue=TARGET_COLUMN,
            vars=EEG_CHANNELS,
            plot_kws={"alpha": 0.5},
            palette={0: "red", 1: "blue"}
        )
        plt.suptitle("EEG Channel Pairwise Distributions by Target Class", y=1.02)
        plt.show()
    else:
        print(f"[WARNING] Target column '{TARGET_COLUMN}' not found. Skipping class-colored pairplot.")


# ==============================================================================
# MODULE 3: AI COMMITTEE (HARD-VOTING ENSEMBLE CLASSIFIER)
# ==============================================================================
def train_and_evaluate_ai_committee(filepath: str) -> None:
    """
    Trains three distinct supervised classifiers—K-Nearest Neighbors (KNN),
    Support Vector Machine (SVM), and Artificial Neural Network (ANN/MLP)—
    and combines them into a Hard-Voting Ensemble (AI Committee).
    Evaluates individual and ensemble models using Confusion Matrix, Accuracy,
    and Root Mean Squared Error (RMSE).

    Args:
        filepath (str): Path to the EEG CSV dataset.
    """
    print(f"\n[INFO] Loading dataset for AI Committee Training: {filepath}")
    data = load_and_preprocess_eeg_data(filepath)

    # Separate feature matrix (X) and target labels (y)
    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]

    # Split dataset into 70% training and 30% testing subsets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    # Initialize base classifiers
    knn_model = KNeighborsClassifier()
    svm_model = SVC()
    ann_model = MLPClassifier(max_iter=500, random_state=42)

    # Train base classifiers independently
    print("[INFO] Training individual base classifiers (KNN, SVM, ANN)...")
    knn_model.fit(X_train, y_train)
    svm_model.fit(X_train, y_train)
    ann_model.fit(X_train, y_train)

    # Construct and train the Hard-Voting Ensemble Committee
    print("[INFO] Training Hard-Voting AI Committee...")
    voting_committee = VotingClassifier(
        estimators=[("knn", knn_model), ("svm", svm_model), ("ann", ann_model)],
        voting="hard"
    )
    voting_committee.fit(X_train, y_train)

    # Generate test-set predictions for all models
    models = {
        "AI Committee (Hard Voting)": voting_committee,
        "K-Nearest Neighbors (KNN)": knn_model,
        "Support Vector Machine (SVM)": svm_model,
        "Artificial Neural Network (ANN)": ann_model,
    }

    y_pred_voting = voting_committee.predict(X_test)

    # Print evaluation metrics for each classifier
    print("\n================ MODEL EVALUATION REPORT ================")
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        conf_mat = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print(f"\n--- {model_name} ---")
        print("Confusion Matrix:")
        print(conf_mat)
        print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print(f"RMSE:     {rmse:.4f}")

    # Plot histogram comparing AI Committee predictions against ground-truth labels
    plt.figure(figsize=(8, 5))
    plt.hist(y_pred_voting, bins=10, alpha=0.5, label="AI Committee Predictions")
    plt.hist(y_test, bins=10, alpha=0.5, label="Ground Truth Labels")
    plt.legend(loc="upper right")
    plt.title("AI Committee Predictions vs. Ground Truth Distribution")
    plt.xlabel("Target Class")
    plt.ylabel("Frequency")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.show()


# ==============================================================================
# MODULE 4: MONTE CARLO CROSS-VALIDATION ACCURACY HISTOGRAMS
# ==============================================================================
def evaluate_monte_carlo_accuracy_distribution(filepath: str, iterations: int = 10) -> None:
    """
    Executes repeated random sub-sampling validation (Monte Carlo cross-validation)
    across N iterations to measure stability and plot accuracy distributions
    for KNN, SVM, and ANN classifiers.

    Args:
        filepath (str): Path to the EEG CSV dataset.
        iterations (int): Number of randomized train/test splits to evaluate.
    """
    print(f"\n[INFO] Running {iterations}-iteration Monte Carlo validation on: {filepath}")
    data = load_and_preprocess_eeg_data(filepath)

    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]

    scores_knn = []
    scores_svm = []
    scores_ann = []

    for i in range(iterations):
        # Perform a fresh randomized 70/30 split on each iteration
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)

        # Evaluate KNN
        knn_model = KNeighborsClassifier()
        knn_model.fit(X_train, y_train)
        scores_knn.append(knn_model.score(X_test, y_test))

        # Evaluate SVM
        svm_model = SVC()
        svm_model.fit(X_train, y_train)
        scores_svm.append(svm_model.score(X_test, y_test))

        # Evaluate ANN (MLP)
        ann_model = MLPClassifier(max_iter=500)
        ann_model.fit(X_train, y_train)
        scores_ann.append(ann_model.score(X_test, y_test))

    # Plot individual accuracy distribution histograms with KDE curves
    model_results = [
        ("KNN Accuracy Distribution", scores_knn, "steelblue"),
        ("SVM Accuracy Distribution", scores_svm, "darkorange"),
        ("ANN Accuracy Distribution", scores_ann, "seagreen"),
    ]

    for title, scores, color in model_results:
        plt.figure(figsize=(7, 4))
        sns.histplot(scores, kde=True, color=color, bins=8)
        plt.xlabel("Classification Accuracy")
        plt.ylabel("Frequency")
        plt.title(title)
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        plt.show()

    # Print summary mean and standard deviation across all runs
    print("\n--- Multi-Run Classification Accuracy Summary ---")
    print(f"KNN Mean Accuracy: {np.mean(scores_knn) * 100:.2f}% | Std Dev: {np.std(scores_knn) * 100:.2f}%")
    print(f"SVM Mean Accuracy: {np.mean(scores_svm) * 100:.2f}% | Std Dev: {np.std(scores_svm) * 100:.2f}%")
    print(f"ANN Mean Accuracy: {np.mean(scores_ann) * 100:.2f}% | Std Dev: {np.std(scores_ann) * 100:.2f}%")


# ==============================================================================
# MODULE 5: REAL-TIME / OFFLINE PYQTGRAPH MULTI-CHANNEL EEG OSCILLOSCOPE
# ==============================================================================
if PYQT_AVAILABLE:
    class EEGInsightWindow(QtWidgets.QMainWindow):
        """
        PyQt5 + PyQtGraph multi-channel EEG oscilloscope window.
        Displays time-series waveforms across docked plots for AF3, T7, Pz, T8,
        and AF4 sensors, supporting both real-time streaming and offline CSV playback.
        """

        def __init__(
            self,
            mode: int,
            filename: str,
            save_enabled: bool,
            start_flag: bool,
            channel_buffers: dict,
            plot_mode: int,
            window_range: int,
            sensors: list,
            timestamps: list,
            *args,
            **kwargs
        ):
            # Reuse existing QApplication instance if present, otherwise create one
            self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            super().__init__(*args, **kwargs)

            self.sample_count = 0
            self.delimiter = ";"
            self.filename = filename
            self.mode = mode                  # 1 = Live Stream, 2 = Offline File Playback
            self.save_enabled = save_enabled
            self.start_flag = start_flag
            self.channel = channel_buffers
            self.plot_mode = plot_mode        # 1 = Scaled microvolts (* 0.512), 2 = Raw values
            self.window_range = window_range  # Number of visible samples per frame
            self.sensors = sensors
            self.timestamps = timestamps
            self.fft_magnitude = {sensor: [] for sensor in self.sensors}

            # Configure dockable layout container
            self.dock_area = DockArea()
            self.docks = {}
            self.curves = {}

            for sensor_name in self.sensors:
                dock_key = f"dock_{sensor_name}"
                self.docks[dock_key] = Dock(sensor_name)
                self.dock_area.addDock(self.docks[dock_key], "bottom")

            # Distinct color pens for each EEG electrode channel
            self.pens = {
                "AF3": pg.mkPen(color=(255, 0, 0), width=1.5),    # Red
                "T7":  pg.mkPen(color=(0, 0, 255), width=1.5),    # Blue
                "Pz":  pg.mkPen(color=(0, 128, 0), width=1.5),    # Green
                "T8":  pg.mkPen(color=(128, 0, 128), width=1.5),  # Purple
                "AF4": pg.mkPen(color=(255, 125, 0), width=1.5),  # Orange
            }

            self.plot_widgets = {sensor: pg.PlotWidget() for sensor in self.sensors}

            # If offline playback mode is selected, load data from CSV file
            if self.mode == 2:
                self.read_file()

            # Initialize plot widgets, grids, Y-axis ranges, and attach to docks
            for sensor_name in self.sensors:
                widget = self.plot_widgets[sensor_name]
                self.curves[sensor_name] = widget.plot(
                    x=self.timestamps,
                    y=self.channel[sensor_name],
                    pen=self.pens.get(sensor_name, pg.mkPen("k"))
                )
                widget.plotItem.showGrid(x=True, y=True)
                widget.setBackground("w")
                widget.setMouseEnabled(x=False, y=False)
                self.docks[f"dock_{sensor_name}"].addWidget(widget)

                if self.mode == 2 and len(self.channel[sensor_name]) > 0:
                    if self.plot_mode == 1:
                        widget.setYRange(2000, 2400, padding=0.2)
                    elif self.plot_mode == 2:
                        widget.setYRange(
                            min(self.channel[sensor_name]),
                            max(self.channel[sensor_name]),
                            padding=0.2
                        )

            self.setCentralWidget(self.dock_area)
            self.resize(900, 900)
            self.setWindowTitle("EEG Real-Time / Offline Signal Monitor")
            self.start_refresh_timer()
            self.show()

        def start_refresh_timer(self) -> None:
            """Starts a high-frequency QTimer (8 ms interval ~125 Hz) to animate waveforms."""
            self.timer = QtCore.QTimer()
            self.timer.timeout.connect(self.update_graph)
            self.timer.start(8)

        def update_graph(self) -> None:
            """Updates each channel's plotted sliding window and advances the FIFO buffer."""
            for sensor_name in self.sensors:
                time_slice = self.timestamps[0:self.window_range]
                signal_slice = self.channel[sensor_name][0:self.window_range]

                if self.plot_mode == 1:
                    self.curves[sensor_name].setData(
                        time_slice, self.apply_adc_scaling(signal_slice)
                    )
                elif self.plot_mode == 2:
                    self.curves[sensor_name].setData(time_slice, signal_slice)

            # Slide buffer forward by popping the oldest sample when buffer exceeds window size
            if len(self.channel["AF3"]) > self.window_range or self.mode == 2:
                if len(self.channel["AF3"]) > 0:
                    for sensor_name in self.sensors:
                        self.channel[sensor_name].pop(0)
                    self.timestamps.pop(0)

        @staticmethod
        def apply_adc_scaling(samples: list) -> list:
            """Applies ADC resolution scaling factor (0.512 uV/LSB) to raw sensor counts."""
            return [sample * 0.512 for sample in samples]

        def compute_fft(self) -> None:
            """Computes normalized Fast Fourier Transform (FFT) magnitude spectra per sensor."""
            num_samples = len(self.channel["AF3"])
            if num_samples == 0:
                return

            for sensor_name in self.sensors:
                signal_vec = np.array(self.channel[sensor_name], dtype=np.double)
                fft_normalized = np.fft.fft(signal_vec) / num_samples
                self.fft_magnitude[sensor_name].append(np.abs(fft_normalized))

        def read_file(self) -> None:
            """Reads semicolon-delimited EEG channel data and timestamps from 'datasets/'."""
            if not self.filename.endswith(".csv"):
                self.filename += ".csv"

            filepath = os.path.join("datasets", self.filename)
            if not os.path.exists(filepath):
                print(f"[ERROR] Playback file '{filepath}' not found.")
                return

            with open(filepath, "r", encoding="utf-8") as file:
                lines = file.readlines()
                lines.pop(0)  # Skip header row

                for line in lines:
                    parts = line.strip().split(self.delimiter)
                    if len(parts) >= 6:
                        self.sample_count += 1
                        self.channel["AF3"].append(float(parts[0]))
                        self.channel["T7"].append(float(parts[1]))
                        self.channel["Pz"].append(float(parts[2]))
                        self.channel["T8"].append(float(parts[3]))
                        self.channel["AF4"].append(float(parts[4]))
                        self.timestamps.append(float(parts[5]))

        def execute_gui(self) -> None:
            """Enters the Qt main event loop."""
            self.app.exec_()

        def close_gui(self) -> None:
            """Closes all active PyQt windows."""
            self.app.closeAllWindows()


def launch_eeg_visualizer(filename: str = "1_Dataset_CALIBRACAO_ESTIMULOVISUAL.csv") -> None:
    """Initializes and launches the PyQtGraph EEG monitor in offline playback mode."""
    if not PYQT_AVAILABLE:
        print("[ERROR] PyQt5 and/or pyqtgraph are not installed in this environment.")
        return

    empty_buffers = {sensor: [] for sensor in EEG_CHANNELS}
    window = EEGInsightWindow(
        mode=2,
        filename=filename,
        save_enabled=False,
        start_flag=True,
        channel_buffers=empty_buffers,
        plot_mode=2,
        window_range=250,
        sensors=EEG_CHANNELS,
        timestamps=[]
    )
    window.execute_gui()


# ==============================================================================
# INTERACTIVE PIPELINE EXECUTION MENU
# ==============================================================================
def select_dataset_prompt(default_key: str = "1") -> str:
    """Helper CLI prompt to select one of the configured EEG datasets."""
    print("\nAvailable EEG Datasets:")
    for key, name in AVAILABLE_DATASETS.items():
        print(f"  [{key}] {name}")
    choice = input(f"Select dataset number (default={default_key}): ").strip()
    return AVAILABLE_DATASETS.get(choice, AVAILABLE_DATASETS[default_key])


if __name__ == "__main__":
    while True:
        print("\n========================================================")
        print("   EEG SIGNAL ANALYSIS & AI CLASSIFICATION SUITE")
        print("========================================================")
        print("  1. Signal Filtering & Deduplication (CSV Cleaner)")
        print("  2. Exploratory Data Analysis (Pairplot & Statistics)")
        print("  3. AI Committee Training & Evaluation (KNN + SVM + ANN)")
        print("  4. Monte Carlo Accuracy Distribution (10-Run Histograms)")
        print("  5. Real-Time / Offline EEG Oscilloscope (PyQtGraph GUI)")
        print("  0. Exit")
        print("========================================================")

        option = input("Select a module to execute: ").strip()

        try:
            if option == "1":
                in_file = input("Enter raw input CSV filename (default='pre_filter.csv'): ").strip() or "pre_filter.csv"
                out_file = input("Enter output CSV filename (default='filtered.csv'): ").strip() or "filtered.csv"
                filter_and_deduplicate_signal(in_file, out_file)

            elif option == "2":
                dataset = select_dataset_prompt(default_key="1")
                run_exploratory_data_analysis(dataset)

            elif option == "3":
                dataset = select_dataset_prompt(default_key="4")
                train_and_evaluate_ai_committee(dataset)

            elif option == "4":
                dataset = select_dataset_prompt(default_key="1")
                evaluate_monte_carlo_accuracy_distribution(dataset, iterations=10)

            elif option == "5":
                dataset = select_dataset_prompt(default_key="1")
                launch_eeg_visualizer(dataset)

            elif option == "0":
                print("Exiting EEG Pipeline. Goodbye!")
                break

            else:
                print("[WARNING] Invalid option. Please choose a number between 0 and 5.")

        except Exception as exc:
            print(f"\n[EXECUTION ERROR] {exc}")