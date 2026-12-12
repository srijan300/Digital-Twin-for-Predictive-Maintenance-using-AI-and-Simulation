# 🏭 Digital Twin for Condition Monitoring & Predictive Maintenance of Industrial Machines

[![Live Demo](https://img.shields.io/badge/Streamlit%20Cloud-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://digital-twin-for-predictive-maintenance-using-ai-and-simulatio.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> 🌐 **Live Interactive App:** [https://digital-twin-for-predictive-maintenance-using-ai-and-simulatio.streamlit.app/](https://digital-twin-for-predictive-maintenance-using-ai-and-simulatio.streamlit.app/)

An end-to-end **Industrial Digital Twin and Predictive Maintenance (PdM)** platform combining real industrial telemetry, statistical & spectral signal processing, hybrid machine learning (**Random Forest, LSTM, and Deep Autoencoders**), and an interactive **Streamlit** monitoring cockpit.

The system mirrors high-value industrial machinery—**turbofan jet engines** and **high-speed rolling element bearings**—to predict **Remaining Useful Life (RUL)**, detect **unsupervised vibration anomalies**, classify asset health states, and export diagnostic maintenance reports.

---

## 📌 Project Highlights

- **End-to-End Reproducible Pipeline:** Includes automated dataset fetching (`src/download_data.py`), preprocessing & model training (`src/train_engine_rul.py`, `src/train_bearing_anomaly.py`), interactive Jupyter notebooks (`src/base_code.ipynb`, `src/base_code1.ipynb`), and saved model artifacts (`models/`).
- **Dual Prognostic & Diagnostic AI Engine (Real Benchmark Results):**
  - **Engine RUL Prognostics (NASA C-MAPSS `FD001` last-cycle benchmark across 100 test engines):**
    - **LSTM Network (`2×64` units):** `RMSE = 25.16` cycles, `MAE = 17.60` cycles, `R² = 0.63`
    - **Random Forest (`100` trees, max depth `15`):** `RMSE = 26.71` cycles, `MAE = 19.99` cycles, `R² = 0.59`
  - **Bearing Anomaly Detection (XJTU-SY `25.6 kHz` vibration data):**
    - **Deep Autoencoder (`32 → 16 → 8 → 16 → 32`)** trained strictly on healthy baseline snapshots (`healthy baseline raw MSE = 0.0140`, `99th` percentile `= 0.0439`).
- **Time & Frequency Signal Engineering:** Extracts **32 vibration features** (`16` horizontal + `16` vertical channels) including RMS, kurtosis, skewness, crest/impulse/shape/clearance factors, log-variance, FFT spectral energy, peak frequency, mean power, and spectral entropy.
- **Interactive Streamlit Cockpit:** Supports **Real Dataset (Trained Models)** playback with ground-truth `True_RUL` comparison, **Upload Custom CSV** (including live Random Forest inference on raw C-MAPSS sensor CSVs), and **Built-in Simulation Stream** fallback.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Datasets & Public Data Sources](#-datasets--public-data-sources)
- [Machine Learning & Deep Learning Models](#-machine-learning--deep-learning-models)
- [Dashboard Walkthrough & Visualizations](#-dashboard-walkthrough--visualizations)
- [Quickstart: Download, Train & Run Locally](#-quickstart-download-train--run-locally)
- [Repository Structure](#-repository-structure)

---

## 🔍 Project Overview

Unplanned industrial equipment failures cause costly downtime and safety risks, while fixed-interval preventative maintenance replaces components that still have useful life left.

This **Predictive Maintenance Digital Twin** addresses both problems:
1. Ingests multivariate operational telemetry (temperatures, pressures, rotor speeds) and high-frequency vibration signals (`25.6 kHz`).
2. Preprocesses and extracts physical & spectral health indicators.
3. Computes **Remaining Useful Life (RUL)** countdowns for turbofan engines and **Reconstruction Error (MSE)** anomaly scores for rolling bearings.
4. Classifies live asset health into **Healthy**, **Degrading**, or **Critical** states with downloadable telemetry reports.

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph Layer1["1. Physical Asset Datasets"]
        A1["Turbofan Aircraft Engines\n(NASA C-MAPSS FD001 & FD003)"]
        A2["Industrial Rolling Bearings\n(XJTU-SY bearing1.mat & bearing15.mat)"]
    end

    subgraph Layer2["2. Telemetry & Signal Processing"]
        B1["18 Active Features + MinMaxScaler\n(Cycle, Op Settings, Sensors)"]
        B2["32 Time & FFT Spectral Features\n(16 Horizontal + 16 Vertical @ 25.6 kHz)"]
        B3["30-Cycle Temporal Windowing\n(Rolling Sequences for LSTM)"]
    end

    subgraph Layer3["3. Dual AI Diagnostic & Prognostic Engine"]
        D1["Random Forest Regressor\nFD001 RMSE: 26.71 | R²: 0.59"]
        D2["2-Layer LSTM Network\nFD001 RMSE: 25.16 | R²: 0.63"]
        D3["Deep Autoencoder (32-16-8-16-32)\nHealthy Baseline Raw MSE: 0.0140"]
    end

    subgraph Layer4["4. Digital Twin Streamlit Cockpit"]
        E1["Global Lifecycle & Live Step Charts"]
        E2["Health State Classifier\n(Healthy | Degrading | Critical)"]
        E3["Live RF Inference on Uploaded CSVs\n& Exportable Diagnostic Reports"]
    end

    A1 --> B1 --> B3 --> D1 & D2
    A2 --> B2 --> D3
    D1 & D2 --> E1
    D3 --> E1
    E1 --> E2 --> E3
```

### Health-State Thresholds (Dashboard)

| Monitoring Mode | Healthy (🟢) | Degrading (🟡) | Critical (🔴) |
| :--- | :--- | :--- | :--- |
| **Engine RUL (`cycles`)** | `RUL > 100` | `40 < RUL <= 100` | `RUL <= 40` |
| **Bearing Anomaly (`Normalized MSE`)** | `MSE < 12.0` | `12.0 <= MSE < 30.0` | `MSE >= 30.0` |

---

## 📊 Datasets & Public Data Sources

All real data used in this repository can be fetched automatically via `src/download_data.py`:

### 1. NASA C-MAPSS (Turbofan Engine Degradation)
- **Public Mirror:** [hankroark/Turbofan-Engine-Degradation (CMAPSSData)](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData)
- **Subsets Used:** `FD001` (`20,631` training rows / `100` engines, `13,096` test rows / `100` engines) and `FD003` (`2` fault modes).
- **Features:** `3` operational settings + `21` engine sensors (`18` active non-constant features retained after filtering).
- **Target:** Remaining Useful Life (`RUL`) in operating flight cycles.

### 2. XJTU-SY Bearing Dataset (Accelerated Run-to-Failure)
- **Public Data Source:** [Mendeley Data — Bearing_Dataset_XJTU_Processed](https://data.mendeley.com/datasets/mpn45f4gxc/1) (from the official [WangBiaoXJTU/xjtu-sy-bearing-datasets](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) benchmark)
- **Files Used:** `bearing1.mat` (`123` snapshots, Bearing `1_1`) and `bearing15.mat` (`114` snapshots, Bearing `3_5`).
- **Telemetry:** Dual-channel vibration (horizontal & vertical) sampled at **25.6 kHz** (`32,768` samples per snapshot).
- **Extracted Features (32 total, 16 per channel):** RMS, Mean, Std, Log-Variance, Peak, Peak-to-Peak, Kurtosis, Skewness, Crest Factor, Impulse Factor, Shape Factor, Clearance Factor, Log FFT Energy, FFT Peak Frequency, Log FFT Mean Power, Spectral Entropy.

---

## 🤖 Machine Learning & Deep Learning Models

| Model | Architecture / Config | Dataset | Task | Observed Benchmark |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | `100` estimators, `max_depth=15` | NASA C-MAPSS `FD001` | Tabular RUL Regression | Last-cycle: **RMSE = 26.71**, **MAE = 19.99**, **R² = 0.59**<br>All-cycles: **RMSE = 41.41**, **MAE = 31.49**, **R² = 0.51** |
| **LSTM Network** | `2× LSTM (64)` + Dropout `0.2` + Dense `32 → 1` (`seq_len=30`) | NASA C-MAPSS `FD001` | Sequential RUL Forecasting | Last-cycle: **RMSE = 25.16**, **MAE = 17.60**, **R² = 0.63**<br>All-cycles: **RMSE = 38.86**, **MAE = 28.84**, **R² = 0.57** |
| **Deep Autoencoder** | Dense `32 → 16 → 8 → 16 → 32` (ReLU + linear output) | XJTU-SY (`bearing1.mat`, `bearing15.mat`) | Unsupervised Anomaly Detection | Healthy baseline raw **MSE = 0.0140** (`99th` pct = `0.0439`)<br>Bearing `3_5` max normalized MSE: `120.68`; Bearing `1_1` max raw MSE: `267.45` |

---

## 🖥 Dashboard Walkthrough & Visualizations

### 1. Turbofan Engine RUL Prognostics Dashboard
Monitors multi-engine or single-engine degradation trajectories, overlays **Predicted RUL** against **True RUL**, and highlights `Degrading (100)` and `Critical (40)` thresholds.

![RUL Prediction Dashboard](img/1.png)

### 2. Bearing Anomaly Detection Dashboard
Tracks the Autoencoder's normalized reconstruction error (`MSE`) and raw Autoencoder MSE across 25.6 kHz run-to-failure snapshots to detect incipient bearing deterioration before failure.

![Anomaly Detection Dashboard](img/2.png)

---

## 🚀 Quickstart: Download, Train & Run Locally

### 1. Install Dependencies
```powershell
# Core dashboard dependencies
pip install -r requirements.txt

# Additional packages needed only if re-running offline model training scripts
pip install tensorflow requests
```

### 2. Download Raw Public Datasets
```powershell
python src/download_data.py
```
This downloads NASA C-MAPSS (`FD001` & `FD003`) into `dataset/raw/cmapss/` and XJTU-SY (`bearing1.mat`, `bearing15.mat`) into `dataset/raw/xjtu_sy/`.

### 3. Preprocess Data & Train Models
```powershell
python src/train_engine_rul.py
python src/train_bearing_anomaly.py
```
This saves trained models/metrics in `models/` and processed CSVs in `dataset/preprocessed/` and `dataset/Test/`.

### 4. Launch the Streamlit Dashboard
```powershell
streamlit run app/DW_CM_streamlit_app.py
```
Open **`http://localhost:8501`** in your browser:
- **`Real Dataset (Trained Models)`** *(default)*: Explore real `FD001` / `FD003` engine predictions (`LSTM` vs `Random Forest`) and real `Bearing 3_5` / `Bearing 1_1` anomaly curves.
- **`Upload Custom CSV`**: Upload `dataset/Test/test_FD001.csv` for live Random Forest RUL inference, or upload any preprocessed `test_*.csv`.
- **`Built-in Simulation Stream`**: Synthetic fallback curves requiring no external files.

---

## 📁 Repository Structure

```plaintext
Digital-Twin-for-Predictive-Maintenance-using-AI-and-Simulation/
│
├── app/
│   └── DW_CM_streamlit_app.py               # Streamlit Digital Twin dashboard (real data + live RF inference)
│
├── src/
│   ├── download_data.py                     # Fetches NASA C-MAPSS & XJTU-SY raw datasets
│   ├── train_engine_rul.py                  # C-MAPSS preprocessing + Random Forest & LSTM training
│   ├── train_bearing_anomaly.py             # XJTU-SY 32-feature extraction + Deep Autoencoder training
│   ├── base_code.ipynb                      # Notebook: Bearing signal processing & Autoencoder
│   └── base_code1.ipynb                     # Notebook: Engine RUL preprocessing, RF & LSTM
│
├── models/
│   ├── rf_rul_model.joblib                  # Trained Random Forest RUL regressor
│   ├── lstm_rul_model.keras                 # Trained 2-layer LSTM RUL model
│   ├── engine_scaler.joblib                 # MinMaxScaler for C-MAPSS features
│   ├── engine_metrics.json                  # Observed C-MAPSS FD001 benchmark metrics
│   ├── bearing_autoencoder.keras            # Trained Deep Autoencoder (32-16-8-16-32)
│   ├── bearing_scaler.joblib                # MinMaxScaler for bearing baseline features
│   └── bearing_metrics.json                 # Observed XJTU-SY baseline & peak MSE metrics
│
├── dataset/
│   ├── raw/                                 # Downloaded NASA C-MAPSS (.txt) & XJTU-SY (.mat) files
│   ├── preprocessed/
│   │   ├── FD001_preprocessed.csv           # Scaled FD001 training data
│   │   └── XJTU_SY_preprocessed.csv         # Healthy bearing baseline feature dataset
│   └── Test/
│       ├── test_FD001.csv                   # Raw FD001 test sensor data (for live RF inference)
│       ├── test_FD001_preprocessed.csv      # FD001 test data + RF, LSTM & True_RUL
│       ├── test_FD003_preprocessed.csv      # FD003 test data + RF, LSTM & True_RUL
│       ├── test_XJTU_SY_preprocessed.csv    # Bearing 1_1 features + Autoencoder MSE
│       └── test_XJTU_SY_preprocessed_1.csv  # Bearing 3_5 features + Autoencoder MSE
│
├── img/
│   ├── 1.png                                # RUL Engine Monitoring preview
│   └── 2.png                                # Bearing Anomaly Detection preview
│
├── requirements.txt                         # Core dashboard & preprocessing Python packages
└── README.md                                # Project documentation
```
