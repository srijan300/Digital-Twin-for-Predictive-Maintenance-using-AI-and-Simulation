import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Digital Twin for Predictive Maintenance",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS (DARK THEME & MODERN AESTHETICS) ---
st.markdown(
    """
<style>
    .reportview-container { background: #0d1117; }
    .main { background-color: #0b0f19; color: #e6edf3; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .status-box {
        padding: 12px 16px;
        border-radius: 8px;
        font-size: 15px;
        margin-top: 10px;
    }
    .box-healthy {
        background: rgba(63, 185, 80, 0.15);
        border: 1px solid #3fb950;
        color: #7ee787;
    }
    .box-degrading {
        background: rgba(210, 153, 34, 0.15);
        border: 1px solid #d29922;
        color: #f2cc60;
    }
    .box-critical {
        background: rgba(248, 81, 73, 0.15);
        border: 1px solid #f85149;
        color: #ff7b72;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_json(path: str) -> dict | None:
    """Load JSON metrics file if present."""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv(path: str) -> pd.DataFrame | None:
    """Load CSV file if it contains real tabular data (not a Git LFS pointer)."""
    if not os.path.exists(path) or os.path.getsize(path) < 512:
        return None
    return pd.read_csv(path)


@st.cache_resource
def load_rf_artifacts():
    """Load trained Random Forest model and scaler for live custom CSV inference."""
    model_path = "models/rf_rul_model.joblib"
    scaler_path = "models/engine_scaler.joblib"
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            return joblib.load(model_path), joblib.load(scaler_path)
        except Exception:
            return None, None
    return None, None


# --- SIMULATION DATA GENERATORS (FALLBACK) ---
def generate_engine_rul_data() -> np.ndarray:
    """Generate synthetic engine RUL trajectories when real datasets are absent."""
    rng = np.random.default_rng(42)
    cycles = []
    for start_rul in [180, 260, 180, 185]:
        drop = np.linspace(start_rul, 10, int(start_rul))
        cycles.extend(drop + rng.normal(0, 5, len(drop)))
    return np.array(cycles)


def generate_bearing_mse_data() -> np.ndarray:
    """Generate synthetic bearing MSE trajectories when real datasets are absent."""
    rng = np.random.default_rng(42)
    mse_stream = []
    mse_stream.extend(rng.normal(3, 1.2, 70))
    mse_stream.extend(np.linspace(3, 50, 45) + rng.normal(0, 4, 45))
    mse_stream.append(115.0)
    mse_stream.extend(rng.normal(3, 1.0, 50))
    mse_stream.extend(np.linspace(3, 45, 60) + rng.normal(0, 3, 60))
    mse_stream.append(95.0)
    mse_stream.extend(rng.normal(3, 1.0, 40))
    mse_stream.extend(np.linspace(3, 35, 50) + rng.normal(0, 3, 50))
    return np.array(mse_stream)


def classify_rul_status(rul: float) -> tuple[str, str, str]:
    """Map predicted RUL value to health label, CSS class, and operator message."""
    if rul > 100:
        return "🟢 Healthy", "box-healthy", "✅ Machine remains in Healthy Condition."
    if rul > 40:
        return "🟡 Degrading", "box-degrading", "⚠️ Engine component wear detected. Plan service."
    return "🔴 Critical", "box-critical", "🚨 Critical failure imminent! Immediate maintenance required."


def classify_mse_status(mse: float) -> tuple[str, str, str]:
    """Map reconstruction MSE index to health label, CSS class, and operator message."""
    if mse < 12.0:
        return "🟢 Healthy", "box-healthy", "✅ Bearing operating within nominal vibration limits."
    if mse < 30.0:
        return "🟡 Degrading", "box-degrading", "⚠️ Bearing is Deteriorating. Monitor closely."
    return "🔴 Critical", "box-critical", "🚨 High vibration anomaly detected! Risk of bearing seizure."


# --- SIDEBAR CONFIGURATION ---
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
st.sidebar.title("Digital Twin Control Panel")
st.sidebar.markdown("---")

monitoring_mode = st.sidebar.selectbox(
    "Select Asset / Monitoring Mode",
    ["RUL Prediction - Engine Monitoring", "Anomaly Detection - Bearing Monitoring"],
)

data_source = st.sidebar.radio(
    "Telemetry Data Source",
    ["Real Dataset (Trained Models)", "Upload Custom CSV", "Built-in Simulation Stream"],
)

st.sidebar.markdown("---")

engine_metrics = load_json("models/engine_metrics.json")
bearing_metrics = load_json("models/bearing_metrics.json")

# --- MODE 1: ENGINE RUL PREDICTION ---
if monitoring_mode == "RUL Prediction - Engine Monitoring":
    st.subheader("🚀 RUL Prediction - Engine Monitoring ✈")

    data = None
    true_rul = None
    source_caption = "Built-in Synthetic Simulation"
    asset_label = "Jet Engine #001 (Simulated)"
    model_arch_label = "Synthetic Trajectory"

    if data_source == "Real Dataset (Trained Models)":
        subset = st.sidebar.selectbox("NASA C-MAPSS Subset", ["FD001", "FD003"])
        model_choice = st.sidebar.selectbox("Prognostic Model", ["LSTM", "Random Forest"])
        csv_path = f"dataset/Test/test_{subset}_preprocessed.csv"
        df = load_csv(csv_path)

        if df is not None:
            unit_ids = sorted(df["unit_id"].unique().tolist())
            selected_unit = st.sidebar.selectbox(
                "Select Engine Unit",
                ["All Fleet (First 8 Engines)"] + [f"Engine #{u}" for u in unit_ids],
            )
            if selected_unit == "All Fleet (First 8 Engines)":
                view_df = df[df["unit_id"].isin(unit_ids[:8])].reset_index(drop=True)
                asset_label = f"NASA C-MAPSS {subset} (Units 1–8)"
            else:
                uid = int(selected_unit.replace("Engine #", ""))
                view_df = df[df["unit_id"] == uid].reset_index(drop=True)
                asset_label = f"NASA C-MAPSS {subset} — {selected_unit}"

            pred_col = "LSTM_Predicted_RUL" if model_choice == "LSTM" else "RF_Predicted_RUL"
            data = view_df[pred_col].values
            if "True_RUL" in view_df.columns:
                true_rul = view_df["True_RUL"].values
            source_caption = f"Real Dataset: `{csv_path}` ({len(view_df)} cycles)"
            model_arch_label = (
                "2x LSTM (64 units) + Dense"
                if model_choice == "LSTM"
                else "Random Forest (100 trees, depth 15)"
            )
        else:
            st.warning(f"Real dataset `{csv_path}` not found. Falling back to built-in simulation.")

    elif data_source == "Upload Custom CSV":
        uploaded_file = st.sidebar.file_uploader("Upload Engine Telemetry CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                rf_model, scaler = load_rf_artifacts()
                if "RF_Predicted_RUL" in df.columns:
                    data = df["RF_Predicted_RUL"].values
                    model_arch_label = "Precomputed RF Prediction"
                elif "RUL" in df.columns:
                    data = df["RUL"].values
                    model_arch_label = "Uploaded RUL Column"
                elif (
                    rf_model is not None
                    and engine_metrics is not None
                    and all(c in df.columns for c in engine_metrics["feature_cols"])
                ):
                    feat_cols = engine_metrics["feature_cols"]
                    X_in = df[feat_cols].values
                    if df[feat_cols].max().max() > 1.5:
                        X_in = scaler.transform(df[feat_cols])
                    data = rf_model.predict(X_in)
                    model_arch_label = "Live Random Forest Inference"
                else:
                    data = df.iloc[:, -1].values
                    model_arch_label = "Uploaded Last Column"
                source_caption = f"Uploaded CSV: `{uploaded_file.name}` ({len(df)} rows)"
                asset_label = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

    if data is None:
        data = generate_engine_rul_data()

    total_len = len(data)
    default_step = min(max(10, total_len // 2), total_len)
    step_val = st.sidebar.slider("Simulation Step (Telemetry Ingestion)", 1, total_len, default_step)

    current_rul = float(data[step_val - 1])
    status_label, status_class, status_msg = classify_rul_status(current_rul)

    col_plot, col_metric = st.columns([3, 1])

    with col_metric:
        st.markdown(f"### Current Condition: {status_label}")
        st.markdown("**Predicted RUL**")
        st.markdown(f"# **{current_rul:.2f}** cycles")

        if true_rul is not None:
            st.caption(f"Ground-Truth RUL at step {step_val}: **{float(true_rul[step_val - 1]):.2f} cycles**")

        st.markdown(
            f'<div class="status-box {status_class}">{status_msg}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**Asset Details:**")
        st.markdown(f"- **Asset:** {asset_label}")
        st.markdown(f"- **Model:** {model_arch_label}")
        if engine_metrics:
            m_key = "lstm" if "LSTM" in model_arch_label else "random_forest"
            bench = engine_metrics["fd001_last_cycle"][m_key]
            st.markdown(f"- **FD001 Test RMSE:** {bench['rmse']:.2f} cycles")
            st.markdown(f"- **FD001 Test MAE:** {bench['mae']:.2f} cycles")
            st.markdown(f"- **FD001 Test R²:** {bench['r2']:.2f}")

        report_dict = {"Step": list(range(1, step_val + 1)), "Predicted_RUL": data[:step_val]}
        if true_rul is not None:
            report_dict["True_RUL"] = true_rul[:step_val]
        csv_report = pd.DataFrame(report_dict).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Telemetry Report",
            data=csv_report,
            file_name="engine_health_report.csv",
            mime="text/csv",
        )

    with col_plot:
        st.caption(source_caption)
        fig_global = go.Figure()
        fig_global.add_trace(
            go.Scatter(
                x=list(range(1, total_len + 1)),
                y=data,
                mode="lines",
                name="Predicted RUL",
                line=dict(color="#00e5ff", width=1.8),
            )
        )
        if true_rul is not None:
            fig_global.add_trace(
                go.Scatter(
                    x=list(range(1, total_len + 1)),
                    y=true_rul,
                    mode="lines",
                    name="True RUL",
                    line=dict(color="#3fb950", width=1.2, dash="dot"),
                )
            )
        fig_global.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font=dict(color="#8b949e"),
            margin=dict(l=20, r=20, t=20, b=20),
            height=260,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis=dict(showgrid=True, gridcolor="#21262d"),
            yaxis=dict(showgrid=True, gridcolor="#21262d", title="RUL (Cycles)"),
        )
        st.plotly_chart(fig_global, width="stretch")

        fig_local = go.Figure()
        sub_steps = list(range(1, step_val + 1))
        fig_local.add_trace(
            go.Scatter(
                x=sub_steps,
                y=data[:step_val],
                mode="lines",
                name="Predicted RUL (Live)",
                line=dict(color="#7986cb", width=2),
            )
        )
        if true_rul is not None:
            fig_local.add_trace(
                go.Scatter(
                    x=sub_steps,
                    y=true_rul[:step_val],
                    mode="lines",
                    name="True RUL",
                    line=dict(color="#3fb950", width=1.5, dash="dot"),
                )
            )
        fig_local.add_hline(y=100, line_dash="dash", line_color="#d29922", annotation_text="Degrading (100)")
        fig_local.add_hline(y=40, line_dash="dash", line_color="#f85149", annotation_text="Critical (40)")
        fig_local.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font=dict(color="#8b949e"),
            margin=dict(l=20, r=20, t=20, b=20),
            height=260,
            legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="left", x=0),
            xaxis=dict(showgrid=True, gridcolor="#21262d", title="Operating Steps"),
            yaxis=dict(showgrid=True, gridcolor="#21262d", title="RUL (Cycles)"),
        )
        st.plotly_chart(fig_local, width="stretch")


# --- MODE 2: BEARING ANOMALY DETECTION ---
else:
    st.subheader("⚙ Anomaly Detection - Bearing Monitoring")

    data = None
    raw_mse_series = None
    source_caption = "Built-in Synthetic Simulation"
    asset_label = "Deep Groove Ball Bearing (Simulated)"

    if data_source == "Real Dataset (Trained Models)":
        bearing_choice = st.sidebar.selectbox(
            "Select XJTU-SY Bearing",
            [
                "Bearing 3_5 (Full Healthy -> Degrading -> Critical)",
                "Bearing 1_1 (Catastrophic Outer-Race Failure)",
            ],
        )
        csv_path = (
            "dataset/Test/test_XJTU_SY_preprocessed_1.csv"
            if bearing_choice.startswith("Bearing 3_5")
            else "dataset/Test/test_XJTU_SY_preprocessed.csv"
        )
        df = load_csv(csv_path)
        if df is not None:
            data = df["mse"].values
            if "raw_mse" in df.columns:
                raw_mse_series = df["raw_mse"].values
            asset_label = f"XJTU-SY {bearing_choice.split(' (')[0]}"
            source_caption = f"Real Dataset: `{csv_path}` ({len(df)} vibration snapshots @ 25.6 kHz)"
        else:
            st.warning(f"Real dataset `{csv_path}` not found. Falling back to built-in simulation.")

    elif data_source == "Upload Custom CSV":
        uploaded_file = st.sidebar.file_uploader("Upload Bearing Vibration CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                data = df["mse"].values if "mse" in df.columns else df.iloc[:, -1].values
                if "raw_mse" in df.columns:
                    raw_mse_series = df["raw_mse"].values
                source_caption = f"Uploaded CSV: `{uploaded_file.name}` ({len(df)} rows)"
                asset_label = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

    if data is None:
        data = generate_bearing_mse_data()

    total_len = len(data)
    default_step = min(max(10, int(total_len * 0.75)), total_len)
    step_val = st.sidebar.slider("Simulation Step (Telemetry Ingestion)", 1, total_len, default_step)

    current_mse = float(data[step_val - 1])
    status_label, status_class, status_msg = classify_mse_status(current_mse)

    col_plot, col_metric = st.columns([3, 1])

    with col_metric:
        st.markdown(f"### Current Condition: {status_label}")
        st.markdown("**Anomaly Index (Normalized MSE)**")
        st.markdown(f"# **{current_mse:.4f}**")

        if raw_mse_series is not None:
            st.caption(f"Raw Autoencoder MSE: **{float(raw_mse_series[step_val - 1]):.5f}**")

        st.markdown(
            f'<div class="status-box {status_class}">{status_msg}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**Bearing Diagnostic Info:**")
        st.markdown(f"- **Asset:** {asset_label}")
        st.markdown("- **Sampling Rate:** 25.6 kHz (32,768 samples/step)")
        st.markdown("- **Model:** Deep Autoencoder (32→16→8→16→32)")
        st.markdown("- **Degrading / Critical:** 12.0 / 30.0")
        if bearing_metrics:
            st.markdown(
                f"- **Healthy Baseline Raw MSE:** {bearing_metrics['healthy_reconstruction_mse']:.4f}"
            )

        report_dict = {
            "Step": list(range(1, step_val + 1)),
            "Normalized_MSE": data[:step_val],
        }
        if raw_mse_series is not None:
            report_dict["Raw_Autoencoder_MSE"] = raw_mse_series[:step_val]
        csv_report = pd.DataFrame(report_dict).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Anomaly Report",
            data=csv_report,
            file_name="bearing_anomaly_report.csv",
            mime="text/csv",
        )

    with col_plot:
        st.caption(source_caption)
        fig_global = go.Figure()
        fig_global.add_trace(
            go.Scatter(
                x=list(range(1, total_len + 1)),
                y=data,
                mode="lines",
                name="Vibration Anomaly Index (MSE)",
                line=dict(color="#7986cb", width=1.8),
            )
        )
        fig_global.add_hline(y=12.0, line_dash="dash", line_color="#d29922", annotation_text="Degrading (12)")
        fig_global.add_hline(y=30.0, line_dash="dash", line_color="#f85149", annotation_text="Critical (30)")
        fig_global.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font=dict(color="#8b949e"),
            margin=dict(l=20, r=20, t=20, b=20),
            height=260,
            xaxis=dict(showgrid=True, gridcolor="#21262d"),
            yaxis=dict(showgrid=True, gridcolor="#21262d", title="Anomaly MSE"),
        )
        st.plotly_chart(fig_global, width="stretch")

        fig_local = go.Figure()
        sub_steps = list(range(1, step_val + 1))
        fig_local.add_trace(
            go.Scatter(
                x=sub_steps,
                y=data[:step_val],
                mode="lines",
                name="Normalized MSE (Live)",
                line=dict(color="#7986cb", width=2),
            )
        )
        fig_local.add_hline(y=12.0, line_dash="dash", line_color="#d29922")
        fig_local.add_hline(y=30.0, line_dash="dash", line_color="#f85149")
        fig_local.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font=dict(color="#8b949e"),
            margin=dict(l=20, r=20, t=20, b=20),
            height=260,
            legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="left", x=0),
            xaxis=dict(showgrid=True, gridcolor="#21262d", title="Operating Steps"),
            yaxis=dict(showgrid=True, gridcolor="#21262d", title="Anomaly MSE"),
        )
        st.plotly_chart(fig_local, width="stretch")


# --- FOOTER: DATA SOURCES & PROVENANCE ---
st.sidebar.markdown("---")
with st.sidebar.expander("📚 Real Data Sources"):
    st.markdown(
        "- **NASA C-MAPSS:** [GitHub Mirror](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData)\n"
        "- **XJTU-SY Bearings:** [Mendeley Data](https://data.mendeley.com/datasets/mpn45f4gxc/1) | [Official Repo](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets)"
    )
