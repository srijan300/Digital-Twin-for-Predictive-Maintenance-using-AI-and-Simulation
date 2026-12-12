"""Extract time/frequency vibration features from XJTU-SY bearings and train Deep Autoencoder."""

import json
import os
import joblib
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

SEED = 42
SAMPLING_RATE = 25600.0
np.random.seed(SEED)
tf.random.set_seed(SEED)


def extract_channel_features(sig: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute 16 time-domain and FFT frequency-domain features for a 1D vibration signal."""
    sig = np.asarray(sig, dtype=np.float64)
    abs_sig = np.abs(sig)
    rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
    mean_abs = float(np.mean(abs_sig) + 1e-12)
    peak = float(np.max(abs_sig))
    p2p = float(np.max(sig) - np.min(sig))

    fft_mag = np.abs(np.fft.rfft(sig))
    fft_power = (fft_mag ** 2) / len(sig)
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / SAMPLING_RATE)
    power_sum = float(np.sum(fft_power) + 1e-12)
    prob = fft_power / power_sum
    spectral_entropy = float(-np.sum(prob * np.log2(prob + 1e-12)))

    return {
        f"{prefix}_rms": rms,
        f"{prefix}_mean": float(np.mean(sig)),
        f"{prefix}_std": float(np.std(sig)),
        f"{prefix}_log_var": float(np.log1p(np.var(sig))),
        f"{prefix}_peak": peak,
        f"{prefix}_p2p": p2p,
        f"{prefix}_kurtosis": float(kurtosis(sig)),
        f"{prefix}_skewness": float(skew(sig)),
        f"{prefix}_crest_factor": peak / rms,
        f"{prefix}_impulse_factor": peak / mean_abs,
        f"{prefix}_shape_factor": rms / mean_abs,
        f"{prefix}_clearance_factor": peak / ((np.mean(np.sqrt(abs_sig)) ** 2) + 1e-12),
        f"{prefix}_log_fft_energy": float(np.log1p(power_sum)),
        f"{prefix}_fft_peak_freq": float(freqs[int(np.argmax(fft_power))]),
        f"{prefix}_log_fft_mean_power": float(np.log1p(np.mean(fft_power))),
        f"{prefix}_fft_entropy": spectral_entropy,
    }


def extract_bearing_features(mat_path: str, bearing_name: str) -> pd.DataFrame:
    """Convert raw (32768, 2, N) bearing vibration snapshots into a feature DataFrame."""
    mat = sio.loadmat(mat_path)
    rawnet = mat["rawnet"]  # shape: (32768, 2, n_snapshots)
    rows = []
    for step_idx in range(rawnet.shape[2]):
        horiz = rawnet[:, 0, step_idx]
        vert = rawnet[:, 1, step_idx]
        feat = {"bearing": bearing_name, "step": step_idx + 1}
        feat.update(extract_channel_features(horiz, "h"))
        feat.update(extract_channel_features(vert, "v"))
        rows.append(feat)
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs("dataset/preprocessed", exist_ok=True)
    os.makedirs("dataset/Test", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df_b1 = extract_bearing_features("dataset/raw/xjtu_sy/bearing1.mat", "Bearing1_1")
    df_b15 = extract_bearing_features("dataset/raw/xjtu_sy/bearing15.mat", "Bearing3_5")

    feature_cols = [c for c in df_b1.columns if c not in ("bearing", "step")]
    print(f"Extracted {len(feature_cols)} features per snapshot: B1={len(df_b1)} steps, B15={len(df_b15)} steps")

    # Train Autoencoder strictly on early healthy baseline of each operating condition
    b1_healthy_end = max(20, int(len(df_b1) * 0.35))
    b15_healthy_end = max(15, int(len(df_b15) * 0.20))

    scaler_b1 = MinMaxScaler()
    X_b1_healthy = scaler_b1.fit_transform(df_b1.iloc[:b1_healthy_end][feature_cols])
    X_b1 = scaler_b1.transform(df_b1[feature_cols])

    scaler_b15 = MinMaxScaler()
    X_b15_healthy = scaler_b15.fit_transform(df_b15.iloc[:b15_healthy_end][feature_cols])
    X_b15 = scaler_b15.transform(df_b15[feature_cols])

    X_healthy = np.vstack([X_b1_healthy, X_b15_healthy])
    healthy_end = b1_healthy_end
    scaler = scaler_b1

    # Symmetric Deep Autoencoder: 32 -> 16 -> 8 -> 16 -> 32
    input_dim = len(feature_cols)
    autoencoder = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(input_dim, activation="linear"),
    ])
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    autoencoder.fit(
        X_healthy,
        X_healthy,
        epochs=150,
        batch_size=8,
        shuffle=True,
        verbose=0,
    )

    def score_bearing(X_scaled: np.ndarray) -> np.ndarray:
        recon = autoencoder.predict(X_scaled, verbose=0)
        return np.mean((X_scaled - recon) ** 2, axis=1)

    raw_mse_healthy = score_bearing(X_healthy)
    raw_mse_b1 = score_bearing(X_b1)
    raw_mse_b15 = score_bearing(X_b15)

    # Scale raw MSE relative to healthy baseline mean so nominal baseline ~1.0 and anomalies spike clearly
    baseline_mean = float(np.mean(raw_mse_healthy)) + 1e-9
    threshold_99 = float(np.percentile(raw_mse_healthy, 99))

    df_b1_out = df_b1.copy()
    df_b1_out[feature_cols] = X_b1
    df_b1_out["raw_mse"] = raw_mse_b1
    df_b1_out["mse"] = raw_mse_b1 / baseline_mean

    df_b15_out = df_b15.copy()
    df_b15_out[feature_cols] = X_b15
    df_b15_out["raw_mse"] = raw_mse_b15
    df_b15_out["mse"] = raw_mse_b15 / baseline_mean

    # Save preprocessed training & test CSVs
    healthy_scaled_df = df_b1_out.iloc[:healthy_end].copy()
    healthy_scaled_df.to_csv("dataset/preprocessed/XJTU_SY_preprocessed.csv", index=False)
    df_b1_out.to_csv("dataset/Test/test_XJTU_SY_preprocessed.csv", index=False)
    df_b15_out.to_csv("dataset/Test/test_XJTU_SY_preprocessed_1.csv", index=False)

    metrics = {
        "dataset": "XJTU-SY Bearing Dataset (bearing1.mat & bearing15.mat)",
        "sampling_rate_hz": int(SAMPLING_RATE),
        "n_features": input_dim,
        "feature_cols": feature_cols,
        "healthy_baseline_steps": healthy_end,
        "healthy_reconstruction_mse": baseline_mean,
        "healthy_99th_percentile_raw_mse": threshold_99,
        "bearing1_steps": int(len(df_b1_out)),
        "bearing1_max_raw_mse": float(np.max(raw_mse_b1)),
        "bearing1_max_mse_index": float(np.max(df_b1_out["mse"])),
        "bearing15_steps": int(len(df_b15_out)),
        "bearing15_max_raw_mse": float(np.max(raw_mse_b15)),
        "bearing15_max_mse_index": float(np.max(df_b15_out["mse"])),
    }
    print("Bearing Autoencoder Metrics:", json.dumps(metrics, indent=2))

    joblib.dump(scaler, "models/bearing_scaler.joblib")
    autoencoder.save("models/bearing_autoencoder.keras")
    with open("models/bearing_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
