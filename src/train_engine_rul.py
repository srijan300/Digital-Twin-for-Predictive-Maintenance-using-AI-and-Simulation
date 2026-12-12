"""Preprocess NASA C-MAPSS data and train Random Forest & LSTM RUL models."""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

SEED = 42
SEQ_LEN = 30
np.random.seed(SEED)
tf.random.set_seed(SEED)

COLUMNS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_cmapss_subset(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test DataFrames with ground-truth RUL for a C-MAPSS subset."""
    base = "dataset/raw/cmapss"
    train_df = pd.read_csv(f"{base}/train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(f"{base}/test_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    rul_gt = pd.read_csv(f"{base}/RUL_{subset}.txt", sep=r"\s+", header=None, names=["final_rul"])

    max_train = train_df.groupby("unit_id")["cycle"].transform("max")
    train_df["RUL"] = max_train - train_df["cycle"]

    rul_gt["unit_id"] = np.arange(1, len(rul_gt) + 1)
    test_max = test_df.groupby("unit_id")["cycle"].transform("max")
    test_df = test_df.merge(rul_gt, on="unit_id", how="left")
    test_df["True_RUL"] = test_df["final_rul"] + (test_max - test_df["cycle"])
    test_df.drop(columns=["final_rul"], inplace=True)
    return train_df, test_df


def build_sequences(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding temporal windows per engine unit for LSTM training/inference."""
    X_seq, y_seq, row_idx = [], [], []
    for _, grp in df.groupby("unit_id", sort=True):
        vals = grp[feature_cols].values
        targets = grp[target_col].values
        indices = grp.index.values
        if len(vals) < SEQ_LEN:
            pad_len = SEQ_LEN - len(vals)
            padded = np.vstack([np.repeat(vals[:1], pad_len, axis=0), vals])
            X_seq.append(padded)
            y_seq.append(targets[-1])
            row_idx.append(indices[-1])
            continue
        for i in range(SEQ_LEN - 1, len(vals)):
            X_seq.append(vals[i - SEQ_LEN + 1 : i + 1])
            y_seq.append(targets[i])
            row_idx.append(indices[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(row_idx)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 regression metrics."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    os.makedirs("dataset/preprocessed", exist_ok=True)
    os.makedirs("dataset/Test", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_fd001, test_fd001 = load_cmapss_subset("FD001")
    _, test_fd003 = load_cmapss_subset("FD003")

    # Save raw FD001 test file with readable headers
    test_fd001.drop(columns=["True_RUL"]).to_csv("dataset/Test/test_FD001.csv", index=False)

    # Select non-constant features from training data
    candidate_cols = [c for c in COLUMNS if c not in ("unit_id",)]
    feature_cols = [c for c in candidate_cols if train_fd001[c].std() > 1e-6]
    print(f"Selected {len(feature_cols)} active features: {feature_cols}")

    scaler = MinMaxScaler()
    train_scaled = train_fd001.copy()
    train_scaled[feature_cols] = scaler.fit_transform(train_fd001[feature_cols])

    test_fd001_scaled = test_fd001.copy()
    test_fd001_scaled[feature_cols] = scaler.transform(test_fd001[feature_cols])

    test_fd003_scaled = test_fd003.copy()
    test_fd003_scaled[feature_cols] = scaler.transform(test_fd003[feature_cols])

    # Save preprocessed training dataset
    train_scaled.to_csv("dataset/preprocessed/FD001_preprocessed.csv", index=False)

    # 1. Train Random Forest Regressor
    print("Training Random Forest Regressor (100 trees, max_depth=15)...")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1)
    rf_model.fit(train_scaled[feature_cols], train_scaled["RUL"])

    test_fd001_scaled["RF_Predicted_RUL"] = rf_model.predict(test_fd001_scaled[feature_cols])
    test_fd003_scaled["RF_Predicted_RUL"] = rf_model.predict(test_fd003_scaled[feature_cols])

    # 2. Train LSTM Network
    print("Building temporal windows and training 2-layer LSTM...")
    X_train_seq, y_train_seq, _ = build_sequences(train_scaled, feature_cols, "RUL")
    X_test_seq, _, test_seq_idx = build_sequences(test_fd001_scaled, feature_cols, "True_RUL")
    X_test3_seq, _, test3_seq_idx = build_sequences(test_fd003_scaled, feature_cols, "True_RUL")

    lstm_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQ_LEN, len(feature_cols))),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    lstm_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    lstm_model.fit(
        X_train_seq,
        y_train_seq,
        validation_split=0.15,
        epochs=25,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1,
    )

    # Assign LSTM predictions back to matching rows; fallback to RF for initial <SEQ_LEN rows
    test_fd001_scaled["LSTM_Predicted_RUL"] = test_fd001_scaled["RF_Predicted_RUL"]
    test_fd001_scaled.loc[test_seq_idx, "LSTM_Predicted_RUL"] = lstm_model.predict(X_test_seq, verbose=0).flatten()
    test_fd001_scaled["RUL"] = test_fd001_scaled["RF_Predicted_RUL"]

    test_fd003_scaled["LSTM_Predicted_RUL"] = test_fd003_scaled["RF_Predicted_RUL"]
    test_fd003_scaled.loc[test3_seq_idx, "LSTM_Predicted_RUL"] = lstm_model.predict(X_test3_seq, verbose=0).flatten()
    test_fd003_scaled["RUL"] = test_fd003_scaled["RF_Predicted_RUL"]

    # Evaluate on standard NASA C-MAPSS FD001 last-cycle per test engine
    last_rows = test_fd001_scaled.groupby("unit_id").tail(1)
    rf_last_metrics = compute_metrics(last_rows["True_RUL"].values, last_rows["RF_Predicted_RUL"].values)
    lstm_last_metrics = compute_metrics(last_rows["True_RUL"].values, last_rows["LSTM_Predicted_RUL"].values)

    rf_all_metrics = compute_metrics(test_fd001_scaled["True_RUL"].values, test_fd001_scaled["RF_Predicted_RUL"].values)
    lstm_all_metrics = compute_metrics(test_fd001_scaled["True_RUL"].values, test_fd001_scaled["LSTM_Predicted_RUL"].values)

    metrics = {
        "dataset": "NASA C-MAPSS FD001",
        "train_rows": int(len(train_scaled)),
        "test_rows": int(len(test_fd001_scaled)),
        "test_engines": int(test_fd001_scaled["unit_id"].nunique()),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "seq_len": SEQ_LEN,
        "fd001_last_cycle": {"random_forest": rf_last_metrics, "lstm": lstm_last_metrics},
        "fd001_all_cycles": {"random_forest": rf_all_metrics, "lstm": lstm_all_metrics},
    }
    print("FD001 Benchmark Metrics:", json.dumps(metrics["fd001_last_cycle"], indent=2))

    test_fd001_scaled.to_csv("dataset/Test/test_FD001_preprocessed.csv", index=False)
    test_fd003_scaled.to_csv("dataset/Test/test_FD003_preprocessed.csv", index=False)

    joblib.dump(rf_model, "models/rf_rul_model.joblib", compress=3)
    joblib.dump(scaler, "models/engine_scaler.joblib")
    lstm_model.save("models/lstm_rul_model.keras")
    with open("models/engine_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
