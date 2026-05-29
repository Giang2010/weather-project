import os
import sys

import joblib
import mlflow
import mlflow.keras
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.load_data import load_data
from db.repository import get_latest_weather_time
from db.repository import fetch_model_versions, get_districts, insert_model_metric, insert_model_version
from model.pipeline_utils import (
    build_lstm_sequences,
    get_dataset_snapshot_path,
    ensure_models_dir,
    get_mlflow_tracking_uri,
    get_model_path,
    get_state_timestamp,
    load_training_state,
    resample_weather_data,
    update_training_state,
)

LOOK_BACK = 48  # 2 chu kỳ diurnal — đủ bắt synoptic pattern (cold front ~36–48h)
MIN_SEQUENCES = 50  # Tối thiểu sequences để train (tránh overfitting)
MIN_FINE_TUNE_SEQUENCES = 12
FINE_TUNE_EPOCHS = 8
FINE_TUNE_LR = 1e-4
FULL_TRAIN_EPOCHS = 30
FULL_TRAIN_LR = 1e-3
FINE_TUNE_BUFFER_DAYS = 7

MLFLOW_EXPERIMENT = "weather_lstm"


class EpochProgressCallback(Callback):
    def __init__(self, district_id: int, total_epochs: int):
        super().__init__()
        self.district_id = district_id
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        current_epoch = epoch + 1
        percent = (current_epoch / self.total_epochs) * 100
        logs = logs or {}
        loss = logs.get("loss")
        val_loss = logs.get("val_loss")

        message = (
            f"[LSTM] District {self.district_id} | Epoch {current_epoch}/{self.total_epochs} "
            f"({percent:.1f}%)"
        )
        if loss is not None:
            message += f" | loss={loss:.5f}"
            mlflow.log_metric("train_loss", loss, step=epoch)
        if val_loss is not None:
            message += f" | val_loss={val_loss:.5f}"
            mlflow.log_metric("val_loss", val_loss, step=epoch)
        print(message)


def _build_scaler(data: np.ndarray, train_end_idx: int, scaler_path, incremental: bool) -> MinMaxScaler:
    """
    Trả về scaler phù hợp:
    - Incremental + scaler cũ tồn tại: load scaler cũ (không re-fit để tránh shift distribution).
    - Ngược lại: fit scaler mới CHỈ trên phần train (tránh data leakage).
    """
    if incremental and scaler_path.exists():
        return joblib.load(scaler_path)

    scaler = MinMaxScaler()
    scaler.fit(data[:train_end_idx])  # Chỉ fit trên train — không nhìn thấy test
    return scaler


def _create_lstm_model(look_back: int) -> Sequential:
    return Sequential([
        LSTM(64, input_shape=(look_back, 1), return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dense(1),
    ])


def _resolve_champion_model_version(model_type: str, district_id: int) -> str | None:
    versions_df = fetch_model_versions(district_id)
    if versions_df.empty:
        return None

    filtered = versions_df[versions_df["model_type"].astype(str).str.lower() == model_type.lower()].copy()
    if filtered.empty:
        return None

    champion_rows = filtered[filtered["is_champion"] == True]  # noqa: E712
    if not champion_rows.empty:
        row = champion_rows.sort_values(["promoted_at", "created_at"], na_position="last").iloc[-1]
    else:
        row = filtered.sort_values(["version", "created_at"], na_position="last").iloc[-1]

    version = row.get("version")
    return None if pd.isna(version) else str(int(version))


def _load_finetune_model(model_name: str, model_path, model_uri: str | None, look_back: int) -> tuple[Sequential, str, str | None]:
    """
    Load base model để fine-tune.
    Ưu tiên champion version từ model_versions; fallback về file local; cuối cùng mới tạo model mới.
    """
    try:
        if model_uri is not None:
            model = mlflow.keras.load_model(model_uri)
            version = model_uri.rsplit("/", 1)[-1]
            return model, "registry_champion", version
        raise ValueError("No registry champion uri available")
    except Exception as registry_error:
        if model_path.exists():
            print(f"[LSTM] Falling back to local model for {model_name}: {registry_error}")
            return load_model(model_path), "local_saved_model", None

        print(f"[LSTM] No champion/local model for {model_name}; starting from scratch: {registry_error}")
        return _create_lstm_model(look_back), "fresh_model", None


def train_lstm(district_id=None, incremental=False):
    ensure_models_dir()

    # ── Cấu hình MLflow ───────────────────────────────────────────────────────
    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    state = load_training_state()
    districts = get_districts()
    if district_id is not None:
        districts = districts[districts["id"] == district_id]

    results = []

    for _, district in districts.iterrows():
        current_district_id = int(district["id"])
        district_name = district["name"]
        run_name = f"lstm_{district_name}_id_{current_district_id}"

        with mlflow.start_run(run_name=run_name):
            # ── Tags ──────────────────────────────────────────────────────────
            mlflow.set_tags({
                "model_type": "lstm",
                "district_id": str(current_district_id),
                "district_name": district_name,
                "mode": "incremental" if incremental else "full",
            })

            try:
                print(f"[LSTM] Starting district {current_district_id}")

                snapshot_timestamp = get_latest_weather_time(current_district_id)
                if snapshot_timestamp is None:
                    print(f"[LSTM] No weather snapshot available for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_no_snapshot")
                    continue
                snapshot_timestamp = pd.Timestamp(snapshot_timestamp)
                if snapshot_timestamp.tzinfo is not None:
                    snapshot_timestamp = snapshot_timestamp.tz_convert(None)
                else:
                    snapshot_timestamp = snapshot_timestamp.tz_localize(None)

                snapshot_path = get_dataset_snapshot_path("lstm", current_district_id, snapshot_timestamp)
                
                # ── 1. Load dữ liệu ──────────────────────────────────────────
                last_trained_at = get_state_timestamp(state, "lstm", current_district_id) if incremental else None
                if last_trained_at is not None:
                    last_trained_at = pd.Timestamp(last_trained_at)
                    if last_trained_at.tzinfo is not None:
                        last_trained_at = last_trained_at.tz_convert(None)
                    else:
                        last_trained_at = last_trained_at.tz_localize(None)

                if incremental and last_trained_at is not None:
                    # Buffer 7 ngày để đảm bảo LOOK_BACK sequence không bị thiếu context
                    buffer_start = last_trained_at - pd.Timedelta(days=7)
                    df = load_data(since=buffer_start, until=snapshot_timestamp, district_id=current_district_id)
                    if df.empty:
                        print(f"[LSTM] No new data for district {current_district_id}. Skipping.")
                        mlflow.set_tag("status", "skipped_no_new_data")
                        continue
                else:
                    df = load_data(until=snapshot_timestamp, district_id=current_district_id)

                if df.empty:
                    print(f"[LSTM] No data available for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_no_data")
                    continue

                df.to_parquet(snapshot_path, index=False)
                df = pd.read_parquet(snapshot_path)
                mlflow.log_artifact(str(snapshot_path), artifact_path="datasets")

                # ── 2. Tiền xử lý ────────────────────────────────────────────
                df = resample_weather_data(df, freq="h")
                df = df.sort_values("time").reset_index(drop=True)
                data = df[["temperature"]].values  # shape: (N, 1)

                if len(data) <= LOOK_BACK:
                    print(f"[LSTM] Not enough rows for district {current_district_id} (need > {LOOK_BACK}). Skipping.")
                    mlflow.set_tag("status", "skipped_insufficient_rows")
                    continue

                # ── 3. Train/test split trước khi fit scaler ─────────────────
                n_raw = len(data)
                split_idx_raw = max(LOOK_BACK + 1, int(n_raw * 0.8))
                split_idx_raw = min(split_idx_raw, n_raw - 1)

                # ── 4. Scaler ─────────────────────────────────────────────────
                model_path  = get_model_path("lstm",   current_district_id, ".keras")
                scaler_path = get_model_path("scaler", current_district_id, ".pkl")
                model_name = f"lstm_district_{current_district_id}"
                champion_version = _resolve_champion_model_version("lstm", current_district_id)
                model_uri = f"models:/{model_name}/{champion_version}" if champion_version is not None else None

                scaler = _build_scaler(data, split_idx_raw, scaler_path, incremental)
                data_scaled = scaler.transform(data)

                # ── 5. Tạo LSTM sequences ─────────────────────────────────────
                X, y = build_lstm_sequences(data_scaled, LOOK_BACK)
                sequence_times = df["time"].iloc[LOOK_BACK:].reset_index(drop=True)

                if incremental and last_trained_at is not None:
                    total_before_mask = len(X)
                    is_new_mask = sequence_times > last_trained_at
                    
                    X_new, y_new = X[is_new_mask], y[is_new_mask]
                    X_old, y_old = X[~is_new_mask], y[~is_new_mask]
                    
                    n_new = len(X_new)
                    if n_new > 0 and len(X_old) > 0:
                        # --- REPLAY BUFFER LOGIC ---
                        # Lấy thêm 25% dữ liệu cũ (replay) để tránh Catastrophic Forgetting
                        n_replay = max(1, int(n_new * 0.25))
                        n_replay = min(n_replay, len(X_old))
                        
                        indices = np.random.choice(len(X_old), n_replay, replace=False)
                        X_replay, y_replay = X_old[indices], y_old[indices]
                        
                        X = np.concatenate([X_new, X_replay])
                        y = np.concatenate([y_new, y_replay])
                        
                        # Trộn lẫn dữ liệu mới và cũ
                        shuffled_idx = np.random.permutation(len(X))
                        X, y = X[shuffled_idx], y[shuffled_idx]
                        
                        new_data_ratio = n_new / len(X)
                        print(f"[LSTM] Incremental with Replay: {n_new} new, {n_replay} replayed. Ratio: {new_data_ratio:.2f}")
                    else:
                        X, y = X_new, y_new
                        new_data_ratio = 1.0 if n_new > 0 else 0.0
                else:
                    new_data_ratio = 1.0

                if len(X) < 2:
                    print(f"[LSTM] Not enough sequences for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_insufficient_sequences")
                    continue

                if not (incremental and last_trained_at is not None):
                    seq_split = split_idx_raw - LOOK_BACK
                    seq_split = max(1, min(seq_split, len(X) - 1))
                else:
                    seq_split = max(1, min(int(len(X) * 0.8), len(X) - 1))

                X_train, X_test = X[:seq_split], X[seq_split:]
                y_train, y_test = y[:seq_split], y[seq_split:]

                if incremental and last_trained_at is not None:
                    if len(X_train) < MIN_FINE_TUNE_SEQUENCES or len(X_test) < 4:
                        print(f"[LSTM] Insufficient new sequences for fine-tuning (train={len(X_train)}, test={len(X_test)}) for district {current_district_id}. Skipping.")
                        mlflow.set_tag("status", "skipped_insufficient_finetune_sequences")
                        continue
                elif len(X_train) < MIN_SEQUENCES or len(X_test) < 10:
                    print(f"[LSTM] Insufficient sequences (train={len(X_train)}, test={len(X_test)}) for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_insufficient_sequences")
                    continue

                # ── 6. Model ──────────────────────────────────────────────────
                fine_tune_mode = incremental and last_trained_at is not None
                if fine_tune_mode:
                    model, model_source, base_version = _load_finetune_model(model_name, model_path, model_uri, LOOK_BACK)
                    epochs = FINE_TUNE_EPOCHS
                    learning_rate = FINE_TUNE_LR
                else:
                    model = _create_lstm_model(LOOK_BACK)
                    model_source = "fresh_model"
                    base_version = None
                    epochs = FULL_TRAIN_EPOCHS
                    learning_rate = FULL_TRAIN_LR

                # Compile lại để áp dụng Learning Rate mới cho fine-tuning. 
                # Lưu ý: Việc này reset optimizer state, giúp tránh momentum cũ làm lệch hướng học trên data mới.
                model.compile(loss="mse", optimizer=Adam(learning_rate=learning_rate))

                batch_size = min(64, max(4, len(X_train) // 2))

                # ── Log params ────────────────────────────────────────────────
                mlflow.log_params({
                    "look_back":    LOOK_BACK,
                    "epochs":       epochs,
                    "batch_size":   batch_size,
                    "incremental":  incremental,
                    "finetune":     fine_tune_mode,
                    "district_id":  current_district_id,
                    "optimizer":    f"adam_lr_{learning_rate}",
                    "loss_fn":      "mse",
                    "base_model_source": model_source,
                    "base_model_version": str(base_version) if base_version else "N/A",
                    "arch":         "LSTM(64)->Dropout(0.2)->LSTM(32)->Dense(1)",
                    "dataset_snapshot": str(snapshot_path),
                    "snapshot_time": snapshot_timestamp.isoformat(),
                })

                early_stop = EarlyStopping(
                    monitor="val_loss",
                    patience=3 if fine_tune_mode else 5,
                    restore_best_weights=True,
                )
                epoch_progress = EpochProgressCallback(current_district_id, epochs)
                model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.1,
                    callbacks=[early_stop, epoch_progress],
                    verbose=0,
                )

                # ── 7. Đánh giá ───────────────────────────────────────────────
                pred = model.predict(X_test, verbose=0)
                pred           = scaler.inverse_transform(pred)
                y_test_inverse = scaler.inverse_transform(y_test)

                mae  = float(mean_absolute_error(y_test_inverse, pred))
                rmse = float(np.sqrt(mean_squared_error(y_test_inverse, pred)))
                print(f"[LSTM] District {current_district_id} → MAE={mae:.4f}, RMSE={rmse:.4f}")

                # ── Log metrics ───────────────────────────────────────────────
                mlflow.log_metrics({
                    "mae":        mae,
                    "rmse":       rmse,
                    "train_size": len(X_train),
                    "test_size":  len(X_test),
                    "total_rows": int(n_raw),
                    "fine_tune_mode": int(fine_tune_mode),
                    "finetune_samples": len(X),
                    "new_data_ratio": new_data_ratio,
                })

                # ── 8. Lưu model & scaler ──────────────────────────────────────
                model.save(model_path)
                joblib.dump(scaler, scaler_path)

                # ── Log artifacts & model (manual promote) ────────────────────
                mlflow.log_artifact(str(model_path), artifact_path="keras_model")
                mlflow.log_artifact(str(scaler_path), artifact_path="scaler")
                mlflow.keras.log_model(
                    model,
                    artifact_path="model",
                    registered_model_name=model_name,
                )

                client = MlflowClient()
                latest_versions = client.search_model_versions(f"name='{model_name}'")
                version_number = int(max(latest_versions, key=lambda item: int(item.version)).version) if latest_versions else None
                if version_number is not None:
                    insert_model_version(
                        current_district_id,
                        model_name,
                        version_number,
                        "lstm",
                        mlflow.active_run().info.run_id if mlflow.active_run() is not None else None,
                        mae,
                        rmse,
                        source="train_lstm_incremental" if incremental else "train_lstm_full",
                        is_champion=False,
                    )

                mlflow.set_tag("status", "success")

                # ── 9. Ghi metric & state ──────────────────────────────────────
                test_start_row = min(split_idx_raw, len(df) - 1)
                insert_model_metric(
                    "lstm",
                    current_district_id,
                    mae,
                    rmse,
                    df["time"].iloc[test_start_row],
                    snapshot_timestamp,
                )
                update_training_state(
                    "lstm",
                    current_district_id,
                    snapshot_timestamp,  # Dùng snapshot timestamp, không phải df["time"].max()
                    mae,
                    len(df),
                    "incremental" if incremental else "full",
                )
                active_run = mlflow.active_run()
                run_id = active_run.info.run_id if active_run is not None else None
                results.append(
                    {
                        "district_id": current_district_id,
                        "model_type": "lstm",
                        "registry_name": model_name,
                        "run_id": run_id,
                        "mae": mae,
                        "rmse": rmse,
                    }
                )

            except Exception as exc:
                print(f"[LSTM] ERROR district {current_district_id}: {exc}")
                mlflow.set_tag("status", "error")
                mlflow.set_tag("error_message", str(exc))
                continue

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--district-id", type=int, default=None)
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()

    train_lstm(district_id=args.district_id, incremental=args.incremental)


if __name__ == "__main__":
    main()