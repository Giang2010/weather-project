import os
import sys

import joblib
import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.load_data import load_data
from db.repository import get_latest_weather_time
from db.repository import get_districts, insert_model_metric, insert_model_version
from model.pipeline_utils import (
    add_time_features,
    get_dataset_snapshot_path,
    ensure_models_dir,
    get_mlflow_tracking_uri,
    get_model_path,
    get_state_timestamp,
    load_training_state,
    resample_weather_data,
    update_training_state,
)

FEATURES = [
    "humidity", "pressure", "wind_speed", "wind_direction",
    "precipitation", "cloudcover",
    "hour", "day", "month",
    "hour_sin", "hour_cos",         # cyclic encoding
    "temperature_lag_1",            # xu hướng tức thời (1h trước)
    "temperature_lag_2",            # xu hướng ngắn (2h trước)
    "temperature_lag_3",            # xu hướng ngắn (3h trước)
    "temperature_lag_6",            # mid-range (6h trước)
    "temperature_lag_24",           # cùng giờ hôm qua (diurnal)
    "temperature_lag_48",           # cùng giờ hôm kia (synoptic pattern)
]

# Số row tối thiểu sau dropna:
# lag_48 xoá 48 row đầu, cần thêm ít nhất ~60 cho train + val + test
MIN_ROWS = 120

MLFLOW_EXPERIMENT = "weather_xgb"

# XGBoost hyperparameters — đặt ở module-level để log params dễ
XGB_PARAMS = {
    "n_estimators":          200,
    "learning_rate":         0.05,
    "objective":             "reg:squarederror",
    "tree_method":           "auto",
    "random_state":          42,
    "n_jobs":                -1,
    "early_stopping_rounds": 20,
}


def train_xgb(district_id=None, incremental=False):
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
        run_name = f"xgb_{district_name}_id_{current_district_id}"

        with mlflow.start_run(run_name=run_name):
            # ── Tags ──────────────────────────────────────────────────────────
            mlflow.set_tags({
                "model_type": "xgb",
                "district_id": str(current_district_id),
                "district_name": district_name,
                "mode": "incremental" if incremental else "full",
            })

            try:
                last_trained_at = get_state_timestamp(state, "xgb", current_district_id) if incremental else None

                snapshot_timestamp = get_latest_weather_time(current_district_id)
                if snapshot_timestamp is None:
                    print(f"[XGB] No weather snapshot available for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_no_snapshot")
                    continue

                snapshot_path = get_dataset_snapshot_path("xgb", current_district_id, snapshot_timestamp)

                # ── 1. Load dữ liệu ──────────────────────────────────────────
                if incremental and last_trained_at is not None:
                    # Buffer 3 ngày (72h) để lag_48 có đủ context ở đầu window mới
                    buffer_start = last_trained_at - pd.Timedelta(days=3)
                    df = load_data(since=buffer_start, until=snapshot_timestamp, district_id=current_district_id)
                    if df.empty:
                        print(f"[XGB] No new data for district {current_district_id}. Skipping.")
                        mlflow.set_tag("status", "skipped_no_new_data")
                        continue
                else:
                    df = load_data(until=snapshot_timestamp, district_id=current_district_id)

                if df.empty:
                    print(f"[XGB] No data available for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_no_data")
                    continue

                df.to_parquet(snapshot_path, index=False)
                df = pd.read_parquet(snapshot_path)
                mlflow.log_artifact(str(snapshot_path), artifact_path="datasets")

                # ── 2. Tiền xử lý & feature engineering ──────────────────────
                df = resample_weather_data(df, freq="h")
                df = add_time_features(df)
                df = df.sort_values("time").reset_index(drop=True)

                # Lag features — phải sau khi sort theo time
                df["temperature_lag_1"]  = df["temperature"].shift(1)
                df["temperature_lag_2"]  = df["temperature"].shift(2)
                df["temperature_lag_3"]  = df["temperature"].shift(3)
                df["temperature_lag_6"]  = df["temperature"].shift(6)
                df["temperature_lag_24"] = df["temperature"].shift(24)
                df["temperature_lag_48"] = df["temperature"].shift(48)
                lag_cols = ["temperature_lag_1", "temperature_lag_2", "temperature_lag_3",
                            "temperature_lag_6", "temperature_lag_24", "temperature_lag_48"]
                df = df.dropna(subset=lag_cols).reset_index(drop=True)

                if len(df) < MIN_ROWS:
                    print(f"[XGB] Not enough rows ({len(df)} < {MIN_ROWS}) for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_insufficient_rows")
                    continue

                # ── 3. Validate features ──────────────────────────────────────
                missing_features = [f for f in FEATURES if f not in df.columns]
                if missing_features:
                    print(f"[XGB] Missing features {missing_features} for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_missing_features")
                    mlflow.set_tag("missing_features", str(missing_features))
                    continue

                # ── 4. Train / Val / Test split ───────────────────────────────
                n = len(df)
                train_end = int(n * 0.70)
                val_end   = int(n * 0.80)

                X = df[FEATURES].fillna(df[FEATURES].mean())
                y = df["temperature"]

                X_train = X.iloc[:train_end]
                y_train = y.iloc[:train_end]
                X_val   = X.iloc[train_end:val_end]
                y_val   = y.iloc[train_end:val_end]
                X_test  = X.iloc[val_end:]
                y_test  = y.iloc[val_end:]

                if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
                    print(f"[XGB] Train/val/test split produced empty set for district {current_district_id}. Skipping.")
                    mlflow.set_tag("status", "skipped_empty_split")
                    continue

                # ── Log params ────────────────────────────────────────────────
                mlflow.log_params({
                    **XGB_PARAMS,
                    "n_features":   len(FEATURES),
                    "incremental":  incremental,
                    "district_id":  current_district_id,
                    "dataset_snapshot": str(snapshot_path),
                    "snapshot_time": snapshot_timestamp.isoformat(),
                })

                # ── 5. Model ──────────────────────────────────────────────────
                model_path = get_model_path("xgb", current_district_id, ".pkl")
                model = XGBRegressor(**XGB_PARAMS)

                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )

                # ── 6. Đánh giá trên test set ─────────────────────────────────
                pred = model.predict(X_test)
                mae  = float(mean_absolute_error(y_test, pred))
                rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
                print(f"[XGB] District {current_district_id} → MAE={mae:.4f}, RMSE={rmse:.4f}")

                # ── Log metrics ───────────────────────────────────────────────
                mlflow.log_metrics({
                    "mae":        mae,
                    "rmse":       rmse,
                    "train_size": len(X_train),
                    "val_size":   len(X_val),
                    "test_size":  len(X_test),
                    "total_rows": n,
                })

                # ── 7. Lưu model & ghi metric ─────────────────────────────────
                joblib.dump(model, model_path)

                # ── Log artifacts & model (manual promote) ────────────────────
                mlflow.log_artifact(str(model_path), artifact_path="joblib_model")
                model_name = f"xgb_district_{current_district_id}"
                mlflow.xgboost.log_model(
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
                        "xgb",
                        mlflow.active_run().info.run_id if mlflow.active_run() is not None else None,
                        mae,
                        rmse,
                        source="train_xgb_incremental" if incremental else "train_xgb_full",
                        is_champion=False,
                    )

                mlflow.set_tag("status", "success")

                insert_model_metric(
                    "xgb",
                    current_district_id,
                    mae,
                    rmse,
                    df["time"].iloc[val_end],
                    snapshot_timestamp,
                )
                update_training_state(
                    "xgb",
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
                        "model_type": "xgb",
                        "registry_name": model_name,
                        "run_id": run_id,
                        "mae": mae,
                        "rmse": rmse,
                    }
                )

            except Exception as exc:
                print(f"[XGB] ERROR district {current_district_id}: {exc}")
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

    train_xgb(district_id=args.district_id, incremental=args.incremental)


if __name__ == "__main__":
    main()