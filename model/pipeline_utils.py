from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from config import MLFLOW_TRACKING_URI, MODEL_REGISTRY_PREFIX, RETRAIN_COOLDOWN_HOURS, MAX_RETRAIN_PER_DAY
from db.repository import delete_retrain_queue
from db.repository import insert_or_update_retrain_queued_event
from db.repository import insert_retrain_alert_event
from db.repository import mark_latest_retrain_event
from db.repository import count_completed_retrains_in_24h
from db.repository import upsert_retrain_queue
from db.repository import fetch_monitoring_state
from db.repository import fetch_training_state_snapshot
from db.repository import upsert_monitoring_state
from db.repository import upsert_training_state
from db.repository import get_all_monitoring_states
from db.repository import clear_monitoring_trigger as db_clear_monitoring_trigger


MODELS_DIR = Path("saved_models")

# ── MLflow ──────────────────────────────────────────────────────────────────
# Root project = thư mục cha của thư mục chứa file này (weather_project/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = _PROJECT_ROOT / "data" / "snapshots"
SEVERE_DRIFT_SCORE_THRESHOLD = 3.0
ELEVATED_DRIFT_SCORE_THRESHOLD = 1.0


def get_mlflow_tracking_uri() -> str:
    """Trả về MLflow Tracking Server URI cho client.

    URI này dùng cho `mlflow.set_tracking_uri(...)` trong train/predict code.
    Backend store URI là cấu hình riêng của MLflow server qua MLFLOW_BACKEND_STORE_URI.
    """
    return MLFLOW_TRACKING_URI


def get_weather_registry_name(district_id: int) -> str:
    return f"{MODEL_REGISTRY_PREFIX}_district_{int(district_id)}"


def ensure_models_dir() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_snapshot_dir() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


def get_dataset_snapshot_path(model_name: str, district_id: int, snapshot_time: pd.Timestamp) -> Path:
    ensure_snapshot_dir()
    snapshot_folder = SNAPSHOT_DIR / model_name / f"district_{district_id}"
    snapshot_folder.mkdir(parents=True, exist_ok=True)
    snapshot_stamp = pd.Timestamp(snapshot_time).strftime("%Y%m%dT%H%M%S")
    return snapshot_folder / f"snapshot_{snapshot_stamp}.parquet"


def save_dataset_snapshot(df: pd.DataFrame, snapshot_path: Path) -> Path:
    df.to_parquet(snapshot_path, index=False)
    return snapshot_path


def load_training_state() -> dict:
    return fetch_training_state_snapshot()


def save_training_state(state: dict) -> None:
    models_state = state.get("models", {}) if isinstance(state, dict) else {}
    if not isinstance(models_state, dict):
        return

    for model_key, model_state in models_state.items():
        if not isinstance(model_state, dict):
            continue

        model_name = model_state.get("model_name")
        district_id = model_state.get("district_id")
        if model_name is None or district_id is None:
            if ":" in str(model_key):
                model_name, district_raw = str(model_key).split(":", 1)
                district_id = int(district_raw)
            else:
                continue

        upsert_training_state(
            str(model_name),
            int(district_id),
            model_state.get("latest_timestamp") or model_state.get("last_trained_at"),
            model_state.get("mae"),
            int(model_state.get("rows", 0) or 0),
            str(model_state.get("mode", "full")),
        )


def _model_state_key(model_name: str, district_id: int) -> str:
    return f"{model_name}:{district_id}"


def update_training_state(
    model_name: str,
    district_id: int,
    latest_timestamp: pd.Timestamp | str | None,
    mae: float | None,
    row_count: int,
    mode: str,
) -> dict:
    upsert_training_state(
        model_name,
        district_id,
        latest_timestamp,
        mae,
        row_count,
        mode,
    )
    return load_training_state()


def _monitoring_state_key(district_id: int) -> str:
    return f"district:{int(district_id)}"


def get_monitoring_state() -> dict:
    """Fetch all monitoring states from database.
    Returns dict keyed by 'district:N' for dashboard compatibility."""
    return get_all_monitoring_states()


def save_monitoring_state(monitoring_state: dict) -> None:
    """Deprecated: monitoring_state now auto-saves to DB via upsert_monitoring_state().
    This function is kept for backward compatibility but does nothing."""
    pass


def update_monitoring_state(
    district_id: int,
    mae: float,
    drift_detected: bool,
    drift_level: str,
    evaluated_at: pd.Timestamp | str | None,
    baseline_mae: float | None = None,
    drift_score: float | None = None,
    trigger_model: str | None = None,
    champion_model: str | None = None,
    triggered_by: str | None = None,
    retrain_run_id: str | None = None,
) -> dict:
    district_state = fetch_monitoring_state(district_id) or {}

    previous_streak = int(district_state.get("major_drift_streak", 0) or 0)
    if drift_level == "major":
        streak_increment = 1
        if drift_score is not None:
            if float(drift_score) >= SEVERE_DRIFT_SCORE_THRESHOLD:
                streak_increment = 2
            elif float(drift_score) >= ELEVATED_DRIFT_SCORE_THRESHOLD:
                streak_increment = 1
        current_streak = previous_streak + streak_increment
    else:
        current_streak = 0

    stored_baseline = district_state.get("mae_baseline")
    if baseline_mae is None:
        baseline_mae = stored_baseline if stored_baseline is not None else mae

    baseline_mae = None if baseline_mae is None else float(baseline_mae)
    mae = float(mae)
    mae_increase_ratio = None
    mae_trigger = False
    if baseline_mae is not None and baseline_mae > 0:
        mae_increase_ratio = (mae - baseline_mae) / baseline_mae
        mae_trigger = mae_increase_ratio > 0.30

    retrain_triggered_raw = current_streak >= 3 or mae_trigger

    evaluated_at_ts = None if evaluated_at is None else pd.Timestamp(evaluated_at)
    last_retrained_raw = district_state.get("last_retrained_at")
    cooldown_until = None
    cooldown_active = False
    if last_retrained_raw is not None and evaluated_at_ts is not None:
        try:
            last_retrained_ts = pd.Timestamp(last_retrained_raw)
            cooldown_until = last_retrained_ts + pd.Timedelta(hours=RETRAIN_COOLDOWN_HOURS)
            cooldown_active = evaluated_at_ts < cooldown_until
        except Exception:
            cooldown_until = None
            cooldown_active = False

    retrain_triggered = retrain_triggered_raw and not cooldown_active
    last_retrain_status = str(district_state.get("last_retrain_status", "none") or "none")

    trigger_type = "major_drift_streak" if current_streak >= 3 else ("mae_increase" if mae_trigger else "none")

    district_state.update(
        {
            "district_id": int(district_id),
            "major_drift_streak": current_streak,
            "last_drift_detected": bool(drift_detected),
            "last_drift_level": drift_level,
            "last_drift_score": None if drift_score is None else float(drift_score),
            "last_mae": mae,
            "mae_baseline": baseline_mae,
            "mae_increase_ratio": mae_increase_ratio,
            "retrain_triggered": retrain_triggered,
            "retrain_cooldown_active": cooldown_active,
            "retrain_cooldown_until": None if cooldown_until is None else cooldown_until.isoformat(),
            "last_evaluated_at": None if evaluated_at is None else pd.Timestamp(evaluated_at).isoformat(),
            "last_retrain_status": last_retrain_status,
        }
    )


    # normalize evaluated_at to UTC tz-aware timestamp (or None)
    evaluated_at_utc = None
    try:
        if evaluated_at is not None:
            ts = pd.to_datetime(evaluated_at)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            evaluated_at_utc = ts.to_pydatetime()
    except Exception:
        evaluated_at_utc = evaluated_at

    if retrain_triggered:
        reason = (
            f"{trigger_type}; major_drift_streak={current_streak}; "
            f"mae_increase_ratio={mae_increase_ratio}"
        )
        insert_or_update_retrain_queued_event(
            district_id=int(district_id),
            model_name=champion_model,
            trigger_model=trigger_model,
            champion_model=champion_model,
            trigger_type=trigger_type,
            drift_level=drift_level,
            drift_streak=current_streak,
            mae_baseline=baseline_mae,
            mae_current=mae,
            mae_increase_ratio=mae_increase_ratio,
            retrain_triggered=True,
            evaluated_at=evaluated_at_utc,
            triggered_by=triggered_by,
            retrain_run_id=retrain_run_id,
            notes=reason,
        )
        
        retrains_today = count_completed_retrains_in_24h(int(district_id))
        if retrains_today >= MAX_RETRAIN_PER_DAY:
            insert_retrain_alert_event(
                int(district_id),
                "retrain_daily_limit_exceeded",
                f"District exceeded MAX_RETRAIN_PER_DAY={MAX_RETRAIN_PER_DAY} "
                f"(completed={retrains_today} in last 24h). Requires manual review.",
            )
            print(
                f"[ALERT] District {district_id}: retrain daily limit exceeded "
                f"({retrains_today} >= {MAX_RETRAIN_PER_DAY}). Manual review required."
            )
        else:
            upsert_retrain_queue(
                district_id=int(district_id),
                reason=reason,
                major_drift_streak=current_streak,
                mae_increase_ratio=mae_increase_ratio,
            )
    elif retrain_triggered_raw and cooldown_active:
        mark_latest_retrain_event(
            int(district_id),
            status="cooldown",
            notes=(
                "Retrain trigger suppressed by cooldown; "
                f"cooldown_until={None if cooldown_until is None else cooldown_until.isoformat()}"
            ),
        )
    # ⭐ Save monitoring state to database
    upsert_monitoring_state(district_id, district_state)
    
    return district_state


def clear_monitoring_trigger(
    district_id: int,
    last_retrain_status: str = "promoted",
    last_retrain_reason: str | None = "Retrain completed and monitoring reset.",
) -> dict:
    """Clear retrain trigger and set cooldown after retrain completes.
    Now backed by database."""
    db_clear_monitoring_trigger(
        district_id,
        last_retrain_status=last_retrain_status,
        last_retrain_reason=last_retrain_reason,
    )
    
    delete_retrain_queue(int(district_id))
    mark_latest_retrain_event(
        int(district_id),
        status="retrained",
        retrained_at=pd.Timestamp.now(),
        notes="Retrain completed and monitoring reset.",
    )
    
    # Fetch updated state from DB
    updated_state = fetch_monitoring_state(district_id)
    return updated_state or {}


def get_state_timestamp(state: dict | None, model_name: str, district_id: int) -> pd.Timestamp | None:
    if not state:
        return None

    key = _model_state_key(model_name, district_id)
    last_trained_at = state.get("last_trained_at", {})

    if isinstance(last_trained_at, str):
        return pd.to_datetime(last_trained_at)

    value = None
    if isinstance(last_trained_at, dict):
        value = last_trained_at.get(key)

    if value is None:
        models_state = state.get("models", {})
        if isinstance(models_state, dict):
            model_state = models_state.get(key)
            if model_state:
                value = model_state.get("latest_timestamp")

    if value is None:
        legacy_state = state.get(key) or state.get(model_name)
        if isinstance(legacy_state, dict):
            value = legacy_state.get("latest_timestamp") or legacy_state.get("last_trained_at")

    if not value:
        return None

    ts = pd.to_datetime(value)
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert(None)
    return ts.tz_localize(None) if getattr(ts, "tzinfo", None) is not None else ts


def get_model_path(model_name: str, district_id: int, suffix: str) -> Path:
    model_dir = MODELS_DIR / f"district_{district_id}"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{model_name}{suffix}"


def get_prediction_window(district_id: int) -> int:
    # Luôn trả về 24 — giữ để tương thích API nhưng có thể mở rộng theo district sau
    return 24


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame["hour"] = frame["time"].dt.hour
    frame["day"] = frame["time"].dt.day
    frame["month"] = frame["time"].dt.month
    # Cyclic encoding: tránh việc model xem hour=23 và hour=0 là xa nhau
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
    return frame


def resample_weather_data(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    if df.empty:
        return df.copy()

    frame = df.copy()
    frame["time"] = pd.to_datetime(frame["time"])
    frame["time"] = frame["time"].dt.floor(freq)

    aggregation = {
        "temperature": "mean",
        "humidity": "mean",
        "pressure": "mean",
        "wind_speed": "mean",
        "wind_direction": "mean",
        "precipitation": "sum",
        "cloudcover": "mean",
    }

    group_columns = ["district_id", "time"]
    if "district" in frame.columns:
        aggregation["district"] = "last"
    if "ingest_time" in frame.columns:
        aggregation["ingest_time"] = "max"

    available_aggregation = {column: method for column, method in aggregation.items() if column in frame.columns}

    frame = (
        frame.groupby(group_columns, as_index=False)
        .agg(available_aggregation)
        .sort_values(["district_id", "time"])
        .reset_index(drop=True)
    )

    return frame


def build_lstm_sequences(values: np.ndarray, look_back: int) -> tuple[np.ndarray, np.ndarray]:
    x_values = []
    y_values = []

    for index in range(len(values) - look_back):
        x_values.append(values[index : index + look_back])
        y_values.append(values[index + look_back])

    return np.array(x_values), np.array(y_values)
