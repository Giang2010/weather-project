from __future__ import annotations

from psycopg2.extras import Json
import pandas as pd
import psycopg2
from sqlalchemy import create_engine

from config import DB_CONFIG


def get_connection():
    return psycopg2.connect(**DB_CONFIG)

def get_engine():
    url = f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    return create_engine(url)


def get_districts() -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql("SELECT id, name FROM districts ORDER BY id", engine)


def get_district_id_by_name(name: str) -> int | None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM districts WHERE name = %s", (name,))
            row = cursor.fetchone()
            return row[0] if row else None
    finally:
        conn.close()


def get_latest_weather_time(district_id: int | None = None):
    engine = get_engine()
    query = "SELECT MAX(time) AS max_time FROM weather_data"
    params = None
    if district_id is not None:
        query += " WHERE district_id = %s"
        params = (district_id,)

    df = pd.read_sql(query, engine, params=params)
    if df.empty or pd.isna(df.loc[0, "max_time"]):
        return None
    return pd.to_datetime(df.loc[0, "max_time"])


def get_latest_prediction_time(district_id: int | None = None):
    engine = get_engine()
    query = "SELECT MAX(target_time) AS max_time FROM predictions"
    params = None
    if district_id is not None:
        query += " WHERE district_id = %s"
        params = (district_id,)

    df = pd.read_sql(query, engine, params=params)
    if df.empty or pd.isna(df.loc[0, "max_time"]):
        return None
    return pd.to_datetime(df.loc[0, "max_time"])


def mark_predictions_not_latest(
    district_id: int,
    model_name: str,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE predictions
                SET is_latest = FALSE
                WHERE district_id = %s
                  AND model_name = %s
                  AND is_latest = TRUE
                """,
                (district_id, model_name),
            )
        conn.commit()
    finally:
        conn.close()


def insert_prediction(
    predict_time,
    target_time,
    district_id: int,
    predicted_temp: float,
    model_name: str,
    is_latest: bool = True,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO predictions (
                    predict_time, target_time, district_id, predicted_temp, model_name, is_latest
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (predict_time, target_time, district_id, model_name)
                DO UPDATE SET
                    predicted_temp = EXCLUDED.predicted_temp,
                    is_latest = EXCLUDED.is_latest
                """,
                (predict_time, target_time, district_id, float(predicted_temp), model_name, bool(is_latest)),
            )
        conn.commit()
    finally:
        conn.close()


def insert_model_metric(
    model_name: str,
    district_id: int,
    mae: float | None,
    rmse: float | None,
    evaluated_from,
    evaluated_to,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO model_metrics (
                    model_name, district_id, mae, rmse, evaluated_from, evaluated_to
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (model_name, district_id, mae, rmse, evaluated_from, evaluated_to),
            )
        conn.commit()
    finally:
        conn.close()


def insert_retrain_event(
    district_id: int,
    trigger_type: str,
    model_name: str | None = None,
    trigger_model: str | None = None,
    champion_model: str | None = None,
    drift_level: str | None = None,
    drift_streak: int = 0,
    mae_baseline: float | None = None,
    mae_current: float | None = None,
    mae_increase_ratio: float | None = None,
    retrain_triggered: bool = False,
    status: str = "queued",
    evaluated_at=None,
    triggered_by: str | None = None,
    retrain_run_id: str | None = None,
    notes: str | None = None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO retrain_events (
                    district_id,
                    model_name,
                    trigger_model,
                    champion_model,
                    trigger_type,
                    drift_level,
                    drift_streak,
                    mae_baseline,
                    mae_current,
                    mae_increase_ratio,
                    retrain_triggered,
                    status,
                    evaluated_at,
                    triggered_by,
                    retrain_run_id,
                    notes
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    district_id,
                    model_name,
                    trigger_model,
                    champion_model,
                    trigger_type,
                    drift_level,
                    int(drift_streak),
                    mae_baseline,
                    mae_current,
                    mae_increase_ratio,
                    bool(retrain_triggered),
                    status,
                    evaluated_at,
                    triggered_by,
                    retrain_run_id,
                    notes,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def insert_or_update_retrain_queued_event(
    district_id: int,
    trigger_type: str,
    model_name: str | None = None,
    trigger_model: str | None = None,
    champion_model: str | None = None,
    drift_level: str | None = None,
    drift_streak: int = 0,
    mae_baseline: float | None = None,
    mae_current: float | None = None,
    mae_increase_ratio: float | None = None,
    retrain_triggered: bool = False,
    evaluated_at=None,
    triggered_by: str | None = None,
    retrain_run_id: str | None = None,
    notes: str | None = None,
) -> None:
    """Insert or update a queued retrain event to prevent duplicate queued rows.
    Checks if a 'queued' event exists for this district+trigger_type within last 30 min.
    If found, updates it; otherwise, inserts a new one.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Check for existing queued event within last 30 min
            cursor.execute(
                """
                SELECT id FROM retrain_events
                WHERE district_id = %s
                  AND trigger_type = %s
                  AND status = 'queued'
                  AND triggered_at > CURRENT_TIMESTAMP - INTERVAL '30 minutes'
                ORDER BY triggered_at DESC
                LIMIT 1
                """,
                (district_id, trigger_type),
            )
            existing_row = cursor.fetchone()

            if existing_row:
                # Update existing queued event
                existing_id = existing_row[0]
                cursor.execute(
                    """
                    UPDATE retrain_events
                    SET model_name = %s,
                        trigger_model = %s,
                        champion_model = %s,
                        drift_level = %s,
                        drift_streak = %s,
                        mae_baseline = %s,
                        mae_current = %s,
                        mae_increase_ratio = %s,
                        retrain_triggered = %s,
                        evaluated_at = %s,
                        triggered_by = %s,
                        retrain_run_id = %s,
                        notes = %s,
                        triggered_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                    """,
                    (
                        model_name,
                        trigger_model,
                        champion_model,
                        drift_level,
                        int(drift_streak),
                        mae_baseline,
                        mae_current,
                        mae_increase_ratio,
                        bool(retrain_triggered),
                        evaluated_at,
                        triggered_by,
                        retrain_run_id,
                        notes,
                        existing_id,
                    ),
                )
            else:
                # Insert new queued event
                cursor.execute(
                    """
                    INSERT INTO retrain_events (
                        district_id,
                        model_name,
                        trigger_model,
                        champion_model,
                        trigger_type,
                        drift_level,
                        drift_streak,
                        mae_baseline,
                        mae_current,
                        mae_increase_ratio,
                        retrain_triggered,
                        status,
                        evaluated_at,
                        triggered_by,
                        retrain_run_id,
                        notes
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        district_id,
                        model_name,
                        trigger_model,
                        champion_model,
                        trigger_type,
                        drift_level,
                        int(drift_streak),
                        mae_baseline,
                        mae_current,
                        mae_increase_ratio,
                        bool(retrain_triggered),
                        "queued",
                        evaluated_at,
                        triggered_by,
                        retrain_run_id,
                        notes,
                    ),
                )
            conn.commit()
    finally:
        conn.close()


def upsert_retrain_queue(
    district_id: int,
    reason: str,
    major_drift_streak: int = 0,
    mae_increase_ratio: float | None = None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO retrain_queue (
                    district_id,
                    reason,
                    major_drift_streak,
                    mae_increase_ratio,
                    queued_at
                ) VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (district_id)
                DO UPDATE SET
                    reason = EXCLUDED.reason,
                    major_drift_streak = EXCLUDED.major_drift_streak,
                    mae_increase_ratio = EXCLUDED.mae_increase_ratio,
                    queued_at = CURRENT_TIMESTAMP
                """,
                (district_id, reason, int(major_drift_streak), mae_increase_ratio),
            )
        conn.commit()
    finally:
        conn.close()


def delete_retrain_queue(district_id: int) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM retrain_queue WHERE district_id = %s", (district_id,))
        conn.commit()
    finally:
        conn.close()


def fetch_retrain_queue(limit: int = 200) -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql(
        "SELECT * FROM retrain_queue ORDER BY queued_at ASC LIMIT %s",
        engine,
        params=(limit,),
    )


def mark_latest_retrain_event(
    district_id: int,
    status: str,
    retrained_at=None,
    notes: str | None = None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE retrain_events
                SET status = %s,
                    retrained_at = COALESCE(%s, retrained_at),
                    notes = COALESCE(%s, notes)
                WHERE id = (
                    SELECT id
                    FROM retrain_events
                    WHERE district_id = %s
                    ORDER BY triggered_at DESC
                    LIMIT 1
                )
                """,
                (status, retrained_at, notes, district_id),
            )
        conn.commit()
    finally:
        conn.close()


def update_latest_retrain_event_with_promotion(
    district_id: int,
    previous_model_name: str | None,
    previous_version: str | None,
    new_version: str | None,
    promotion_delta_mae: float | None,
    promotion_delta_rmse: float | None,
    status: str | None = None,
    notes: str | None = None,
):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE retrain_events
                SET previous_model_name = COALESCE(%s, previous_model_name),
                    previous_version = COALESCE(%s, previous_version),
                    new_version = COALESCE(%s, new_version),
                    promotion_delta_mae = COALESCE(%s, promotion_delta_mae),
                    promotion_delta_rmse = COALESCE(%s, promotion_delta_rmse),
                    status = COALESCE(%s, status),
                    notes = COALESCE(%s, notes)
                WHERE id = (
                    SELECT id
                    FROM retrain_events
                    WHERE district_id = %s
                    ORDER BY triggered_at DESC
                    LIMIT 1
                )
                """,
                (
                    previous_model_name,
                    previous_version,
                    new_version,
                    promotion_delta_mae,
                    promotion_delta_rmse,
                    status,
                    notes,
                    district_id,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def count_completed_retrains_in_24h(district_id: int) -> int:
    """Count how many retrain cycles completed in last 24 hours for this district."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*) as cnt
                FROM retrain_events
                WHERE district_id = %s
                  AND status IN ('retrained', 'failed_validation')
                  AND retrained_at > CURRENT_TIMESTAMP - INTERVAL '24 hours'
                """,
                (district_id,),
            )
            row = cursor.fetchone()
            return int(row[0]) if row else 0
    finally:
        conn.close()


def insert_retrain_alert_event(
    district_id: int,
    reason: str,
    notes: str | None = None,
) -> None:
    """Insert alert event when retrain limit exceeded or other alerts triggered."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO retrain_events (
                    district_id,
                    trigger_type,
                    status,
                    notes
                ) VALUES (%s, %s, %s, %s)
                """,
                (district_id, reason, "alert", notes),
            )
        conn.commit()
    finally:
        conn.close()


def insert_drift_metric(
    model_name: str,
    district_id: int,
    drift_detected: bool,
    drift_level: str,
    drift_score: float | None,
    recent_hours: int,
    recent_window_start,
    recent_window_end,
    baseline_snapshot_path: str | None,
    feature_details: dict | None,
    message: str | None = None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO drift_metrics (
                    model_name,
                    district_id,
                    drift_detected,
                    drift_level,
                    drift_score,
                    recent_hours,
                    recent_window_start,
                    recent_window_end,
                    baseline_snapshot_path,
                    feature_details,
                    message
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    model_name,
                    district_id,
                    bool(drift_detected),
                    drift_level,
                    drift_score,
                    int(recent_hours),
                    recent_window_start,
                    recent_window_end,
                    baseline_snapshot_path,
                    Json(feature_details or {}),
                    message,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def fetch_drift_metrics(district_id: int | None = None, limit: int = 200) -> pd.DataFrame:
    engine = get_engine()
    query = "SELECT * FROM drift_metrics"
    params: list[object] = []
    if district_id is not None:
        query += " WHERE district_id = %s"
        params.append(district_id)

    query += " ORDER BY created_at DESC LIMIT %s"
    params.append(limit)
    return pd.read_sql(query, engine, params=tuple(params))


def fetch_best_model(district_id: int) -> dict | None:
    engine = get_engine()
    df = pd.read_sql(
        """
        SELECT district_id, model_name, mae, rmse
        FROM best_model
        WHERE district_id = %s
        """,
        engine,
        params=(district_id,),
    )
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def upsert_best_model(district_id: int, model_name: str, mae: float | None, rmse: float | None) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO best_model (district_id, model_name, mae, rmse, updated_at)
                VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (district_id)
                DO UPDATE SET
                    model_name = EXCLUDED.model_name,
                    mae = EXCLUDED.mae,
                    rmse = EXCLUDED.rmse,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (district_id, model_name, mae, rmse),
            )
        conn.commit()
    finally:
        conn.close()


def insert_model_version(
    district_id: int,
    registry_name: str,
    version: int,
    model_type: str | None,
    run_id: str | None,
    mae: float | None,
    rmse: float | None,
    source: str | None = None,
    is_champion: bool = False,
    promoted_at=None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO model_versions (
                    district_id,
                    registry_name,
                    version,
                    model_type,
                    run_id,
                    mae,
                    rmse,
                    is_champion,
                    source,
                    created_at,
                    promoted_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, %s)
                ON CONFLICT (registry_name, version)
                DO UPDATE SET
                    district_id = EXCLUDED.district_id,
                    model_type = EXCLUDED.model_type,
                    run_id = EXCLUDED.run_id,
                    mae = EXCLUDED.mae,
                    rmse = EXCLUDED.rmse,
                    is_champion = EXCLUDED.is_champion,
                    source = EXCLUDED.source,
                    promoted_at = COALESCE(EXCLUDED.promoted_at, model_versions.promoted_at)
                """,
                (
                    int(district_id),
                    registry_name,
                    int(version),
                    model_type,
                    run_id,
                    mae,
                    rmse,
                    bool(is_champion),
                    source,
                    promoted_at,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def set_model_version_champion(
    district_id: int,
    registry_name: str,
    version: int,
    promoted_at=None,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE model_versions
                SET is_champion = FALSE
                WHERE district_id = %s
                  AND registry_name = %s
                """,
                (int(district_id), registry_name),
            )
            cursor.execute(
                """
                UPDATE model_versions
                SET is_champion = TRUE,
                    promoted_at = COALESCE(%s, promoted_at)
                WHERE district_id = %s
                  AND registry_name = %s
                  AND version = %s
                """,
                (promoted_at, int(district_id), registry_name, int(version)),
            )
        conn.commit()
    finally:
        conn.close()


def fetch_model_versions(district_id: int | None = None, limit: int = 500) -> pd.DataFrame:
    engine = get_engine()
    query = """
        SELECT
            mv.id,
            mv.district_id,
            d.name AS district,
            mv.registry_name,
            mv.version,
            mv.model_type,
            mv.run_id,
            mv.mae,
            mv.rmse,
            mv.is_champion,
            mv.source,
            mv.created_at,
            mv.promoted_at
        FROM model_versions mv
        JOIN districts d ON mv.district_id = d.id
    """
    params: list[object] = []
    if district_id is not None:
        query += " WHERE mv.district_id = %s"
        params.append(district_id)
    query += " ORDER BY mv.created_at DESC LIMIT %s"
    params.append(limit)
    return pd.read_sql(query, engine, params=tuple(params))


def fetch_latest_model_versions(district_id: int | None = None) -> pd.DataFrame:
    engine = get_engine()
    query = """
        SELECT DISTINCT ON (mv.district_id, mv.registry_name)
            mv.id,
            mv.district_id,
            d.name AS district,
            mv.registry_name,
            mv.version,
            mv.model_type,
            mv.run_id,
            mv.mae,
            mv.rmse,
            mv.is_champion,
            mv.source,
            mv.created_at,
            mv.promoted_at
        FROM model_versions mv
        JOIN districts d ON mv.district_id = d.id
    """
    params: list[object] = []
    if district_id is not None:
        query += " WHERE mv.district_id = %s"
        params.append(district_id)
    query += " ORDER BY mv.district_id, mv.registry_name, mv.version DESC, mv.created_at DESC"
    return pd.read_sql(query, engine, params=tuple(params))


def fetch_best_models() -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql("SELECT * FROM best_model ORDER BY district_id", engine)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Training State - Database-backed (replaces JSON training_state.json)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def fetch_training_state(model_name: str | None = None, district_id: int | None = None) -> pd.DataFrame:
    engine = get_engine()
    query = """
        SELECT
            model_name,
            district_id,
            mode,
            rows,
            mae,
            latest_timestamp,
            last_trained_at,
            updated_at,
            created_at
        FROM training_state
    """
    params: list[object] = []
    conditions: list[str] = []

    if model_name is not None:
        conditions.append("model_name = %s")
        params.append(model_name)

    if district_id is not None:
        conditions.append("district_id = %s")
        params.append(district_id)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY district_id, model_name"
    return pd.read_sql(query, engine, params=tuple(params))


def upsert_training_state(
    model_name: str,
    district_id: int,
    latest_timestamp,
    mae: float | None,
    row_count: int,
    mode: str,
) -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO training_state (
                    model_name,
                    district_id,
                    mode,
                    rows,
                    mae,
                    latest_timestamp,
                    last_trained_at,
                    updated_at,
                    created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, COALESCE(%s, CURRENT_TIMESTAMP), CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT (model_name, district_id)
                DO UPDATE SET
                    mode = EXCLUDED.mode,
                    rows = EXCLUDED.rows,
                    mae = EXCLUDED.mae,
                    latest_timestamp = EXCLUDED.latest_timestamp,
                    last_trained_at = COALESCE(EXCLUDED.last_trained_at, training_state.last_trained_at),
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    model_name,
                    int(district_id),
                    mode,
                    int(row_count),
                    None if mae is None or pd.isna(mae) else float(mae),
                    latest_timestamp,
                    latest_timestamp,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def fetch_training_state_snapshot() -> dict:
    df = fetch_training_state()
    if df.empty:
        return {}

    models_state: dict[str, dict] = {}
    last_trained_at: dict[str, str] = {}

    for _, row in df.iterrows():
        key = f"{row['model_name']}:{int(row['district_id'])}"
        latest_timestamp = None if pd.isna(row["latest_timestamp"]) else pd.to_datetime(row["latest_timestamp"]).isoformat()
        last_trained = None if pd.isna(row["last_trained_at"]) else pd.to_datetime(row["last_trained_at"]).isoformat()

        rows_value = 0 if pd.isna(row["rows"]) else int(row["rows"])

        models_state[key] = {
            "model_name": row["model_name"],
            "district_id": int(row["district_id"]),
            "mode": row["mode"],
            "rows": rows_value,
            "mae": None if pd.isna(row["mae"]) else float(row["mae"]),
            "latest_timestamp": latest_timestamp,
            "last_trained_at": last_trained,
        }

        if last_trained is not None:
            last_trained_at[key] = last_trained

    return {"models": models_state, "last_trained_at": last_trained_at}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Monitoring State - Database-backed (replaces JSON training_state.json)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def fetch_monitoring_state(district_id: int) -> dict | None:
    """Fetch current monitoring state from database for a district."""
    engine = get_engine()
    df = pd.read_sql(
        """
        SELECT 
            district_id,
            major_drift_streak,
            last_drift_detected,
            last_drift_level,
            last_drift_score,
            last_mae,
            mae_baseline,
            mae_increase_ratio,
            retrain_triggered,
            retrain_cooldown_active,
            retrain_cooldown_until,
            last_retrained_at,
            last_retrain_status,
            last_retrain_reason,
            champion_model,
            last_evaluated_at,
            trigger_type
        FROM monitoring_state
        WHERE district_id = %s
        """,
        engine,
        params=(district_id,),
    )
    
    if df.empty:
        return None
    
    row = df.iloc[0]
    return {
        "district_id": int(row["district_id"]),
        "major_drift_streak": int(row["major_drift_streak"] or 0),
        "last_drift_detected": bool(row["last_drift_detected"]),
        "last_drift_level": str(row["last_drift_level"] or "none"),
        "last_drift_score": float(row["last_drift_score"]) if pd.notna(row["last_drift_score"]) else None,
        "last_mae": float(row["last_mae"]) if pd.notna(row["last_mae"]) else None,
        "mae_baseline": float(row["mae_baseline"]) if pd.notna(row["mae_baseline"]) else None,
        "mae_increase_ratio": float(row["mae_increase_ratio"]) if pd.notna(row["mae_increase_ratio"]) else None,
        "retrain_triggered": bool(row["retrain_triggered"]),
        "retrain_cooldown_active": bool(row["retrain_cooldown_active"]),
        "retrain_cooldown_until": None if pd.isna(row["retrain_cooldown_until"]) else row["retrain_cooldown_until"].isoformat(),
        "last_retrained_at": None if pd.isna(row["last_retrained_at"]) else row["last_retrained_at"].isoformat(),
        "last_retrain_status": str(row["last_retrain_status"] or "none"),
        "last_retrain_reason": row["last_retrain_reason"],
        "champion_model": row["champion_model"],
        "last_evaluated_at": None if pd.isna(row["last_evaluated_at"]) else row["last_evaluated_at"].isoformat(),
        "trigger_type": str(row["trigger_type"] or "none"),
    }


def upsert_monitoring_state(district_id: int, state: dict) -> None:
    """Insert or update monitoring state in database."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO monitoring_state (
                    district_id,
                    major_drift_streak,
                    last_drift_detected,
                    last_drift_level,
                    last_drift_score,
                    last_mae,
                    mae_baseline,
                    mae_increase_ratio,
                    retrain_triggered,
                    retrain_cooldown_active,
                    retrain_cooldown_until,
                    last_retrained_at,
                    last_retrain_status,
                    last_retrain_reason,
                    champion_model,
                    last_evaluated_at,
                    trigger_type,
                    created_at,
                    updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT (district_id)
                DO UPDATE SET
                    major_drift_streak = EXCLUDED.major_drift_streak,
                    last_drift_detected = EXCLUDED.last_drift_detected,
                    last_drift_level = EXCLUDED.last_drift_level,
                    last_drift_score = EXCLUDED.last_drift_score,
                    last_mae = EXCLUDED.last_mae,
                    mae_baseline = EXCLUDED.mae_baseline,
                    mae_increase_ratio = EXCLUDED.mae_increase_ratio,
                    retrain_triggered = EXCLUDED.retrain_triggered,
                    retrain_cooldown_active = EXCLUDED.retrain_cooldown_active,
                    retrain_cooldown_until = EXCLUDED.retrain_cooldown_until,
                    last_retrained_at = EXCLUDED.last_retrained_at,
                    last_retrain_status = EXCLUDED.last_retrain_status,
                    last_retrain_reason = EXCLUDED.last_retrain_reason,
                    champion_model = EXCLUDED.champion_model,
                    last_evaluated_at = EXCLUDED.last_evaluated_at,
                    trigger_type = EXCLUDED.trigger_type,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    district_id,
                    int(state.get("major_drift_streak", 0)),
                    bool(state.get("last_drift_detected", False)),
                    state.get("last_drift_level", "none"),
                    state.get("last_drift_score"),
                    state.get("last_mae"),
                    state.get("mae_baseline"),
                    state.get("mae_increase_ratio"),
                    bool(state.get("retrain_triggered", False)),
                    bool(state.get("retrain_cooldown_active", False)),
                    state.get("retrain_cooldown_until"),
                    state.get("last_retrained_at"),
                    state.get("last_retrain_status", "none"),
                    state.get("last_retrain_reason"),
                    state.get("champion_model"),
                    state.get("last_evaluated_at"),
                    state.get("trigger_type", "none"),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def get_all_monitoring_states() -> dict:
    """Fetch all monitoring states as dict keyed by 'district:N'."""
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM monitoring_state ORDER BY district_id", engine)
    
    result = {}
    for _, row in df.iterrows():
        district_id = int(row["district_id"])
        result[f"district:{district_id}"] = {
            "district_id": district_id,
            "major_drift_streak": int(row["major_drift_streak"] or 0),
            "last_drift_detected": bool(row["last_drift_detected"]),
            "last_drift_level": str(row["last_drift_level"] or "none"),
            "last_drift_score": float(row["last_drift_score"]) if pd.notna(row["last_drift_score"]) else None,
            "last_mae": float(row["last_mae"]) if pd.notna(row["last_mae"]) else None,
            "mae_baseline": float(row["mae_baseline"]) if pd.notna(row["mae_baseline"]) else None,
            "mae_increase_ratio": float(row["mae_increase_ratio"]) if pd.notna(row["mae_increase_ratio"]) else None,
            "retrain_triggered": bool(row["retrain_triggered"]),
            "retrain_cooldown_active": bool(row["retrain_cooldown_active"]),
            "retrain_cooldown_until": None if pd.isna(row["retrain_cooldown_until"]) else row["retrain_cooldown_until"].isoformat(),
            "last_retrained_at": None if pd.isna(row["last_retrained_at"]) else row["last_retrained_at"].isoformat(),
            "last_retrain_status": str(row["last_retrain_status"] or "none"),
            "last_retrain_reason": row["last_retrain_reason"],
            "champion_model": row["champion_model"],
            "last_evaluated_at": None if pd.isna(row["last_evaluated_at"]) else row["last_evaluated_at"].isoformat(),
            "trigger_type": str(row["trigger_type"] or "none"),
        }
    
    return result


def clear_monitoring_trigger(
    district_id: int,
    last_retrain_status: str = "promoted",
    last_retrain_reason: str | None = "Retrain completed and monitoring reset.",
) -> None:
    """Clear retrain trigger after retrain completes and record the outcome."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE monitoring_state
                SET retrain_triggered = FALSE,
                    retrain_cooldown_active = TRUE,
                    retrain_cooldown_until = CURRENT_TIMESTAMP + INTERVAL '24 hours',
                    last_retrained_at = CURRENT_TIMESTAMP,
                    last_retrain_status = %s,
                    last_retrain_reason = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE district_id = %s
                """,
                (last_retrain_status, last_retrain_reason, district_id),
            )
        conn.commit()
    finally:
        conn.close()
