from __future__ import annotations

import json
import os
import sys
from datetime import timedelta

import pandas as pd
import psycopg2
import requests
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_CONFIG
from db.repository import fetch_best_models, fetch_latest_model_versions, fetch_model_versions, get_districts
from model.pipeline_utils import get_monitoring_state


st.set_page_config(
    page_title="Weather Monitoring Dashboard",
    page_icon="🌦️",
    layout="wide",
)


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f5f7fb 0%, #eef3f8 100%);
    }
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 1rem;
        background: linear-gradient(135deg, #102a43 0%, #1f4b99 55%, #2d6cdf 100%);
        color: white;
        box-shadow: 0 12px 30px rgba(16, 42, 67, 0.18);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        line-height: 1.1;
    }
    .hero p {
        margin: 0.45rem 0 0;
        opacity: 0.88;
        font-size: 0.96rem;
    }
    .section-label {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.78rem;
        font-weight: 700;
        color: #516173;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _connect():
    return psycopg2.connect(**DB_CONFIG)


@st.cache_data(ttl=60)
def load_weather_data(district_id: int | None, start_time: pd.Timestamp, end_time: pd.Timestamp) -> pd.DataFrame:
    conn = _connect()
    try:
        query = """
            SELECT
                w.time,
                w.district_id,
                d.name AS district,
                w.temperature,
                w.humidity,
                w.pressure,
                w.wind_speed,
                w.wind_direction,
                w.precipitation,
                w.cloudcover
            FROM weather_data w
            JOIN districts d ON w.district_id = d.id
            WHERE w.time BETWEEN %s AND %s
        """
        params: list[object] = [start_time.to_pydatetime(), end_time.to_pydatetime()]
        if district_id is not None:
            query += " AND w.district_id = %s"
            params.append(district_id)
        query += " ORDER BY w.time"
        return pd.read_sql(query, conn, params=params)
    finally:
        conn.close()


@st.cache_data(ttl=30)
def load_retrain_events(district_id: int | None, limit: int = 200) -> pd.DataFrame:
    conn = _connect()
    try:
        query = """
            SELECT
                r.triggered_at,
                r.retrained_at,
                r.district_id,
                d.name AS district,
                r.trigger_type,
                r.status,
                r.drift_level,
                r.drift_streak,
                r.mae_baseline,
                r.mae_current,
                r.mae_increase_ratio,
                r.retrain_triggered,
                r.triggered_by,
                r.retrain_run_id,
                r.previous_model_name,
                r.previous_version,
                r.new_version,
                r.promotion_delta_mae,
                r.promotion_delta_rmse,
                r.notes
            FROM retrain_events r
            JOIN districts d ON r.district_id = d.id
        """
        params: list[object] = []
        if district_id is not None:
            query += " WHERE r.district_id = %s"
            params.append(district_id)
        query += " ORDER BY r.triggered_at DESC LIMIT %s"
        params.append(limit)
        return pd.read_sql(query, conn, params=params)
    finally:
        conn.close()


@st.cache_data(ttl=30)
def load_latest_retrain_events(district_id: int | None = None) -> pd.DataFrame:
    conn = _connect()
    try:
        query = """
            SELECT DISTINCT ON (r.district_id)
                r.district_id,
                d.name AS district,
                r.triggered_at,
                r.retrained_at,
                r.trigger_type,
                r.status,
                r.drift_level,
                r.drift_streak,
                r.mae_baseline,
                r.mae_current,
                r.mae_increase_ratio,
                r.previous_model_name,
                r.previous_version,
                r.new_version,
                r.promotion_delta_mae,
                r.promotion_delta_rmse,
                r.notes
            FROM retrain_events r
            JOIN districts d ON r.district_id = d.id
        """
        params: list[object] = []
        if district_id is not None:
            query += " WHERE r.district_id = %s"
            params.append(district_id)
        query += " ORDER BY r.district_id, r.triggered_at DESC"
        return pd.read_sql(query, conn, params=params)
    finally:
        conn.close()


@st.cache_data(ttl=30)
def load_model_versions(district_id: int | None = None) -> pd.DataFrame:
    return fetch_model_versions(district_id)


@st.cache_data(ttl=30)
def load_latest_model_versions(district_id: int | None = None) -> pd.DataFrame:
    return fetch_latest_model_versions(district_id)


@st.cache_data(ttl=30)
def load_latest_drift_metrics(district_id: int | None = None) -> pd.DataFrame:
    conn = _connect()
    try:
        query = """
            SELECT DISTINCT ON (district_id, model_name)
                id,
                created_at,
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
            FROM drift_metrics
        """
        params: list[object] = []
        if district_id is not None:
            query += " WHERE district_id = %s"
            params.append(district_id)
        query += " ORDER BY district_id, model_name, created_at DESC"
        return pd.read_sql(query, conn, params=params)
    finally:
        conn.close()


@st.cache_data(ttl=30)
def load_best_models() -> pd.DataFrame:
    return fetch_best_models()


def _latest_weather_time(district_id: int | None) -> pd.Timestamp:
    conn = _connect()
    try:
        query = "SELECT MAX(time) AS max_time FROM weather_data"
        params: list[object] = []
        if district_id is not None:
            query += " WHERE district_id = %s"
            params.append(district_id)
        df = pd.read_sql(query, conn, params=params)
        if df.empty or pd.isna(df.loc[0, "max_time"]):
            return pd.Timestamp.utcnow().tz_localize(None)
        return pd.to_datetime(df.loc[0, "max_time"]).tz_localize(None)
    finally:
        conn.close()


def _parse_recent_temps(raw_text: str) -> list[float] | None:
    text = raw_text.strip()
    if not text:
        return None
    values = []
    for chunk in text.replace("\n", ",").split(","):
        part = chunk.strip()
        if not part:
            continue
        values.append(float(part))
    return values or None


def _render_stat_cards(best_models_df: pd.DataFrame, retrain_events_df: pd.DataFrame, drift_metrics_df: pd.DataFrame, monitoring_state: dict) -> None:
    columns = st.columns(4)
    with columns[0]:
        st.metric("Districts with champion", int(best_models_df["district_id"].nunique()) if not best_models_df.empty else 0)
    with columns[1]:
        st.metric("Latest drift rows", len(drift_metrics_df))
    with columns[2]:
        st.metric("Retrain events", len(retrain_events_df))
    with columns[3]:
        active_alerts = sum(1 for state in monitoring_state.values() if state.get("retrain_triggered")) if isinstance(monitoring_state, dict) else 0
        st.metric("Active retrain alerts", active_alerts)


def _render_overview_table(districts_df: pd.DataFrame, best_models_df: pd.DataFrame, latest_drift_df: pd.DataFrame, latest_retrain_df: pd.DataFrame, monitoring_state: dict) -> None:
    rows = []
    for _, district in districts_df.iterrows():
        district_id = int(district["id"])
        key = f"district:{district_id}"
        best_row = best_models_df[best_models_df["district_id"] == district_id]
        drift_row = latest_drift_df[latest_drift_df["district_id"] == district_id]
        retrain_row = latest_retrain_df[latest_retrain_df["district_id"] == district_id]
        state = monitoring_state.get(key, {}) if isinstance(monitoring_state, dict) else {}

        rows.append(
            {
                "district": district["name"],
                "champion": None if best_row.empty else best_row.iloc[0]["model_name"],
                "mae": None if best_row.empty else best_row.iloc[0]["mae"],
                "rmse": None if best_row.empty else best_row.iloc[0]["rmse"],
                "drift": state.get("drift_level") or (None if drift_row.empty else drift_row.iloc[0]["drift_level"]),
                "drift_score": state.get("drift_score") or (None if drift_row.empty else drift_row.iloc[0]["drift_score"]),
                "retrain": state.get("retrain_triggered") or (None if retrain_row.empty else retrain_row.iloc[0]["status"]),
                "major_streak": state.get("major_drift_streak"),
                "cooldown": state.get("retrain_cooldown_active"),
            }
        )

    overview_df = pd.DataFrame(rows)
    overview_df.index.name = None
    st.dataframe(overview_df, use_container_width=True)


def _render_champion_tab(best_models_df: pd.DataFrame, district_id: int | None) -> None:
    if best_models_df.empty:
        st.info("Chưa có champion nào trong bảng best_model.")
        return

    if district_id is not None:
        best_models_df = best_models_df[best_models_df["district_id"] == district_id]

    selected = st.selectbox(
        "Chọn district để xem champion",
        best_models_df["district_id"].tolist(),
        index=0 if not best_models_df.empty else None,
    )
    row = best_models_df[best_models_df["district_id"] == selected].iloc[0]
    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.metric("District", selected)
    with metric_cols[1]:
        st.metric("Champion", row["model_name"])
    with metric_cols[2]:
        st.metric("MAE", f"{float(row['mae']):.4f}" if pd.notna(row["mae"]) else "n/a")
    with metric_cols[3]:
        st.metric("RMSE", f"{float(row['rmse']):.4f}" if pd.notna(row["rmse"]) else "n/a")


def _render_drift_tab(drift_metrics_df: pd.DataFrame, district_id: int | None) -> None:
    if drift_metrics_df.empty:
        st.info("Chưa có drift metrics.")
        return

    if district_id is not None:
        drift_metrics_df = drift_metrics_df[drift_metrics_df["district_id"] == district_id]

    if drift_metrics_df.empty:
        st.info("Không có drift metrics cho district đang chọn.")
        return

    drift_metrics_df = drift_metrics_df.copy()
    drift_metrics_df["created_at"] = pd.to_datetime(drift_metrics_df["created_at"]).dt.tz_localize(None)
    drift_metrics_df = drift_metrics_df.sort_values("created_at")

    chart = drift_metrics_df.set_index("created_at")[["drift_score"]].fillna(0)
    st.line_chart(chart, use_container_width=True)

    latest_row = drift_metrics_df.iloc[-1]
    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.metric("Latest model", latest_row["model_name"])
    with stat_cols[1]:
        st.metric("Drift level", latest_row["drift_level"])
    with stat_cols[2]:
        st.metric("Drift score", f"{float(latest_row['drift_score']):.4f}" if pd.notna(latest_row["drift_score"]) else "n/a")
    with stat_cols[3]:
        st.metric("Detected", bool(latest_row["drift_detected"]))

    feature_details = latest_row.get("feature_details")
    if isinstance(feature_details, str):
        try:
            feature_details = json.loads(feature_details)
        except Exception:
            feature_details = {}

    if isinstance(feature_details, dict) and feature_details:
        feature_rows = []
        for feature_name, detail in feature_details.items():
            feature_rows.append(
                {
                    "feature": feature_name,
                    "psi": detail.get("psi"),
                    "level": detail.get("level"),
                    "baseline_mean": detail.get("baseline_mean"),
                    "recent_mean": detail.get("recent_mean"),
                }
            )
        feature_df = pd.DataFrame(feature_rows).sort_values("psi", ascending=False)
        feature_df.index.name = None
        st.dataframe(feature_df, use_container_width=True)


def _render_retrain_tab(retrain_events_df: pd.DataFrame) -> None:
    if retrain_events_df.empty:
        st.info("Chưa có retrain events.")
        return

    df = retrain_events_df.copy()
    for column in ["triggered_at", "retrained_at"]:
        df[column] = pd.to_datetime(df[column], errors="coerce").dt.tz_localize(None)

    df.index.name = None
    st.dataframe(df, use_container_width=True)

    status_counts = df.groupby(["status", "trigger_type"]).size().reset_index(name="count")
    st.bar_chart(status_counts.pivot_table(index="trigger_type", columns="status", values="count", aggfunc="sum").fillna(0), use_container_width=True)


def _render_lifecycle_tab(model_versions_df: pd.DataFrame, retrain_events_df: pd.DataFrame, district_id: int | None) -> None:
    st.markdown("### Champion / Challenger Lifecycle", unsafe_allow_html=True)

    if district_id is not None:
        model_versions_df = model_versions_df[model_versions_df["district_id"] == district_id]
        retrain_events_df = retrain_events_df[retrain_events_df["district_id"] == district_id]

    lifecycle_cols = st.columns(4)
    with lifecycle_cols[0]:
        st.metric("Model versions", len(model_versions_df))
    with lifecycle_cols[1]:
        st.metric("Champions", int(model_versions_df["is_champion"].sum()) if not model_versions_df.empty else 0)
    with lifecycle_cols[2]:
        st.metric("Retrain events", len(retrain_events_df))
    with lifecycle_cols[3]:
        st.metric("Promoted events", int((retrain_events_df["status"] == "promoted").sum()) if not retrain_events_df.empty else 0)

    if model_versions_df.empty:
        st.info("Chưa có model_versions.")
    else:
        mv = model_versions_df.copy()
        for column in ["created_at", "promoted_at"]:
            mv[column] = pd.to_datetime(mv[column], errors="coerce").dt.tz_localize(None)
        mv = mv.sort_values(["district_id", "created_at"], ascending=[True, False])
        st.dataframe(mv, use_container_width=True)

    if retrain_events_df.empty:
        st.info("Chưa có retrain events.")
    else:
        re = retrain_events_df.copy()
        for column in ["triggered_at", "retrained_at"]:
            re[column] = pd.to_datetime(re[column], errors="coerce").dt.tz_localize(None)
        st.dataframe(
            re[[
                "triggered_at",
                "retrained_at",
                "district",
                "trigger_type",
                "status",
                "previous_model_name",
                "previous_version",
                "new_version",
                "promotion_delta_mae",
                "promotion_delta_rmse",
                "notes",
            ]] if all(col in re.columns for col in ["previous_model_name", "previous_version", "new_version", "promotion_delta_mae", "promotion_delta_rmse"]) else re,
            use_container_width=True,
        )


def _render_api_tester(api_base_url: str, selected_district_id: int | None) -> None:
    st.markdown("<div class='section-label'>Prediction API Tester</div>", unsafe_allow_html=True)
    with st.form("api_tester_form"):
        c1, c2 = st.columns(2)
        with c1:
            district_id = st.number_input("district_id", min_value=1, value=int(selected_district_id or 1), step=1)
            mode = st.selectbox("Mode", ["realtime", "batch"])
        with c2:
            if mode == "batch":
                recent_hours = st.number_input("recent_hours", min_value=1, value=72, step=1)
                forecast_hours = st.number_input("forecast_hours", min_value=1, value=24, step=1)
            else:
                recent_hours = None
                forecast_hours = None

        if mode == "realtime":
            r1, r2, r3 = st.columns(3)
            with r1:
                humidity = st.number_input("humidity", value=82.0, step=0.1)
                wind_speed = st.number_input("wind_speed", value=2.5, step=0.1)
            with r2:
                pressure = st.number_input("pressure", value=1008.0, step=0.1)
                wind_direction = st.number_input("wind_direction", value=180.0, step=1.0)
            with r3:
                precipitation = st.number_input("precipitation", value=0.0, step=0.1)
                cloudcover = st.number_input("cloudcover", value=35.0, step=0.1)
            recent_temps_raw = st.text_input("recent_temps (comma separated)", "27.1,27.0,26.8,26.6,26.5,26.4,26.2,26.0")
        else:
            humidity = pressure = wind_speed = wind_direction = precipitation = cloudcover = None
            recent_temps_raw = None

        submitted = st.form_submit_button("Call /predict")

    if not submitted:
        return

    payload: dict[str, object] = {"district_id": int(district_id)}
    if mode == "batch":
        payload.update({"recent_hours": int(recent_hours), "forecast_hours": int(forecast_hours)})
    else:
        payload.update(
            {
                "humidity": float(humidity),
                "pressure": float(pressure),
                "wind_speed": float(wind_speed),
                "wind_direction": float(wind_direction),
                "precipitation": float(precipitation),
                "cloudcover": float(cloudcover),
                "recent_temps": _parse_recent_temps(recent_temps_raw or "") or [],
            }
        )

    try:
        response = requests.post(f"{api_base_url.rstrip('/')}/predict", json=payload, timeout=30)
        st.code(f"POST {api_base_url.rstrip('/')}/predict\n{json.dumps(payload, indent=2, ensure_ascii=False)}", language="json")
        if response.ok:
            st.success(f"HTTP {response.status_code}")
        else:
            st.error(f"HTTP {response.status_code}")
        try:
            st.json(response.json())
        except Exception:
            st.text(response.text)
    except Exception as exc:
        st.error(f"Request failed: {exc}")


def main() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Weather Monitoring Dashboard</h1>
            <p>Champion monitoring, PSI drift, retrain events, and API testing in one place.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    districts_df = get_districts()
    district_options = ["All districts"] + districts_df["name"].tolist()
    selected_district_name = st.sidebar.selectbox("District", district_options)

    selected_district_id = None
    if selected_district_name != "All districts":
        selected_district_id = int(districts_df.loc[districts_df["name"] == selected_district_name, "id"].iloc[0])

    api_base_url = st.sidebar.text_input("FastAPI base URL", "http://localhost:8000")
    st.sidebar.caption("Use this to test /predict directly from the dashboard.")

    latest_weather = _latest_weather_time(selected_district_id)
    start_default = latest_weather - timedelta(days=7)

    start_date = st.sidebar.date_input("Start date", start_default.date())
    end_date = st.sidebar.date_input("End date", latest_weather.date())

    start_time = pd.Timestamp(start_date)
    end_time = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    weather_df = load_weather_data(selected_district_id, start_time, end_time)
    best_models_df = load_best_models()
    model_versions_df = load_model_versions(selected_district_id)
    latest_model_versions_df = load_latest_model_versions(selected_district_id)
    drift_metrics_df = load_latest_drift_metrics(selected_district_id)
    retrain_events_df = load_retrain_events(selected_district_id)
    latest_retrain_df = load_latest_retrain_events(selected_district_id)
    monitoring_state = get_monitoring_state()

    _render_stat_cards(best_models_df, retrain_events_df, drift_metrics_df, monitoring_state)

    tabs = st.tabs(["System Overview", "Drift Monitoring", "Champion Monitoring", "Lifecycle", "Retrain Events", "Prediction API Tester"])

    with tabs[0]:
        st.markdown("<div class='section-label'>System Overview</div>", unsafe_allow_html=True)
        _render_overview_table(districts_df, best_models_df, drift_metrics_df, latest_retrain_df, monitoring_state)

    with tabs[1]:
        st.markdown("<div class='section-label'>Drift Monitoring</div>", unsafe_allow_html=True)
        _render_drift_tab(drift_metrics_df, selected_district_id)
        if not weather_df.empty:
            weather_plot = weather_df.set_index("time").sort_index()[["temperature", "humidity", "pressure"]]
            st.line_chart(weather_plot, use_container_width=True)

    with tabs[2]:
        st.markdown("<div class='section-label'>Champion Monitoring</div>", unsafe_allow_html=True)
        filtered_best = best_models_df.copy()
        if selected_district_id is not None and not filtered_best.empty:
            filtered_best = filtered_best[filtered_best["district_id"] == selected_district_id]
        if filtered_best.empty:
            st.info("Chưa có champion cho district đã chọn.")
        else:
            _render_champion_tab(filtered_best, selected_district_id)
            filtered_best.index.name = None
            st.dataframe(filtered_best, use_container_width=True)

    with tabs[3]:
        st.markdown("<div class='section-label'>Lifecycle</div>", unsafe_allow_html=True)
        _render_lifecycle_tab(model_versions_df, retrain_events_df, selected_district_id)
        if not latest_model_versions_df.empty:
            st.caption("Latest model_versions per district/registry")
            st.dataframe(latest_model_versions_df, use_container_width=True)

    with tabs[4]:
        st.markdown("<div class='section-label'>Retrain Events</div>", unsafe_allow_html=True)
        _render_retrain_tab(retrain_events_df)

    with tabs[5]:
        _render_api_tester(api_base_url, selected_district_id)


if __name__ == "__main__":
    main()
