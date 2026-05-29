from __future__ import annotations

import numpy as np
import pandas as pd

from db.load_data import load_data
from db.repository import get_latest_weather_time
from model.pipeline_utils import get_dataset_snapshot_path, resample_weather_data


DRIFT_COLUMNS = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
    "precipitation",
    "cloudcover",
]

PSI_MINOR_THRESHOLD = 0.10
PSI_MAJOR_THRESHOLD = 0.25
# Ngưỡng mẫu tối thiểu để đảm bảo ý nghĩa thống kê (Tránh nhiễu khi Recent quá ít)
MIN_RECENT_SAMPLES = 100
# Giới hạn Baseline để tránh sample imbalance quá lớn (max 20k rows)
MAX_BASELINE_SAMPLES = 20000
DEFAULT_DRIFT_HOURS = 168
DEFAULT_BASELINE_HOURS = 720


def _psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float | None:
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()

    if expected.empty or actual.empty:
        return None

    if expected.nunique() < 2 or actual.nunique() < 2:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(expected.quantile(quantiles).to_numpy())
    if len(breakpoints) < 3:
        return 0.0

    lower = breakpoints[0] - 1e-9
    upper = breakpoints[-1] + 1e-9
    expected_binned = pd.cut(expected.clip(lower=lower, upper=upper), bins=breakpoints, include_lowest=True)
    actual_binned = pd.cut(actual.clip(lower=lower, upper=upper), bins=breakpoints, include_lowest=True)

    expected_dist = expected_binned.value_counts(normalize=True, sort=False)
    actual_dist = actual_binned.value_counts(normalize=True, sort=False)

    psi_value = 0.0
    for bucket in expected_dist.index:
        expected_ratio = float(expected_dist.get(bucket, 0.0))
        actual_ratio = float(actual_dist.get(bucket, 0.0))

        if expected_ratio == 0.0 and actual_ratio == 0.0:
            continue

        expected_ratio = max(expected_ratio, 1e-6)
        actual_ratio = max(actual_ratio, 1e-6)
        psi_value += (actual_ratio - expected_ratio) * np.log(actual_ratio / expected_ratio)

    return float(psi_value)


def _drift_label(score: float) -> str:
    if score >= PSI_MAJOR_THRESHOLD:
        return "major"
    if score >= PSI_MINOR_THRESHOLD:
        return "minor"
    return "stable"


def _load_snapshot_baseline(model_name: str, district_id: int) -> tuple[pd.DataFrame | None, str | None]:
    snapshot_path = get_dataset_snapshot_path(model_name, district_id, pd.Timestamp.utcnow())
    snapshot_folder = snapshot_path.parent
    if not snapshot_folder.exists():
        return None, None

    snapshot_files = sorted(snapshot_folder.glob("snapshot_*.parquet"))
    if not snapshot_files:
        return None, None

    latest_snapshot_path = snapshot_files[-1]
    return pd.read_parquet(latest_snapshot_path), str(latest_snapshot_path)


def _load_rolling_baseline(
    district_id: int,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
) -> tuple[pd.DataFrame | None, str | None]:
    baseline_df = load_data(since=baseline_start, until=baseline_end, district_id=district_id)
    if baseline_df.empty:
        return None, None

    baseline_label = (
        f"rolling_window:{baseline_start.isoformat()}__to__{baseline_end.isoformat()}"
    )
    return baseline_df, baseline_label


def detect_drift_for_district(
    district_id: int,
    model_name: str,
    recent_hours: int = DEFAULT_DRIFT_HOURS,
    baseline_hours: int = DEFAULT_BASELINE_HOURS,
) -> dict:
    latest_weather_time = get_latest_weather_time(district_id)
    if latest_weather_time is None:
        return {
            "district_id": district_id,
            "model_name": model_name,
            "drift_detected": False,
            "drift_level": "unknown",
            "drift_score": None,
            "feature_details": {},
            "baseline_snapshot_path": None,
            "recent_window_start": None,
            "recent_window_end": None,
            "message": "No recent weather data available.",
        }

    recent_start = latest_weather_time - pd.Timedelta(hours=recent_hours)
    baseline_end = recent_start - pd.Timedelta(hours=1)
    baseline_start = baseline_end - pd.Timedelta(hours=baseline_hours - 1)

    recent_df = load_data(since=recent_start, until=latest_weather_time, district_id=district_id)
    if recent_df.empty:
        return {
            "district_id": district_id,
            "model_name": model_name,
            "drift_detected": False,
            "drift_level": "unknown",
            "drift_score": None,
            "feature_details": {},
            "baseline_snapshot_path": None,
            "recent_window_start": recent_start,
            "recent_window_end": latest_weather_time,
            "message": "No recent window available.",
        }

    baseline_df, baseline_source = _load_rolling_baseline(district_id, baseline_start, baseline_end)
    if baseline_df is None or baseline_df.empty:
        baseline_df, baseline_source = _load_snapshot_baseline(model_name, district_id)
        if baseline_df is None or baseline_df.empty:
            return {
                "district_id": district_id,
                "model_name": model_name,
                "drift_detected": False,
                "drift_level": "unknown",
                "drift_score": None,
                "feature_details": {},
                "baseline_snapshot_path": None,
                "recent_window_start": recent_start,
                "recent_window_end": latest_weather_time,
                "message": "No baseline data available.",
            }

    # Đảm bảo cả hai đều được resample theo giờ để đồng nhất "hệ quy chiếu"
    baseline_df = resample_weather_data(baseline_df, freq="h")
    recent_df = resample_weather_data(recent_df, freq="h")

    # --- PRODUCTION-GRADE SAMPLING & THRESHOLDING ---
    # 1. Kiểm tra mẫu tối thiểu của Recent Window
    if len(recent_df) < MIN_RECENT_SAMPLES:
        return {
            "district_id": district_id,
            "model_name": model_name,
            "drift_detected": False,
            "drift_level": "insufficient_data",
            "drift_score": 0.0,
            "feature_details": {},
            "baseline_snapshot_path": baseline_source,
            "recent_window_start": recent_start,
            "recent_window_end": latest_weather_time,
            "message": f"Recent samples ({len(recent_df)}) < threshold ({MIN_RECENT_SAMPLES}). Skipping drift detection.",
        }

    # 2. Downsample Baseline để giảm Sample Imbalance (giúp PSI ổn định hơn)
    if len(baseline_df) > MAX_BASELINE_SAMPLES:
        baseline_df = baseline_df.sample(n=MAX_BASELINE_SAMPLES, random_state=42)

    # DEBUG: In thông số thống kê để tìm nguyên nhân PSI đột biến
    print(f"\n--- DEBUG DRIFT [{model_name}] District {district_id} ---")
    print(f"Baseline Window ({baseline_source}):\n{baseline_df[DRIFT_COLUMNS].describe().loc[['mean', 'std', 'min', 'max']]}")
    print(f"Recent Window ({recent_hours}h):\n{recent_df[DRIFT_COLUMNS].describe().loc[['mean', 'std', 'min', 'max']]}")
    print(f"Shapes: Baseline={baseline_df.shape}, Recent={recent_df.shape}")
    print("-" * 40)

    feature_details: dict[str, dict[str, float | str | None]] = {}
    psi_scores: list[float] = []

    for column in DRIFT_COLUMNS:
        if column not in baseline_df.columns or column not in recent_df.columns:
            continue

        score = _psi(baseline_df[column], recent_df[column])
        if score is None:
            continue

        psi_scores.append(score)
        feature_details[column] = {
            "psi": float(score),
            "level": _drift_label(score),
        }

    if not psi_scores:
        return {
            "district_id": district_id,
            "model_name": model_name,
            "drift_detected": False,
            "drift_level": "unknown",
            "drift_score": None,
            "feature_details": feature_details,
            "baseline_snapshot_path": baseline_source,
            "recent_window_start": recent_start,
            "recent_window_end": latest_weather_time,
            "message": "No comparable drift features found.",
        }

    aggregate_score = float(np.mean(psi_scores))
    drift_detected = any(score >= PSI_MAJOR_THRESHOLD for score in psi_scores)
    if not drift_detected:
        drift_detected = aggregate_score >= PSI_MINOR_THRESHOLD

    return {
        "district_id": district_id,
        "model_name": model_name,
        "drift_detected": drift_detected,
        "drift_level": _drift_label(aggregate_score),
        "drift_score": aggregate_score,
        "feature_details": feature_details,
        "baseline_snapshot_path": baseline_source,
        "recent_window_start": recent_start,
        "recent_window_end": latest_weather_time,
        "message": "ok",
    }