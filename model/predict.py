import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.keras
import mlflow.xgboost
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CHAMPION_MAE_MARGIN
from db.load_data import load_data
from db.repository import (
	fetch_best_model,
	fetch_model_versions,
	get_districts,
	get_engine,
	get_latest_weather_time,
	insert_prediction,
	mark_predictions_not_latest,
	upsert_best_model,
)
from model.pipeline_utils import (
	add_time_features,
	ensure_models_dir,
	get_mlflow_tracking_uri,
	resample_weather_data,
)

FEATURES = [
	"humidity", "pressure", "wind_speed", "wind_direction",
	"precipitation", "cloudcover",
	"hour", "day", "month",
	"hour_sin", "hour_cos",
	"temperature_lag_1",
	"temperature_lag_2",
	"temperature_lag_3",
	"temperature_lag_6",
	"temperature_lag_24",
	"temperature_lag_48",
]

LOOK_BACK = 48
LOCAL_MODELS_DIR = Path("saved_models")


def _get_latest_metric_rows_for_district(district_id: int) -> pd.DataFrame:
	engine = get_engine()
	return pd.read_sql(
		"""
		SELECT DISTINCT ON (model_name)
			model_name,
			mae,
			rmse,
			evaluated_at
		FROM model_metrics
		WHERE district_id = %s
		ORDER BY model_name, evaluated_at DESC
		""",
		engine,
		params=(district_id,),
	)


def _local_artifact_paths(district_id: int, model_name: str) -> dict:
	base_dir = LOCAL_MODELS_DIR / f"district_{district_id}"
	if model_name == "xgb":
		return {"model_path": base_dir / "xgb.pkl"}
	if model_name == "lstm":
		return {"model_path": base_dir / "lstm.keras", "scaler_path": base_dir / "scaler.pkl"}
	return {}


def _load_local_model(district_id: int, model_name: str):
	paths = _local_artifact_paths(district_id, model_name)
	model_path = paths.get("model_path")
	if model_path is None or not model_path.exists():
		raise RuntimeError(f"Missing local artifact for {model_name}_district_{district_id}: {model_path}")

	if model_name == "xgb":
		return joblib.load(model_path), None

	scaler_path = paths.get("scaler_path")
	if scaler_path is None or not scaler_path.exists():
		raise RuntimeError(f"Missing local scaler for {model_name}_district_{district_id}: {scaler_path}")

	scaler = joblib.load(scaler_path)
	lstm = load_model(str(model_path))
	return lstm, scaler


def _get_version_snapshot(district_id: int, model_name: str) -> pd.DataFrame:
	versions_df = fetch_model_versions(district_id)
	if versions_df.empty:
		return versions_df
	filtered = versions_df[versions_df["model_type"].astype(str).str.lower() == model_name.lower()].copy()
	return filtered


def _build_feature_row(temp_history: list, base_row: pd.Series, target_time: pd.Timestamp) -> dict:
	def get_lag(lag_hours: int) -> float:
		idx = len(temp_history) - lag_hours
		if idx >= 0:
			return float(temp_history[idx])
		return float(base_row["temperature"])

	return {
		"humidity": float(base_row["humidity"]),
		"pressure": float(base_row["pressure"]),
		"wind_speed": float(base_row["wind_speed"]),
		"wind_direction": float(base_row["wind_direction"]),
		"precipitation": float(base_row["precipitation"]),
		"cloudcover": float(base_row["cloudcover"]),
		"hour": int(target_time.hour),
		"day": int(target_time.day),
		"month": int(target_time.month),
		"hour_sin": float(np.sin(2 * np.pi * target_time.hour / 24)),
		"hour_cos": float(np.cos(2 * np.pi * target_time.hour / 24)),
		"temperature_lag_1": get_lag(1),
		"temperature_lag_2": get_lag(2),
		"temperature_lag_3": get_lag(3),
		"temperature_lag_6": get_lag(6),
		"temperature_lag_24": get_lag(24),
		"temperature_lag_48": get_lag(48),
		"target_time": target_time,
	}


def _resolve_prediction_model(district_id: int) -> dict:
	"""Resolve champion model from `best_model` and version details from `model_versions`.

	The serving decision stays in PostgreSQL, not MLflow alias state.
	"""

	def _print_champion_audit(
		district: int,
		kept_champion: str | None,
		candidate: str | None,
		prev_mae: float | None,
		candidate_mae: float | None,
		decision: str,
		champion_source: str,
	) -> None:
		print("[PREDICT][CHAMPION_AUDIT]")
		print(f"district={district}")
		print(f"kept_champion={kept_champion}")
		print(f"candidate={candidate}")
		print(f"prev_mae={prev_mae}")
		print(f"candidate_mae={candidate_mae}")
		print(f"margin={CHAMPION_MAE_MARGIN}")
		print(f"decision={decision}")
		print(f"champion_source={champion_source}")

	def _champion_version_row(model_name: str) -> pd.Series | None:
		versions_df = _get_version_snapshot(district_id, model_name)
		if versions_df.empty:
			return None
		champion_rows = versions_df[versions_df["is_champion"] == True]  # noqa: E712
		if not champion_rows.empty:
			return champion_rows.sort_values(["promoted_at", "created_at"], na_position="last").iloc[-1]
		return versions_df.sort_values(["version", "created_at"], na_position="last").iloc[-1]

	existing_champion = fetch_best_model(district_id)
	metric_rows = _get_latest_metric_rows_for_district(district_id)

	chosen: dict | None = None
	model_name: str | None = None
	champion_source = "db_best_model"
	version_row: pd.Series | None = None

	if existing_champion is not None:
		model_name = str(existing_champion["model_name"])
		version_row = _champion_version_row(model_name)
		if version_row is None and not metric_rows.empty:
			champion_source = "metric_promoted"
		else:
			champion_source = "db_best_model"
	else:
		if not metric_rows.empty:
			valid = metric_rows[metric_rows["mae"].notna()]
			if not valid.empty:
				best_row = valid.sort_values(["mae", "rmse"], na_position="last").iloc[0]
				model_name = str(best_row["model_name"])
				metric_mae = None if pd.isna(best_row["mae"]) else float(best_row["mae"])
				metric_rmse = None if pd.isna(best_row["rmse"]) else float(best_row["rmse"])
				upsert_best_model(district_id, model_name, metric_mae, metric_rmse)
				version_row = _champion_version_row(model_name)
				champion_source = "metric_promoted"

	if model_name is None:
		# Hard fallback: pick whichever local artifact exists, but do not invent a registry.
		local_xgb = _local_artifact_paths(district_id, "xgb").get("model_path")
		if local_xgb is not None and Path(local_xgb).exists():
			model_name = "xgb"
			champion_source = "fallback_local"
		else:
			local_lstm = _local_artifact_paths(district_id, "lstm").get("model_path")
			if local_lstm is not None and Path(local_lstm).exists():
				model_name = "lstm"
				champion_source = "fallback_local"
			else:
				raise RuntimeError(f"No valid models or metrics found for district {district_id}")

	registry_name = f"{model_name}_district_{district_id}"
	version_number = None if version_row is None or pd.isna(version_row.get("version")) else int(version_row["version"])
	run_id = None if version_row is None or pd.isna(version_row.get("run_id")) else str(version_row["run_id"])
	model_uri = None
	if version_number is not None:
		model_uri = f"models:/{registry_name}/{version_number}"
	else:
		client = MlflowClient()
		versions = client.search_model_versions(f"name='{registry_name}'")
		if versions:
			latest_v = max(versions, key=lambda version: int(version.version))
			version_number = int(latest_v.version)
			run_id = latest_v.run_id
			model_uri = f"models:/{registry_name}/{version_number}"

	if model_uri is None:
		local_xgb = _local_artifact_paths(district_id, "xgb").get("model_path")
		local_lstm = _local_artifact_paths(district_id, "lstm").get("model_path")
		if model_name == "xgb" and local_xgb is not None and Path(local_xgb).exists():
			chosen = {
				"model_name": model_name,
				"registry_name": registry_name,
				"version": None,
				"uri": None,
				"champion_source": champion_source,
				"runtime_source": "fallback_local",
			}
			_print_champion_audit(district_id, model_name, model_name, None, None, "fallback", champion_source)
			return chosen
		if model_name == "lstm" and local_lstm is not None and Path(local_lstm).exists():
			chosen = {
				"model_name": model_name,
				"registry_name": registry_name,
				"version": None,
				"uri": None,
				"champion_source": champion_source,
				"runtime_source": "fallback_local",
			}
			_print_champion_audit(district_id, model_name, model_name, None, None, "fallback", champion_source)
			return chosen
		raise RuntimeError(f"Could not resolve model version for district {district_id} model={model_name}")

	chosen = {
		"model_name": model_name,
		"mae": None if existing_champion is None else existing_champion.get("mae"),
		"rmse": None if existing_champion is None else existing_champion.get("rmse"),
		"registry_name": registry_name,
		"version": version_number,
		"uri": model_uri,
		"run_id": run_id,
		"champion_source": champion_source,
		"runtime_source": "registry",
	}

	_print_champion_audit(
		district_id,
		kept_champion=model_name,
		candidate=model_name,
		prev_mae=None if existing_champion is None else existing_champion.get("mae"),
		candidate_mae=None if existing_champion is None else existing_champion.get("mae"),
		decision="keep",
		champion_source=champion_source,
	)
	return chosen


def _load_runtime_model(district_id: int, model_name: str, version: int | None = None, run_id: str | None = None) -> dict:
	registry_name = f"{model_name}_district_{district_id}"
	try:
		if version is None:
			snapshot = _get_version_snapshot(district_id, model_name)
			if not snapshot.empty:
				champion_rows = snapshot[snapshot["is_champion"] == True]  # noqa: E712
				candidate_row = champion_rows.sort_values(["promoted_at", "created_at"], na_position="last").iloc[-1] if not champion_rows.empty else snapshot.sort_values(["version", "created_at"], na_position="last").iloc[-1]
				version = int(candidate_row["version"])
				run_id = None if pd.isna(candidate_row.get("run_id")) else str(candidate_row.get("run_id"))

		if version is None:
			client = MlflowClient()
			versions = client.search_model_versions(f"name='{registry_name}'")
			if not versions:
				raise RuntimeError(f"No versions found for {registry_name}")
			latest_v = max(versions, key=lambda item: int(item.version))
			version = int(latest_v.version)
			run_id = latest_v.run_id

		model_uri = f"models:/{registry_name}/{version}"
		if model_name == "xgb":
			return {
				"source": "registry",
				"model": mlflow.pyfunc.load_model(model_uri),
				"registry_name": registry_name,
				"version": version,
				"uri": model_uri,
			}

		client = MlflowClient()
		scaler_local_path = client.download_artifacts(run_id, "scaler/scaler.pkl") if run_id else None
		return {
				"source": "registry",
			"model": mlflow.keras.load_model(model_uri),
			"scaler": joblib.load(scaler_local_path) if scaler_local_path else None,
			"registry_name": registry_name,
			"version": version,
			"uri": model_uri,
		}
	except Exception as exc:
		print(f"[predict] Warning: registry load failed for {registry_name}: {exc}")

	model, scaler = _load_local_model(district_id, model_name)
	result = {
		"source": "local",
		"model": model,
		"registry_name": registry_name,
		"version": None,
		"uri": None,
	}
	if scaler is not None:
		result["scaler"] = scaler
	return result


def _predict_with_model(
	district_id: int,
	model_name: str,
	model_runtime: dict,
	df: pd.DataFrame,
	last_observed_time: pd.Timestamp,
	predict_time: datetime,
	forecast_hours: int,
) -> tuple[int, str | None]:
	inserted_rows = 0
	mark_predictions_not_latest(district_id, model_name)

	try:
		if model_name == "lstm":
			if len(df) < LOOK_BACK:
				return 0, f"Not enough recent rows after resample to build an LSTM window for district {district_id}."

			scaler = model_runtime.get("scaler")
			lstm = model_runtime["model"]
			recent_window = df.tail(LOOK_BACK)
			data = recent_window[["temperature"]].values
			data_scaled = scaler.transform(data).flatten().tolist()

			for step in range(1, forecast_hours + 1):
				target_time = last_observed_time + pd.Timedelta(hours=step)
				window = np.array(data_scaled[-LOOK_BACK:]).reshape(1, LOOK_BACK, 1)
				pred_scaled = float(lstm.predict(window, verbose=0)[0][0])
				data_scaled.append(pred_scaled)
				predicted_temp = float(scaler.inverse_transform(np.array([[pred_scaled]]))[0][0])

				insert_prediction(
					predict_time,
					target_time,
					district_id,
					predicted_temp,
					model_name,
					is_latest=True,
				)
				inserted_rows += 1

			return inserted_rows, None

		model = model_runtime["model"]
		temp_history = df["temperature"].tolist()
		base_row = df.iloc[-1]
		current_time = last_observed_time

		for step in range(1, forecast_hours + 1):
			target_time = current_time + pd.Timedelta(hours=1)
			row = _build_feature_row(temp_history, base_row, target_time)
			row_df = pd.DataFrame([row])
			predicted_temp = float(model.predict(row_df[FEATURES])[0])

			insert_prediction(
				predict_time,
				target_time,
				district_id,
				predicted_temp,
				model_name,
				is_latest=True,
			)
			inserted_rows += 1
			temp_history.append(predicted_temp)
			current_time = target_time

		return inserted_rows, None
	except Exception as exc:
		return inserted_rows, f"Error loading/predicting {model_name.upper()} for district {district_id}: {exc}"


def _predict_for_district(district_id: int, recent_hours: int = 72, forecast_hours: int = 24):
	print(f"[predict] Start district {district_id} (recent_hours={recent_hours}, forecast_hours={forecast_hours})", flush=True)
	ensure_models_dir()
	mlflow.set_tracking_uri(get_mlflow_tracking_uri())

	if forecast_hours < 1:
		return f"forecast_hours must be >= 1 for district {district_id}."

	latest_time = get_latest_weather_time(district_id)
	if latest_time is None:
		return f"No data available for district {district_id}."

	since_time = latest_time - pd.Timedelta(hours=recent_hours)
	df = load_data(since=since_time, district_id=district_id)
	if df.empty:
		return f"No data available for district {district_id}."

	df = resample_weather_data(df, freq="h")
	df = add_time_features(df)
	df = df.sort_values("time").reset_index(drop=True)

	model_info = _resolve_prediction_model(district_id)
	selected_model = model_info["model_name"]
	selected_mae = model_info.get("mae")
	selected_rmse = model_info.get("rmse")
	selected_source = model_info.get("champion_source")

	try:
		upsert_best_model(
			district_id,
			selected_model,
			float(selected_mae) if selected_mae is not None and pd.notna(selected_mae) else None,
			float(selected_rmse) if selected_rmse is not None and pd.notna(selected_rmse) else None,
		)
	except Exception as exc:
		print(f"[predict] Warning: failed to persist champion for district {district_id}: {exc}")

	last_observed_time = pd.to_datetime(df["time"].max()).floor("h")
	predict_time = datetime.now()
	model_results: list[str] = []
	inserted_rows = 0
	for runtime_model_name in ("xgb", "lstm"):
		runtime = _load_runtime_model(district_id, runtime_model_name)
		model_inserted, model_error = _predict_with_model(
			district_id,
			runtime_model_name,
			runtime,
			df,
			last_observed_time,
			predict_time,
			forecast_hours,
		)
		inserted_rows += model_inserted
		if model_error:
			print(f"[predict] {model_error}")
			model_results.append(model_error)
		else:
			model_results.append(f"{runtime_model_name}: inserted={model_inserted}")

	return (
		f"district_id={district_id}, champion={selected_model}, champion_source={selected_source}, "
		f"forecast_hours={forecast_hours}, inserted={inserted_rows}, "
		f"from={(last_observed_time + pd.Timedelta(hours=1)).isoformat()} "
		f"to={(last_observed_time + pd.Timedelta(hours=forecast_hours)).isoformat()}, "
		f"models=[{' | '.join(model_results)}]"
	)


def predict(district_id=None, recent_hours: int = 24, forecast_hours: int = 24):
	if district_id is not None:
		try:
			print(f"[predict] Running single district {district_id}", flush=True)
			return _predict_for_district(int(district_id), recent_hours, forecast_hours)
		except Exception as exc:
			return f"Error auto-selecting model for district {district_id}: {exc}"

	results = []
	print(f"[predict] Running all districts: {len(get_districts())}", flush=True)
	for _, district in get_districts().iterrows():
		try:
			print(f"[predict] Processing district {district['id']} ({district['name']})", flush=True)
			result = _predict_for_district(
				int(district["id"]),
				recent_hours=recent_hours,
				forecast_hours=forecast_hours,
			)
			print(f"[predict] Finished district {district['id']} ({district['name']})", flush=True)
			results.append(result)
		except Exception as exc:
			print(f"[predict] Failed district {district['id']} ({district['name']}): {exc}", flush=True)
			results.append(f"Error processing district {district['id']}: {exc}")
	return "\n".join(results)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser()
	parser.add_argument("--district-id", type=int, default=None)
	parser.add_argument("--recent-hours", type=int, default=72)
	parser.add_argument("--forecast-hours", type=int, default=24)
	args = parser.parse_args()

	print(
		predict(
			district_id=args.district_id,
			recent_hours=args.recent_hours,
			forecast_hours=args.forecast_hours,
		)
	)
