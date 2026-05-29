import os
import sys

from mlflow.tracking import MlflowClient
import psycopg2
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CHAMPION_MAE_MARGIN, DB_CONFIG
from db.repository import insert_drift_metric
from db.repository import insert_model_metric
from db.repository import upsert_best_model
from db.repository import get_latest_prediction_time
from model.drift_detection import detect_drift_for_district
from model.pipeline_utils import update_monitoring_state


DEFAULT_PERFORMANCE_HOURS = 24
DEFAULT_DRIFT_HOURS = 168


def evaluate_realtime(
	performance_hours: int = DEFAULT_PERFORMANCE_HOURS,
	drift_hours: int = DEFAULT_DRIFT_HOURS,
	district_id: int | None = None,
):
	latest_prediction_time = get_latest_prediction_time(district_id)
	if latest_prediction_time is None:
		return "No realtime evaluation data available."

	# Fix LOGIC-3: dùng DATE_TRUNC để tránh exact-match timestamp thất bại do precision lệch
	query = """
	SELECT p.model_name, p.district_id, p.target_time, p.predicted_temp, w.temperature, w.time
	FROM predictions p
	JOIN weather_data w
	ON DATE_TRUNC('hour', p.target_time) = DATE_TRUNC('hour', w.time)
	AND p.district_id = w.district_id
	WHERE p.is_latest = TRUE
	AND p.target_time >= %s
	"""

	since_time = latest_prediction_time - pd.Timedelta(hours=performance_hours)
	params = [since_time]
	if district_id is not None:
		query += " AND p.district_id = %s"
		params.append(int(district_id))
	
	from db.repository import get_engine
	engine = get_engine()
	df = pd.read_sql(query, engine, params=tuple(params))

	if df.empty:
		return "No realtime evaluation data available."

	df["time"] = pd.to_datetime(df["time"]).dt.floor("h")
	df = (
		df.groupby(["district_id", "model_name", "time"], as_index=False)
		.agg(
			{
				"predicted_temp": "mean",
				"temperature": "mean",
				"target_time": "max",
			}
		)
		.sort_values(["district_id", "model_name", "time"])
		.reset_index(drop=True)
	)

	results = []
	grouped = df.groupby(["district_id", "model_name"], dropna=False)
	for (district_id, model_name), group in grouped:
		mae = float(mean_absolute_error(group["temperature"], group["predicted_temp"]))
		rmse = float((mean_squared_error(group["temperature"], group["predicted_temp"])) ** 0.5)
		drift_report = detect_drift_for_district(int(district_id), str(model_name), recent_hours=drift_hours)
		print(
			f"[DRIFT] district_id={district_id} model={model_name} "
			f"detected={drift_report['drift_detected']} level={drift_report['drift_level']} "
			f"score={drift_report['drift_score']}"
		)
		for feature_name, detail in drift_report["feature_details"].items():
			print(f"[DRIFT] district_id={district_id} model={model_name} feature={feature_name} psi={detail['psi']:.4f} level={detail['level']}")
		insert_drift_metric(
			model_name,
			int(district_id),
			drift_report["drift_detected"],
			drift_report["drift_level"],
			drift_report["drift_score"],
			drift_hours,
			drift_report["recent_window_start"],
			drift_report["recent_window_end"],
			drift_report["baseline_snapshot_path"],
			drift_report["feature_details"],
			drift_report["message"],
		)
		insert_model_metric(
			model_name,
			int(district_id),
			mae,
			rmse,
			group["time"].min(),
			group["time"].max(),
		)
		results.append({
			"district_id": int(district_id),
			"model_name": model_name,
			"mae": mae,
			"rmse": rmse,
			"drift_detected": drift_report["drift_detected"],
			"drift_level": drift_report["drift_level"],
			"drift_score": drift_report["drift_score"],
		})

	metric_df = pd.DataFrame(results)

	if not metric_df.empty:
		for district_id, district_group in metric_df.groupby("district_id"):
			district_rows = {row["model_name"]: row for _, row in district_group.iterrows()}
			champion_model = None
			district_major_drift = any(bool(row["drift_detected"]) and row["drift_level"] == "major" for _, row in district_group.iterrows())
			district_any_drift = any(bool(row["drift_detected"]) for _, row in district_group.iterrows())

			if "lstm" in district_rows and "xgb" in district_rows:
				lstm_mae = float(district_rows["lstm"]["mae"])
				xgb_mae = float(district_rows["xgb"]["mae"])
				if lstm_mae + CHAMPION_MAE_MARGIN < xgb_mae:
					champion_model = "lstm"
				elif xgb_mae + CHAMPION_MAE_MARGIN < lstm_mae:
					champion_model = "xgb"
				else:
					champion_model = "lstm" if lstm_mae <= xgb_mae else "xgb"
			else:
				champion_model = district_group.sort_values(["mae", "rmse"]).iloc[0]["model_name"]

			champion_row = district_rows[champion_model]
			upsert_best_model(
				int(district_id),
				str(champion_model),
				float(champion_row["mae"]),
				float(champion_row["rmse"]),
			)

			# Determine which model(s) triggered drift (prefer models with 'major' drift)
			models_with_major = [r["model_name"] for _, r in district_group.iterrows() if r["drift_level"] == "major"]
			trigger_model = ",".join(models_with_major) if models_with_major else None
			district_drift_score = None
			if district_any_drift:
				district_drift_score = float(district_group["drift_score"].fillna(0.0).max())
			monitoring_state = update_monitoring_state(
				int(district_id),
				float(champion_row["mae"]),
				district_any_drift,
				"major" if district_major_drift else ("minor" if district_any_drift else "stable"),
				latest_prediction_time,
				drift_score=district_drift_score,
				trigger_model=trigger_model,
				champion_model=str(champion_model),
				triggered_by=f"pid:{os.getpid()}",
			)
			if monitoring_state.get("retrain_triggered"):
				increase_ratio = monitoring_state.get("mae_increase_ratio")
				print(
					f"[RETRAIN_TRIGGER] district_id={district_id} triggered=True "
					f"major_drift_streak={monitoring_state.get('major_drift_streak')} "
					f"mae_increase_ratio={increase_ratio}"
				)
			print(
				f"[CHAMPION] district_id={district_id} model={champion_model} "
				f"mae={champion_row['mae']:.4f} rmse={champion_row['rmse']:.4f}"
			)

	return metric_df.to_string(index=False)


if __name__ == "__main__":
	import argparse
	import os

	parser = argparse.ArgumentParser()
	parser.add_argument("--performance-hours", type=int, default=DEFAULT_PERFORMANCE_HOURS)
	parser.add_argument("--drift-hours", type=int, default=DEFAULT_DRIFT_HOURS)
	parser.add_argument("--district-id", type=int, default=None)
	args = parser.parse_args()

	print(evaluate_realtime(performance_hours=args.performance_hours, drift_hours=args.drift_hours, district_id=args.district_id))