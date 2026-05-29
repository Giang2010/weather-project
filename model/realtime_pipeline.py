from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.repository import fetch_retrain_queue


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def wait_until_next_hour() -> datetime:
    now = datetime.now()
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    sleep_seconds = max(0.0, (next_hour - now).total_seconds())
    if sleep_seconds > 0:
        import time

        print(f"[Pipeline] Waiting {int(sleep_seconds)}s until {next_hour}")
        time.sleep(sleep_seconds)
    return next_hour


def _run_script(script_name: str, args: list[str]) -> str:
    script_path = PROJECT_ROOT / "model" / script_name
    command = [PYTHON, str(script_path), *args]
    completed = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.stderr:
        print(completed.stderr.rstrip(), file=sys.stderr)

    if completed.returncode != 0:
        raise RuntimeError(f"{script_name} failed with exit code {completed.returncode}")

    return completed.stdout


def _queued_district_ids() -> list[int]:
    queue_df = fetch_retrain_queue(limit=500)
    if queue_df.empty or "district_id" not in queue_df.columns:
        return []
    return sorted({int(value) for value in queue_df["district_id"].dropna().tolist()})


def run_realtime_pipeline(
    district_id: int | None = None,
    recent_hours: int = 72,
    forecast_hours: int = 1,
    performance_hours: int = 24,
    drift_hours: int = 168,
    wait_for_next_hour: bool = False,
    retrain_if_triggered: bool = True,
):
    if wait_for_next_hour:
        wait_until_next_hour()

    predict_args = ["--recent-hours", str(recent_hours), "--forecast-hours", str(forecast_hours)]
    evaluate_args = ["--performance-hours", str(performance_hours), "--drift-hours", str(drift_hours)]
    if district_id is not None:
        district_value = str(int(district_id))
        predict_args.extend(["--district-id", district_value])
        evaluate_args.extend(["--district-id", district_value])

    predict_output = _run_script("predict.py", predict_args)

    next_hour_args = []
    if district_id is not None:
        next_hour_args.extend(["--district-id", str(int(district_id))])
    _run_script("fetch_next_hour_weather.py", next_hour_args)

    next_hour_df = pd.DataFrame()
    if next_hour_df.empty:
        print("[Pipeline] No next-hour actual weather rows are available yet.")
    else:
        print("[Pipeline] Next-hour actual weather rows:")
        print(next_hour_df.to_string(index=False))

    evaluation_output = _run_script("evaluate_realtime.py", evaluate_args)
    print(evaluation_output)

    retrain_outputs: list[str] = []
    if retrain_if_triggered:
        queued_district_ids = _queued_district_ids()
        if district_id is not None:
            queued_district_ids = [value for value in queued_district_ids if value == int(district_id)]

        for queued_district_id in queued_district_ids:
            print(f"[Pipeline] Running retrain for district {queued_district_id}")
            retrain_output = _run_script("retrain.py", ["--once", "--district-id", str(queued_district_id)])
            retrain_outputs.append(retrain_output)

    return {
        "predict_output": predict_output,
        "evaluation_output": evaluation_output,
        "queued_retrain_districts": _queued_district_ids(),
        "retrain_outputs": retrain_outputs,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--district-id", type=int, default=None)
    parser.add_argument("--recent-hours", type=int, default=72)
    parser.add_argument("--forecast-hours", type=int, default=1)
    parser.add_argument("--performance-hours", type=int, default=24)
    parser.add_argument("--drift-hours", type=int, default=168)
    parser.add_argument("--wait-for-next-hour", action="store_true")
    parser.add_argument("--skip-retrain", action="store_true")
    args = parser.parse_args()

    result = run_realtime_pipeline(
        district_id=args.district_id,
        recent_hours=args.recent_hours,
        forecast_hours=args.forecast_hours,
        performance_hours=args.performance_hours,
        drift_hours=args.drift_hours,
        wait_for_next_hour=args.wait_for_next_hour,
        retrain_if_triggered=not args.skip_retrain,
    )
    print(pd.Series(result).to_string())


if __name__ == "__main__":
    main()