import os
import sys
import time

import pandas as pd
from mlflow.tracking import MlflowClient

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MAX_RETRAIN_PER_DAY, MIN_RETRAIN_IMPROVEMENT_ABS, MIN_RETRAIN_IMPROVEMENT_RATIO
from db.repository import count_completed_retrains_in_24h
from db.repository import fetch_best_model
from db.repository import fetch_retrain_queue
from db.repository import delete_retrain_queue
from db.repository import insert_retrain_alert_event
from db.repository import mark_latest_retrain_event
from db.repository import update_latest_retrain_event_with_promotion
from db.repository import upsert_best_model
from db.repository import insert_model_version
from db.repository import set_model_version_champion
from model.pipeline_utils import clear_monitoring_trigger
from model.train_lstm import train_lstm
from model.train_xgb import train_xgb


RETRAIN_INTERVAL_SECONDS = 3600


def _resolve_district_ids(district_id: int | None = None) -> list[int]:
    if district_id is not None:
        return [int(district_id)]

    queue_df = fetch_retrain_queue(limit=500)
    if queue_df.empty:
        return []
    return [int(value) for value in queue_df["district_id"].tolist()]


def _best_retrained_candidate(
    district_id: int,
    xgb_results: list[dict],
    lstm_results: list[dict],
) -> dict | None:
    candidates: list[dict] = []

    if xgb_results:
        xgb_row = xgb_results[0]
        if xgb_row.get("mae") is not None:
            candidates.append(
                {
                    "district_id": int(district_id),
                    "model_name": "xgb",
                    "registry_name": str(xgb_row.get("registry_name") or f"xgb_district_{district_id}"),
                    "run_id": xgb_row.get("run_id"),
                    "mae": float(xgb_row["mae"]),
                    "rmse": None if xgb_row.get("rmse") is None else float(xgb_row["rmse"]),
                }
            )

    if lstm_results:
        lstm_row = lstm_results[0]
        if lstm_row.get("mae") is not None:
            candidates.append(
                {
                    "district_id": int(district_id),
                    "model_name": "lstm",
                    "registry_name": str(lstm_row.get("registry_name") or f"lstm_district_{district_id}"),
                    "run_id": lstm_row.get("run_id"),
                    "mae": float(lstm_row["mae"]),
                    "rmse": None if lstm_row.get("rmse") is None else float(lstm_row["rmse"]),
                }
            )

    if not candidates:
        return None

    return min(candidates, key=lambda item: (item["mae"], item["rmse"] if item["rmse"] is not None else float("inf")))


def run_retrain_cycle(district_id: int | None = None):
    district_ids = _resolve_district_ids(district_id)
    if not district_ids:
        print("[Retrain] No districts queued for retraining.")
        return

    for current_district_id in district_ids:
        try:
            retrains_today = count_completed_retrains_in_24h(current_district_id)
            if retrains_today >= MAX_RETRAIN_PER_DAY:
                print(
                    f"[Retrain] District {current_district_id}: daily limit exceeded "
                    f"({retrains_today} >= {MAX_RETRAIN_PER_DAY}). Skipping. Manual review required."
                )
                insert_retrain_alert_event(
                    current_district_id,
                    "retrain_daily_limit_exceeded",
                    f"Worker skipped: district exceeded MAX_RETRAIN_PER_DAY={MAX_RETRAIN_PER_DAY} "
                    f"(completed={retrains_today} in last 24h).",
                )
                continue

            previous_best = fetch_best_model(current_district_id)
            print(f"[Retrain] District {current_district_id}: XGB full retrain on current snapshot")
            xgb_results = train_xgb(district_id=current_district_id, incremental=False)

            print(f"[Retrain] District {current_district_id}: LSTM fine-tune from latest champion snapshot using new data window")
            lstm_results = train_lstm(district_id=current_district_id, incremental=True)

            best_candidate = _best_retrained_candidate(current_district_id, xgb_results, lstm_results)
            if best_candidate is None:
                print(f"[Retrain] District {current_district_id}: no valid retrained candidate to evaluate.")
                mark_latest_retrain_event(
                    current_district_id,
                    status="failed_validation",
                    notes="Retrain produced no valid candidate metrics.",
                )
                continue

            if not best_candidate.get("run_id"):
                print(f"[Retrain] District {current_district_id}: candidate missing run_id, cannot promote by challenger run.")
                mark_latest_retrain_event(
                    current_district_id,
                    status="failed_validation",
                    notes="Candidate run_id missing; cannot map to model version.",
                )
                continue

            previous_champion_mae = None if previous_best is None else previous_best.get("mae")

            # Compute improvement ratio and absolute delta vs previous champion (if exists)
            candidate_mae = float(best_candidate["mae"])
            improvement_ratio = None
            improvement_abs = None
            if previous_champion_mae is not None and float(previous_champion_mae) > 0:
                improvement_ratio = (float(previous_champion_mae) - candidate_mae) / float(previous_champion_mae)
                improvement_abs = float(previous_champion_mae) - candidate_mae

            # Mark retrained (candidate created)
            mark_latest_retrain_event(
                current_district_id,
                status="retrained",
                notes=f"candidate={best_candidate['model_name']} mae={candidate_mae:.6f}",
            )

            mark_latest_retrain_event(
                current_district_id,
                status="evaluated",
                notes=(
                    f"candidate={best_candidate['model_name']} mae={candidate_mae:.6f}; "
                    f"improvement_ratio={improvement_ratio}; improvement_abs={improvement_abs}"
                ),
            )

            meets_ratio = previous_champion_mae is None or (
                improvement_ratio is not None and improvement_ratio >= MIN_RETRAIN_IMPROVEMENT_RATIO
            )
            meets_abs = previous_champion_mae is None or (
                improvement_abs is not None and improvement_abs >= MIN_RETRAIN_IMPROVEMENT_ABS
            )
            meets_threshold = meets_ratio and meets_abs

            if not meets_threshold:
                print(
                    f"[Retrain] District {current_district_id}: candidate {best_candidate['model_name']} mae={candidate_mae:.4f} "
                    f"did not meet improvement thresholds (ratio={improvement_ratio}, abs={improvement_abs}). Rejected."
                )
                mark_latest_retrain_event(
                    current_district_id,
                    status="rejected",
                    notes=(
                        "Retrain candidate rejected: insufficient improvement over champion. "
                        f"improvement_ratio={improvement_ratio}; required_ratio={MIN_RETRAIN_IMPROVEMENT_RATIO}; "
                        f"improvement_abs={improvement_abs}; required_abs={MIN_RETRAIN_IMPROVEMENT_ABS}"
                    ),
                )
                clear_monitoring_trigger(
                    current_district_id,
                    last_retrain_status="rejected",
                    last_retrain_reason=(
                        "Retrain candidate rejected: insufficient improvement over champion. "
                        f"improvement_ratio={improvement_ratio}; required_ratio={MIN_RETRAIN_IMPROVEMENT_RATIO}; "
                        f"improvement_abs={improvement_abs}; required_abs={MIN_RETRAIN_IMPROVEMENT_ABS}"
                    ),
                )
                continue

            prev_version = None
            new_version = None
            prod_score = None
            new_score = None

            # find version numbers directly from registered model versions
            try:
                client = MlflowClient()
                versions = client.search_model_versions(f"name='{best_candidate['registry_name']}'")
                if versions:
                    new_version = str(max(versions, key=lambda item: int(item.version)).version)
                    new_score = candidate_mae
                if previous_best is not None:
                    prev_registry = f"{previous_best['model_name']}_district_{current_district_id}"
                    prev_versions = client.search_model_versions(f"name='{prev_registry}'")
                    if prev_versions:
                        prev_version = str(max(prev_versions, key=lambda item: int(item.version)).version)
                        prod_score = float(previous_best["mae"])
            except Exception as exc:
                print(f"[Retrain] Warning: failed to resolve version metadata: {exc}")

            try:
                update_latest_retrain_event_with_promotion(
                    current_district_id,
                    previous_model_name=previous_best["model_name"] if previous_best is not None else None,
                    previous_version=prev_version,
                    new_version=new_version,
                    promotion_delta_mae=(None if prod_score is None or new_score is None else (prod_score - new_score)),
                    promotion_delta_rmse=None,
                    status="promoted",
                    notes=(f"promotion: prev={prev_version} new={new_version} prod_score={prod_score} new_score={new_score}"),
                )
            except Exception as exc:
                print(f"[Retrain] Warning: failed to update retrain_event promotion audit: {exc}")

            # Success: update best_model and mark promoted
            upsert_best_model(
                int(best_candidate["district_id"]),
                str(best_candidate["model_name"]),
                float(best_candidate["mae"]),
                None if best_candidate.get("rmse") is None else float(best_candidate["rmse"]),
            )

            try:
                candidate_version = int(new_version) if new_version is not None else None
                if candidate_version is not None:
                    insert_model_version(
                        int(best_candidate["district_id"]),
                        str(best_candidate["registry_name"]),
                        candidate_version,
                        str(best_candidate["model_name"]),
                        str(best_candidate.get("run_id")) if best_candidate.get("run_id") is not None else None,
                        float(best_candidate["mae"]),
                        None if best_candidate.get("rmse") is None else float(best_candidate["rmse"]),
                        source="retrain_promoted",
                        is_champion=True,
                        promoted_at=pd.Timestamp.now().to_pydatetime(),
                    )
                    set_model_version_champion(
                        int(best_candidate["district_id"]),
                        str(best_candidate["registry_name"]),
                        candidate_version,
                        promoted_at=pd.Timestamp.now().to_pydatetime(),
                    )
            except Exception as exc:
                print(f"[Retrain] Warning: failed to record champion version in model_versions: {exc}")

            print(
                f"[Retrain] District {current_district_id}: promoted {best_candidate['model_name']} "
                f"v{new_version} mae={best_candidate['mae']:.4f}"
            )
            mark_latest_retrain_event(current_district_id, status="promoted", notes=f"promoted_version={new_version}")
            clear_monitoring_trigger(
                current_district_id,
                last_retrain_status="promoted",
                last_retrain_reason="Retrain completed and monitoring reset.",
            )

            print(f"[Retrain] District {current_district_id}: validation passed, trigger cleared.")
        finally:
            delete_retrain_queue(int(current_district_id))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--district-id", type=int, default=None)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.once:
        run_retrain_cycle(district_id=args.district_id)
        return

    while True:
        print("[Retrain] Starting scheduled retrain cycle...")
        run_retrain_cycle(district_id=args.district_id)
        print(f"[Retrain] Cycle complete. Sleeping {RETRAIN_INTERVAL_SECONDS}s.")

        time.sleep(RETRAIN_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()