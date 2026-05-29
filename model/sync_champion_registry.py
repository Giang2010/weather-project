import os
import sys

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MLFLOW_TRACKING_URI
from db.repository import get_districts, insert_model_version, upsert_best_model


def _legacy_registry_names(district_id: int) -> list[str]:
    return [f"xgb_district_{district_id}", f"lstm_district_{district_id}"]


def _collect_versions(client: MlflowClient, registry_name: str) -> list[dict]:
    rows: list[dict] = []
    versions = client.search_model_versions(f"name='{registry_name}'")
    for version in versions:
        run = None
        try:
            run = mlflow.get_run(version.run_id)
        except Exception:
            run = None

        model_type = None
        mae = None
        rmse = None
        if run is not None:
            model_type = run.data.tags.get("model_type")
            mae = run.data.metrics.get("mae")
            rmse = run.data.metrics.get("rmse")

        rows.append(
            {
                "registry_name": registry_name,
                "version": int(version.version),
                "model_type": None if model_type is None else str(model_type),
                "run_id": version.run_id,
                "mae": None if mae is None else float(mae),
                "rmse": None if rmse is None else float(rmse),
            }
        )
    return rows


def sync_best_model_from_legacy(district_id: int | None = None, dry_run: bool = False) -> pd.DataFrame:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    districts = get_districts()
    if district_id is not None:
        districts = districts[districts["id"] == int(district_id)]

    summary_rows: list[dict] = []

    for _, district in districts.iterrows():
        current_district_id = int(district["id"])
        all_rows: list[dict] = []

        for registry_name in _legacy_registry_names(current_district_id):
            all_rows.extend(_collect_versions(client, registry_name))

        if not all_rows:
            summary_rows.append(
                {
                    "district_id": current_district_id,
                    "district": district["name"],
                    "status": "skipped_no_versions",
                }
            )
            continue

        df = pd.DataFrame(all_rows)
        valid = df[df["mae"].notna()].copy()
        if valid.empty:
            summary_rows.append(
                {
                    "district_id": current_district_id,
                    "district": district["name"],
                    "status": "skipped_no_mae",
                }
            )
            continue

        best_row = valid.sort_values(["mae", "rmse"], na_position="last").iloc[0]
        best_model_type = str(best_row["model_type"] or best_row["registry_name"].split("_")[0])
        best_mae = None if pd.isna(best_row["mae"]) else float(best_row["mae"])
        best_rmse = None if pd.isna(best_row["rmse"]) else float(best_row["rmse"])

        if not dry_run:
            # Persist audit rows for every observed legacy version.
            for _, row in df.iterrows():
                insert_model_version(
                    district_id=current_district_id,
                    registry_name=str(row["registry_name"]),
                    version=int(row["version"]),
                    model_type=None if pd.isna(row["model_type"]) else str(row["model_type"]),
                    run_id=None if pd.isna(row["run_id"]) else str(row["run_id"]),
                    mae=None if pd.isna(row["mae"]) else float(row["mae"]),
                    rmse=None if pd.isna(row["rmse"]) else float(row["rmse"]),
                    source="legacy_sync",
                    is_champion=(
                        str(row["registry_name"]) == str(best_row["registry_name"])
                        and int(row["version"]) == int(best_row["version"])
                    ),
                    promoted_at=pd.Timestamp.now().to_pydatetime()
                    if (
                        str(row["registry_name"]) == str(best_row["registry_name"])
                        and int(row["version"]) == int(best_row["version"])
                    )
                    else None,
                )

            upsert_best_model(current_district_id, best_model_type, best_mae, best_rmse)

        summary_rows.append(
            {
                "district_id": current_district_id,
                "district": district["name"],
                "status": "updated" if not dry_run else "dry_run",
                "best_registry": str(best_row["registry_name"]),
                "best_version": int(best_row["version"]),
                "best_model_type": best_model_type,
                "best_mae": best_mae,
                "best_rmse": best_rmse,
            }
        )

    return pd.DataFrame(summary_rows)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Sync best model from existing xgb/lstm registries (no new registry)")
    parser.add_argument("--district-id", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = sync_best_model_from_legacy(district_id=args.district_id, dry_run=args.dry_run)
    print(result.to_string(index=False) if not result.empty else "No districts processed.")


if __name__ == "__main__":
    main()