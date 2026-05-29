from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_ROOT = "/opt/project"


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "retries": 1,
}


with DAG(
    dag_id="weather_retrain_dag",
    default_args=default_args,
    description="Weather retraining pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="30 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["weather", "ml", "retrain"],
) as dag:
    retrain = BashOperator(
        task_id="run_retrain_cycle",
        bash_command=f"cd {PROJECT_ROOT} && python model/retrain.py --once",
    )