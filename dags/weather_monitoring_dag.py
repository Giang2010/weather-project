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
    dag_id="weather_monitoring_dag",
    default_args=default_args,
    description="Weather realtime monitoring and drift detection",
    start_date=datetime(2024, 1, 1),
    schedule="20 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["weather", "monitoring", "drift"],
) as dag:
    monitor = BashOperator(
        task_id="evaluate_realtime",
        bash_command=f"cd {PROJECT_ROOT} && python model/evaluate_realtime.py --performance-hours 24 --drift-hours 168",
    )
