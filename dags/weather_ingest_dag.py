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
    dag_id="weather_ingest_dag",
    default_args=default_args,
    description="Weather hourly producer pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    tags=["weather", "kafka"],
) as dag:
    producer = BashOperator(
        task_id="produce_weather_events",
        bash_command=f"cd {PROJECT_ROOT} && python Code/producer.py --once",
    )