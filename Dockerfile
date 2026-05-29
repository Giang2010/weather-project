FROM apache/airflow:2.10.3-python3.10

USER root

COPY requirements-airflow.txt /requirements-airflow.txt

USER airflow
RUN pip install --no-cache-dir -r /requirements-airflow.txt

USER airflow