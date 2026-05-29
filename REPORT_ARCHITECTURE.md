# REPORT: Overall Architecture — Weather Forecasting System

Below is the overall architecture diagram (Mermaid) and a short description of each component implemented in the project.

```mermaid
flowchart LR
  %% Ingest
  subgraph Ingest["Ingest & Streaming"]
    A[Weather API / Sensors] --> B[Producer\n(Code/producer.py)]
    B --> C[Kafka topic\n(weather_topic)]
    C --> D[Spark Streaming\n(Code/spark_stream.py)]
  end

  %% Storage & Snapshots
  subgraph Storage["Storage & Snapshots"]
    D --> E[PostgreSQL\n(weather_data)]
    D --> F[Parquet snapshots\n(ml datasets)]
  end

  %% Monitoring & Drift
  subgraph Monitoring["Monitoring / Drift"]
    E --> G[Drift Detector\n(model/drift_detection.py)]
    G -->|drift_alert / retrain_request| H[Retrain Queue / retrain_events]
  end

  %% Orchestration & Training
  subgraph MLOps["Orchestration & Training (Airflow + MLflow)"]
    I[Airflow DAGs\n(dags/*.py)] --> J[Trigger Training / Retrain]
    J --> K[Train XGBoost\n(model/train_xgb.py)]
    J --> L[Train LSTM\n(model/train_lstm.py)]
    K --> M[MLflow Tracking & Registry]
    L --> M
    F --> J
    H --> I
    M --> N[Model Metadata / model_versions\n(db)]
  end

  %% Retrain Orchestrator
  subgraph Retrain["Retrain Orchestrator"]
    H --> O[model/retrain.py\n(validate & promote)]
    O --> M
    O --> N
  end

  %% Serving & UI
  subgraph ServingUI["Serving & Dashboard"]
    M --> P[Model Serving API\n(api/fastapi_app.py)]
    P --> Q[Clients / Predict API]
    E --> R[Dashboard (Streamlit)\n(dashboard/app.py)]
    N --> R
    G --> R
    R --> Users[Users / Operators]
  end

  %% Infra
  subgraph Infra["Container / Infra (docker-compose)"]
    S[Kafka / Zookeeper]
    T[Postgres]
    U[MLflow Server]
    V[Airflow]
    W[Spark]
    X[Dashboard service]
    S --> C
    T --> E
    U --> M
    V --> I
    W --> D
    X --> R
  end

  style Ingest fill:#f8f9fa,stroke:#bbb
  style Storage fill:#fff7e6,stroke:#bbb
  style Monitoring fill:#fff0f6,stroke:#bbb
  style MLOps fill:#e6f7ff,stroke:#bbb
  style ServingUI fill:#e9f7ec,stroke:#bbb
  style Infra fill:#f0f0f0,stroke:#bbb
```

## Component descriptions
- Producer (`Code/producer.py`): collects weather data from external APIs and publishes JSON events to Kafka topic `weather_topic`.
- Kafka: message broker for ingest buffering and decoupling producers/consumers.
- Spark Streaming (`Code/spark_stream.py`): consumes Kafka messages, parses and resamples to hourly, persists to PostgreSQL and writes Parquet snapshots for training.
- PostgreSQL: primary time-series store (`weather_data`) and metadata tables (`drift_metrics`, `retrain_events`, `model_versions`, `best_model`).
- Parquet snapshots: dataset snapshots used for reproducible training runs and for drift baseline.
- Drift Detector (`model/drift_detection.py`): PSI-based feature drift detection; writes retrain triggers when thresholds exceeded.
- Airflow DAGs (`dags/*.py`): orchestrate ingest tasks, scheduled retrain, and other maintenance jobs.
- Training scripts: `model/train_xgb.py` and `model/train_lstm.py` — log experiments and register models to MLflow.
- MLflow: tracking server + Model Registry (configured via `config.py` and `Dockerfile.mlflow`).
- Retrain Orchestrator (`model/retrain.py`): runs retrain cycles, selects best candidate, validates improvement, promotes to champion and updates DB.
- Serving API:
  - FastAPI implementation: `api/fastapi_app.py` (production-ready, endpoints `/predict`, `/champion`, `/drift-status`).
  - Lightweight Flask wrapper: `api/app.py` (legacy helper calling `model/predict.py`).
- Dashboard: Streamlit app at `dashboard/app.py` for visualizing drift, retrain events, champion metrics.

## Notes on Weather API and Power BI
- The project contains two API implementations: `api/fastapi_app.py` (FastAPI, used for serving/prediction) and `api/app.py` (Flask, simple wrapper). The recommended production API is the FastAPI app (run with Uvicorn/gunicorn).
- Power BI is not implemented in the repository. To use Power BI, connect it to PostgreSQL (`weather_data`, `drift_metrics`, `retrain_events`, `model_versions`) or point it to Parquet snapshots as a data source; Power BI would live at the Application/BI layer alongside Streamlit and query the same storage.

## How to render
- Open this file in VS Code and use a Markdown viewer with Mermaid support, or view on platforms that render Mermaid.

---

File generated from repository structure on May 29, 2026.
