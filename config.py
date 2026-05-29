import os

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "host.docker.internal"),
    "database": os.getenv("DB_NAME", "weather_db"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", os.getenv("POSTGRES_PASSWORD", "123456")),  # Prefer explicit DB_PASSWORD, then shared Postgres env
    "port": int(os.getenv("DB_PORT", "5432")),
}

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").strip()
MLFLOW_BACKEND_STORE_URI = os.getenv(
    "MLFLOW_BACKEND_STORE_URI",
    "postgresql://postgres:123456@host.docker.internal:5432/mlflow_db",
).strip()
MLFLOW_DEFAULT_ARTIFACT_ROOT = os.getenv("MLFLOW_DEFAULT_ARTIFACT_ROOT", "./mlruns").strip()
MODEL_REGISTRY_PREFIX = os.getenv("MODEL_REGISTRY_PREFIX", "weather").strip()

PIPELINE_MODE = os.getenv("PIPELINE_MODE", "prod").strip().lower()
TEST_SLEEP_SECONDS = int(os.getenv("TEST_SLEEP_SECONDS", "60"))
PROD_SLEEP_SECONDS = int(os.getenv("PROD_SLEEP_SECONDS", "3600"))

try:
    RETRAIN_COOLDOWN_HOURS = max(0, int(os.getenv("RETRAIN_COOLDOWN_HOURS", "24")))
except ValueError:
    RETRAIN_COOLDOWN_HOURS = 24

try:
    MAX_RETRAIN_PER_DAY = max(0, int(os.getenv("MAX_RETRAIN_PER_DAY", "2")))
except ValueError:
    MAX_RETRAIN_PER_DAY = 2

try:
    MIN_RETRAIN_IMPROVEMENT_RATIO = float(os.getenv("MIN_RETRAIN_IMPROVEMENT_RATIO", "0.01"))
    if MIN_RETRAIN_IMPROVEMENT_RATIO < 0:
        MIN_RETRAIN_IMPROVEMENT_RATIO = 0.01
except Exception:
    MIN_RETRAIN_IMPROVEMENT_RATIO = 0.01

try:
    MIN_RETRAIN_IMPROVEMENT_ABS = float(os.getenv("MIN_RETRAIN_IMPROVEMENT_ABS", "0.02"))
    if MIN_RETRAIN_IMPROVEMENT_ABS < 0:
        MIN_RETRAIN_IMPROVEMENT_ABS = 0.02
except Exception:
    MIN_RETRAIN_IMPROVEMENT_ABS = 0.02

try:
    CHAMPION_MAE_MARGIN = float(os.getenv("CHAMPION_MAE_MARGIN", "0.05"))
    if CHAMPION_MAE_MARGIN < 0:
        CHAMPION_MAE_MARGIN = 0.05
except Exception:
    CHAMPION_MAE_MARGIN = 0.05