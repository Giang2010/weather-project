-- Drift detection persistence for weather_project
-- Run once on PostgreSQL

CREATE TABLE IF NOT EXISTS drift_metrics (
    id BIGSERIAL PRIMARY KEY,

    model_name TEXT NOT NULL,
    district_id INT NOT NULL,

    drift_detected BOOLEAN NOT NULL DEFAULT FALSE,
    drift_level TEXT NOT NULL DEFAULT 'unknown',
    drift_score DOUBLE PRECISION,

    recent_hours INT NOT NULL,
    recent_window_start TIMESTAMP,
    recent_window_end TIMESTAMP,

    baseline_snapshot_path TEXT,
    feature_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    message TEXT,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_drift_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drift_metrics_created_at
    ON drift_metrics(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_drift_metrics_district
    ON drift_metrics(district_id);

CREATE INDEX IF NOT EXISTS idx_drift_metrics_model_name
    ON drift_metrics(model_name);

CREATE INDEX IF NOT EXISTS idx_drift_metrics_detected
    ON drift_metrics(drift_detected);