-- Retrain trigger monitoring for weather_project
-- Run once on PostgreSQL

CREATE TABLE IF NOT EXISTS retrain_events (
    id BIGSERIAL PRIMARY KEY,

    district_id INT NOT NULL,
    model_name TEXT,
    trigger_model TEXT,
    champion_model TEXT,

    trigger_type TEXT NOT NULL,
    drift_level TEXT,
    drift_streak INT NOT NULL DEFAULT 0,
    mae_baseline DOUBLE PRECISION,
    mae_current DOUBLE PRECISION,
    mae_increase_ratio DOUBLE PRECISION,

    retrain_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'queued',

    evaluated_at TIMESTAMP WITH TIME ZONE,
    triggered_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    retrained_at TIMESTAMP WITH TIME ZONE,
    triggered_by TEXT,
    retrain_run_id TEXT,
    notes TEXT,
    previous_model_name TEXT,
    previous_version TEXT,
    new_version TEXT,
    promotion_delta_mae DOUBLE PRECISION,
    promotion_delta_rmse DOUBLE PRECISION,

    CONSTRAINT fk_retrain_events_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_retrain_events_district
    ON retrain_events(district_id);

CREATE INDEX IF NOT EXISTS idx_retrain_events_triggered_at
    ON retrain_events(triggered_at DESC);

CREATE INDEX IF NOT EXISTS idx_retrain_events_status
    ON retrain_events(status);

CREATE INDEX IF NOT EXISTS idx_retrain_events_trigger_type
    ON retrain_events(trigger_type);

CREATE INDEX IF NOT EXISTS idx_retrain_events_retrained_at
    ON retrain_events(retrained_at DESC);


CREATE TABLE IF NOT EXISTS retrain_queue (
    district_id INT PRIMARY KEY,

    queued_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    reason TEXT NOT NULL,
    major_drift_streak INT NOT NULL DEFAULT 0,
    mae_increase_ratio DOUBLE PRECISION,

    CONSTRAINT fk_retrain_queue_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_retrain_queue_queued_at
    ON retrain_queue(queued_at DESC);

CREATE INDEX IF NOT EXISTS idx_retrain_queue_reason
    ON retrain_queue(reason);