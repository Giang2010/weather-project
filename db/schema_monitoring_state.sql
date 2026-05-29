-- Monitoring state persistence for weather_project
-- Run once on PostgreSQL
-- Stores current monitoring state per district (replaces JSON file)

CREATE TABLE IF NOT EXISTS monitoring_state (
    id BIGSERIAL PRIMARY KEY,

    district_id INT NOT NULL UNIQUE,

    -- Drift tracking
    major_drift_streak INT NOT NULL DEFAULT 0,
    last_drift_detected BOOLEAN NOT NULL DEFAULT FALSE,
    last_drift_level TEXT DEFAULT 'none',
    last_drift_score DOUBLE PRECISION,

    -- MAE tracking
    last_mae DOUBLE PRECISION,
    mae_baseline DOUBLE PRECISION,
    mae_increase_ratio DOUBLE PRECISION,

    -- Retrain state
    retrain_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    retrain_cooldown_active BOOLEAN NOT NULL DEFAULT FALSE,
    retrain_cooldown_until TIMESTAMP WITH TIME ZONE,
    last_retrained_at TIMESTAMP WITH TIME ZONE,

    -- Evaluation metadata
    champion_model TEXT,
    last_evaluated_at TIMESTAMP WITH TIME ZONE,
    trigger_type TEXT DEFAULT 'none',

    -- Timestamps
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_monitoring_state_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_monitoring_state_updated_at
    ON monitoring_state(updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_monitoring_state_district
    ON monitoring_state(district_id);

CREATE INDEX IF NOT EXISTS idx_monitoring_state_drift_detected
    ON monitoring_state(last_drift_detected);

CREATE INDEX IF NOT EXISTS idx_monitoring_state_retrain_triggered
    ON monitoring_state(retrain_triggered);

-- Trigger to auto-update updated_at
CREATE OR REPLACE FUNCTION update_monitoring_state_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF NOT EXISTS trg_update_monitoring_state_timestamp 
    ON monitoring_state;

CREATE TRIGGER trg_update_monitoring_state_timestamp
BEFORE UPDATE ON monitoring_state
FOR EACH ROW
EXECUTE FUNCTION update_monitoring_state_timestamp();
