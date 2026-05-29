-- Training state persistence for weather_project
-- Run once on PostgreSQL
-- Stores per-model/per-district training metadata (replaces training_state.json)

CREATE TABLE IF NOT EXISTS training_state (
    id BIGSERIAL PRIMARY KEY,

    model_name TEXT NOT NULL,
    district_id INT NOT NULL,

    -- Training metadata
    mode TEXT NOT NULL DEFAULT 'full',
    rows INT NOT NULL DEFAULT 0,
    mae DOUBLE PRECISION,
    latest_timestamp TIMESTAMP WITH TIME ZONE,
    last_trained_at TIMESTAMP WITH TIME ZONE,

    -- Timestamps
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_training_state_model_district UNIQUE (model_name, district_id),
    CONSTRAINT fk_training_state_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_training_state_updated_at
    ON training_state(updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_training_state_district
    ON training_state(district_id);

CREATE INDEX IF NOT EXISTS idx_training_state_model_name
    ON training_state(model_name);

-- Trigger to auto-update updated_at
CREATE OR REPLACE FUNCTION update_training_state_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_update_training_state_timestamp
    ON training_state;

CREATE TRIGGER trg_update_training_state_timestamp
BEFORE UPDATE ON training_state
FOR EACH ROW
EXECUTE FUNCTION update_training_state_timestamp();
