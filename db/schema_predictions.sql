-- Prediction snapshots for weather_project
-- Run once on PostgreSQL

ALTER TABLE IF EXISTS predictions
    ADD COLUMN IF NOT EXISTS is_latest BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    predict_time TIMESTAMP WITH TIME ZONE NOT NULL,
    target_time TIMESTAMP WITH TIME ZONE NOT NULL,
    district_id INT NOT NULL,
    predicted_temp DOUBLE PRECISION NOT NULL,
    model_name TEXT NOT NULL,
    is_latest BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_predictions_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE,
    CONSTRAINT uq_predictions_batch
        UNIQUE (predict_time, target_time, district_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_predictions_district_target_time
    ON predictions(district_id, target_time DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_district_model_latest
    ON predictions(district_id, model_name, is_latest, predict_time DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_latest_target_time
    ON predictions(is_latest, target_time DESC);
