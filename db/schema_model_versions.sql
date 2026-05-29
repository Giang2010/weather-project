-- Model registry version tracking for champion/challenger workflow
-- Run once on PostgreSQL

CREATE TABLE IF NOT EXISTS model_versions (
    id BIGSERIAL PRIMARY KEY,
    district_id INT NOT NULL,
    registry_name TEXT NOT NULL,
    version INT NOT NULL,
    model_type TEXT,
    run_id TEXT,
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION,
    is_champion BOOLEAN NOT NULL DEFAULT FALSE,
    source TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    promoted_at TIMESTAMP WITH TIME ZONE,

    CONSTRAINT fk_model_versions_district
        FOREIGN KEY (district_id)
        REFERENCES districts(id)
        ON DELETE CASCADE,
    CONSTRAINT uq_model_versions_registry_version
        UNIQUE (registry_name, version)
);

CREATE INDEX IF NOT EXISTS idx_model_versions_district
    ON model_versions(district_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_model_versions_registry_version
    ON model_versions(registry_name, version DESC);

CREATE INDEX IF NOT EXISTS idx_model_versions_run_id
    ON model_versions(run_id);

CREATE INDEX IF NOT EXISTS idx_model_versions_is_champion
    ON model_versions(is_champion);
