-- Migration: add explicit retrain outcome tracking to monitoring_state
-- Run once on PostgreSQL

ALTER TABLE monitoring_state
    ADD COLUMN IF NOT EXISTS last_retrain_status TEXT NOT NULL DEFAULT 'none';

ALTER TABLE monitoring_state
    ADD COLUMN IF NOT EXISTS last_retrain_reason TEXT;

CREATE INDEX IF NOT EXISTS idx_monitoring_state_last_retrain_status
    ON monitoring_state(last_retrain_status);
