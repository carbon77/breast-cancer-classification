-- migrate:up
-- Older deployments already have these tables and may contain results.
CREATE TABLE IF NOT EXISTS jobs (
    sender text NOT NULL,
    id uuid NOT NULL,
    fingerprint bytea NOT NULL,
    attempts integer NOT NULL DEFAULT 0,
    status integer,
    payload jsonb,
    finished timestamptz,
    PRIMARY KEY (sender, id)
);

CREATE INDEX IF NOT EXISTS jobs_finished ON jobs (finished)
    WHERE finished IS NOT NULL;

CREATE TABLE IF NOT EXISTS model_metadata (
    id boolean PRIMARY KEY,
    payload jsonb NOT NULL
);

-- migrate:down
DROP TABLE model_metadata;
DROP TABLE jobs;
