-- name: ping
SELECT 1;

-- name: purge_expired_jobs
DELETE FROM jobs
WHERE finished + interval '1 month' <= now();

-- name: delete_expired_job
DELETE FROM jobs
WHERE sender = $1 AND id = $2
  AND finished + interval '1 month' <= now();

-- name: insert_job
INSERT INTO jobs (sender, id, fingerprint) VALUES ($1, $2, $3)
ON CONFLICT DO NOTHING;

-- name: registered_job
SELECT fingerprint, attempts, status, payload FROM jobs
WHERE sender = $1 AND id = $2;

-- name: finish_job
UPDATE jobs SET status = $3, payload = $4, finished = now()
WHERE sender = $1 AND id = $2;

-- name: visible_result
SELECT status, payload FROM jobs
WHERE sender = $1 AND id = $2
  AND (finished IS NULL OR finished + interval '1 month' > now());

-- name: visible_results
SELECT id AS job_id, finished AS finished_at, status,
       payload ->> 'model_version' AS model_version,
       payload ->> 'predicted_class' AS predicted_class,
       payload -> 'probabilities' ->> (payload ->> 'predicted_class') AS confidence,
       payload ->> 'detail' AS error
FROM jobs
WHERE sender = $1 AND status IS NOT NULL AND finished IS NOT NULL
  AND finished + interval '1 month' > now()
  AND ($3::timestamptz IS NULL OR (finished, id) < ($3, $4::uuid))
ORDER BY finished DESC, id DESC
LIMIT $2;

-- name: acquire_job_lock
SELECT pg_advisory_lock(hashtextextended($1, 0));

-- name: record_attempt
UPDATE jobs SET attempts = attempts + 1
WHERE sender = $1 AND id = $2;

-- name: save_model_metadata
INSERT INTO model_metadata (id, payload) VALUES (true, $1)
ON CONFLICT (id) DO UPDATE SET payload = EXCLUDED.payload;

-- name: get_model_metadata
SELECT payload FROM model_metadata WHERE id;

-- name: lock_model
SELECT pg_advisory_lock(hashtextextended($1, 1));

-- name: try_lock_model
SELECT pg_try_advisory_lock(hashtextextended($1, 1));

-- name: unlock_model
SELECT pg_advisory_unlock(hashtextextended($1, 1));

-- name: lock_model_shared
SELECT pg_advisory_lock_shared(hashtextextended($1, 1));

-- name: unlock_model_shared
SELECT pg_advisory_unlock_shared(hashtextextended($1, 1));

-- name: active_model
SELECT name FROM active_model WHERE singleton;

-- name: set_active_model
INSERT INTO active_model (singleton, name) VALUES (true, $1)
ON CONFLICT (singleton) DO UPDATE SET name = EXCLUDED.name;

-- name: effective_model
SELECT CASE WHEN (SELECT enabled FROM model_overload WHERE singleton)
    THEN 'baseline'
    ELSE (SELECT name FROM active_model WHERE singleton)
END;

-- name: model_overload
SELECT enabled FROM model_overload WHERE singleton;

-- name: set_model_overload
INSERT INTO model_overload (singleton, enabled) VALUES (true, $1)
ON CONFLICT (singleton) DO UPDATE SET enabled = EXCLUDED.enabled;
