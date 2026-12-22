"""PostgreSQL operations for inference jobs and their results."""

import asyncio
import hashlib
import json
import logging

import asyncpg
from fastapi import HTTPException

VISIBLE = "(finished IS NULL OR finished + interval '1 month' > now())"


def fingerprint(body, heatmap):
    digest = hashlib.sha256(body)
    digest.update(bytes([heatmap]))
    return digest.digest()


async def purge(pool):
    while True:
        try:
            await pool.execute(
                "DELETE FROM jobs WHERE finished + interval '1 month' <= now()"
            )
        except (asyncpg.PostgresError, OSError):
            logging.exception("Result cleanup failed")
        await asyncio.sleep(300)


async def register(db, sender, job, digest):
    await db.execute(
        """DELETE FROM jobs WHERE sender=$1 AND id=$2
           AND finished + interval '1 month' <= now()""",
        sender,
        job,
    )
    await db.execute(
        """INSERT INTO jobs(sender,id,fingerprint) VALUES ($1,$2,$3)
           ON CONFLICT DO NOTHING""",
        sender,
        job,
        digest,
    )
    row = await db.fetchrow(
        "SELECT fingerprint,attempts,status,payload FROM jobs WHERE sender=$1 AND id=$2",
        sender,
        job,
    )
    if row["fingerprint"] != digest:
        raise HTTPException(409, "Идентификатор уже используется для другого снимка.")
    return row


async def finish(db, sender, job, status, payload):
    await db.execute(
        """UPDATE jobs SET status=$3,payload=$4,finished=now()
           WHERE sender=$1 AND id=$2""",
        sender,
        job,
        status,
        json.dumps(payload),
    )


async def get_result(pool, sender, job):
    return await pool.fetchrow(
        f"SELECT status,payload FROM jobs WHERE sender=$1 AND id=$2 AND {VISIBLE}",
        sender,
        job,
    )


async def acquire_job_lock(db, sender, job):
    # The pool releases this session lock when the connection is returned.
    await db.execute(
        "SELECT pg_advisory_lock(hashtextextended($1,0))", sender + str(job)
    )


async def record_attempt(db, sender, job):
    await db.execute(
        "UPDATE jobs SET attempts=attempts+1 WHERE sender=$1 AND id=$2", sender, job
    )


async def save_model(pool, metadata):
    await pool.execute(
        """INSERT INTO model_metadata(id, payload) VALUES(true,$1)
           ON CONFLICT(id) DO UPDATE SET payload=EXCLUDED.payload""",
        json.dumps(metadata),
    )


async def get_model(pool):
    return await pool.fetchval("SELECT payload FROM model_metadata WHERE id")
