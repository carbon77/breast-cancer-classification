"""PostgreSQL operations for inference jobs and their results."""

import asyncio
import hashlib
import json
import logging

import asyncpg
from fastapi import HTTPException

from .queries import query_resolver


def fingerprint(body, heatmap):
    digest = hashlib.sha256(body)
    digest.update(bytes([heatmap]))
    return digest.digest()


async def purge(pool):
    while True:
        try:
            await pool.execute(query_resolver.resolve("purge_expired_jobs"))
        except (asyncpg.PostgresError, OSError):
            logging.exception("Result cleanup failed")
        await asyncio.sleep(300)


async def register(db, sender, job, digest):
    await db.execute(query_resolver.resolve("delete_expired_job"), sender, job)
    await db.execute(query_resolver.resolve("insert_job"), sender, job, digest)
    row = await db.fetchrow(query_resolver.resolve("registered_job"), sender, job)
    if row["fingerprint"] != digest:
        raise HTTPException(409, "Идентификатор уже используется для другого снимка.")
    return row


async def finish(db, sender, job, status, payload):
    await db.execute(
        query_resolver.resolve("finish_job"), sender, job, status, json.dumps(payload)
    )


async def get_result(pool, sender, job):
    return await pool.fetchrow(query_resolver.resolve("visible_result"), sender, job)


async def acquire_job_lock(db, sender, job):
    # The pool releases this session lock when the connection is returned.
    await db.execute(query_resolver.resolve("acquire_job_lock"), sender + str(job))


async def record_attempt(db, sender, job):
    await db.execute(query_resolver.resolve("record_attempt"), sender, job)


async def save_model(pool, metadata):
    await pool.execute(
        query_resolver.resolve("save_model_metadata"), json.dumps(metadata)
    )


async def get_model(pool):
    return await pool.fetchval(query_resolver.resolve("get_model_metadata"))
