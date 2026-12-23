"""PostgreSQL operations for inference jobs and their results."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping
from datetime import datetime
from typing import cast
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy
from fastapi import HTTPException

from .queries import query_resolver

DatabaseConnection = asyncpg.Connection | PoolConnectionProxy


def fingerprint(body: bytes, heatmap: bool) -> bytes:
    digest = hashlib.sha256(body)
    digest.update(bytes([heatmap]))
    return digest.digest()


async def purge(pool: asyncpg.Pool) -> None:
    while True:
        try:
            await pool.execute(query_resolver.resolve("purge_expired_jobs"))
        except (asyncpg.PostgresError, OSError):
            logging.exception("Result cleanup failed")
        await asyncio.sleep(300)


async def register(
    db: DatabaseConnection, sender: str, job: UUID, digest: bytes
) -> asyncpg.Record:
    await db.execute(query_resolver.resolve("delete_expired_job"), sender, job)
    await db.execute(query_resolver.resolve("insert_job"), sender, job, digest)
    row = cast(
        asyncpg.Record,
        await db.fetchrow(query_resolver.resolve("registered_job"), sender, job),
    )
    if row["fingerprint"] != digest:
        raise HTTPException(409, "Идентификатор уже используется для другого снимка.")
    return row


async def finish(
    db: DatabaseConnection,
    sender: str,
    job: UUID,
    status: int,
    payload: Mapping[str, object],
) -> None:
    await db.execute(
        query_resolver.resolve("finish_job"), sender, job, status, json.dumps(payload)
    )


async def get_result(
    pool: asyncpg.Pool, sender: str, job: UUID
) -> asyncpg.Record | None:
    return await pool.fetchrow(query_resolver.resolve("visible_result"), sender, job)


async def list_results(
    pool: asyncpg.Pool,
    sender: str,
    limit: int,
    before: datetime | None,
    before_job: UUID | None,
) -> list[asyncpg.Record]:
    return await pool.fetch(
        query_resolver.resolve("visible_results"), sender, limit, before, before_job
    )


async def acquire_job_lock(db: DatabaseConnection, sender: str, job: UUID) -> None:
    # The pool releases this session lock when the connection is returned.
    await db.execute(query_resolver.resolve("acquire_job_lock"), sender + str(job))


async def record_attempt(db: DatabaseConnection, sender: str, job: UUID) -> None:
    await db.execute(query_resolver.resolve("record_attempt"), sender, job)


async def save_model(pool: asyncpg.Pool, metadata: Mapping[str, object]) -> None:
    await pool.execute(
        query_resolver.resolve("save_model_metadata"), json.dumps(metadata)
    )


async def get_model(pool: asyncpg.Pool) -> str | None:
    return await pool.fetchval(query_resolver.resolve("get_model_metadata"))
