"""Read saved inference results and paginated history."""

from datetime import datetime
from uuid import UUID

import asyncpg

from .queries import query_resolver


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
