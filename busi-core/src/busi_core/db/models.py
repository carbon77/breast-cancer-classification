"""Read and write model selection state in PostgreSQL."""

import json
from collections.abc import Mapping

from asyncpg import Pool

from .connection import DatabaseConnection
from .queries import query_resolver


async def model_name(db: DatabaseConnection | Pool, query: str) -> str | None:
    return await db.fetchval(query_resolver.resolve(query))


async def save_preferred_model(db: DatabaseConnection, name: str) -> None:
    await db.execute(query_resolver.resolve("set_active_model"), name)


async def save_model(pool: Pool, metadata: Mapping[str, object]) -> None:
    await pool.execute(
        query_resolver.resolve("save_model_metadata"), json.dumps(metadata)
    )


async def get_model(pool: Pool) -> str | None:
    return await pool.fetchval(query_resolver.resolve("get_model_metadata"))
