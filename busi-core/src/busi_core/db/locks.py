"""Session locks for coordinating model operations."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .connection import DatabaseConnection
from .queries import query_resolver


@asynccontextmanager
async def lock(
    db: DatabaseConnection, key: str, *, shared: bool = False
) -> AsyncIterator[None]:
    # Session locks span the short autocommit statements that publish a switch.
    acquire, release = (
        ("lock_model_shared", "unlock_model_shared")
        if shared
        else ("lock_model", "unlock_model")
    )
    await db.execute(query_resolver.resolve(acquire), key)
    try:
        yield
    finally:
        await db.execute(query_resolver.resolve(release), key)
