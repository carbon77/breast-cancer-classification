"""Manage the shared resources of an inference service."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress

import asyncpg
from aiokafka import AIOKafkaProducer

from .db.connection import create_pool
from .db.jobs import purge
from .kafka.client import producer


@asynccontextmanager
async def resources() -> AsyncIterator[tuple[asyncpg.Pool, AIOKafkaProducer]]:
    async with AsyncExitStack() as stack:
        pool = await stack.enter_async_context(create_pool())
        writer = await stack.enter_async_context(producer())
        cleanup = asyncio.create_task(purge(pool))
        try:
            yield pool, writer
        finally:
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup
