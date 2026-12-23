"""Kafka transport shared by image sources and inference workers."""

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from uuid import UUID

import asyncpg
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition

from .database import purge

JOBS = "busi.jobs"
API_REPLIES = "busi.reply.api"
UI_REPLIES = "busi.reply.streamlit"
MAX_RECORD_BYTES = 16 * 1024**2


def bootstrap_servers() -> str:
    return os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


def producer() -> AIOKafkaProducer:
    return AIOKafkaProducer(
        bootstrap_servers=bootstrap_servers(),
        enable_idempotence=True,
        max_request_size=MAX_RECORD_BYTES,
    )


def consumer(*topics: str, group_id: str | None = None) -> AIOKafkaConsumer:
    return AIOKafkaConsumer(
        *topics,
        bootstrap_servers=bootstrap_servers(),
        group_id=group_id,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_partition_fetch_bytes=MAX_RECORD_BYTES,
    )


@asynccontextmanager
async def resources() -> AsyncIterator[tuple[asyncpg.Pool, AIOKafkaProducer]]:
    async with AsyncExitStack() as stack:
        pool = await stack.enter_async_context(
            asyncpg.create_pool(os.environ["DATABASE_URL"], min_size=1, max_size=10)
        )
        writer = await stack.enter_async_context(producer())
        cleanup = asyncio.create_task(purge(pool))
        try:
            yield pool, writer
        finally:
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup


async def publish_job(
    writer: AIOKafkaProducer,
    body: bytes,
    job: UUID | str,
    reply_topic: str,
    headers: Mapping[str, object],
) -> None:
    fields = {"reply_to": reply_topic, **headers}
    encoded = [
        (
            key,
            str(value).lower().encode()
            if isinstance(value, bool)
            else str(value).encode(),
        )
        for key, value in fields.items()
    ]
    await writer.send_and_wait(JOBS, body, key=str(job).encode(), headers=encoded)


@asynccontextmanager
async def reply_reader(topic: str) -> AsyncIterator[AIOKafkaConsumer]:
    # Replies have one partition per source. Capture the end offset before
    # publishing: a fast worker can reply before the first fetch.
    async with consumer() as reader:
        partition = TopicPartition(topic, 0)
        reader.assign([partition])
        offsets = await reader.end_offsets([partition])
        reader.seek(partition, offsets[partition])
        yield reader


async def receive_reply(reader: AIOKafkaConsumer, job: UUID | str) -> bytes | None:
    key = str(job).encode()
    async for record in reader:
        if record.key == key:
            return record.value
    raise ConnectionError("Kafka reply reader stopped")
