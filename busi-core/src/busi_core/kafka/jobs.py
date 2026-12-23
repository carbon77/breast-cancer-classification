"""Send inference jobs and correlate Kafka replies."""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from uuid import UUID

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition

from .client import consumer
from .topics import JOBS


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
