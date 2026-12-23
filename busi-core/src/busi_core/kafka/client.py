"""Configure Kafka consumers and producers."""

import os

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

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
