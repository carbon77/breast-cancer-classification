"""Отправка заданий в Kafka и разбор результатов модели."""

import asyncio
import json
import logging
from uuid import uuid4

from aiokafka.errors import KafkaError
from busi_core import telemetry
from busi_core.kafka.client import producer
from busi_core.kafka.jobs import publish_job, receive_reply, reply_reader
from busi_core.kafka.topics import JOBS, UI_REPLIES
from opentelemetry import trace
from opentelemetry.context import Context

from .predictions import (
    INVALID_RESPONSE,
    UPLOAD_ERRORS,
    parse_heatmap,
    parse_prediction,
)

logger = logging.getLogger(__name__)


async def exchange_prediction(content: bytes, headers: dict, job_id: str) -> bytes:
    async with producer() as writer, reply_reader(UI_REPLIES) as reader:
        await publish_job(writer, content, job_id, UI_REPLIES, headers)
        return await receive_reply(reader, job_id)


def request_inference(content: bytes, *, include_heatmap: bool = False) -> dict:
    job_id = str(uuid4())
    with telemetry.get_tracer("busi-frontend").start_as_current_span(
        "publish busi.jobs",
        context=Context(),
        kind=trace.SpanKind.PRODUCER,
        attributes={
            "messaging.system": "kafka",
            "messaging.destination.name": JOBS,
            "busi.heatmap.mode": str(include_heatmap).lower(),
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        headers = {"include_heatmap": include_heatmap}
        telemetry.TRACE_CONTEXT.inject(headers)
        try:
            body = asyncio.run(exchange_prediction(content, headers, job_id))
        except (KafkaError, OSError) as error:
            telemetry.mark_error(span, "broker_error")
            logger.warning("Kafka request failed: job_id=%s", job_id)
            raise ValueError("Не удалось получить ответ через Kafka.") from error
        try:
            reply = json.loads(body)
            status = reply["status"]
            result = reply["result"]
            if not isinstance(result, dict) or type(status) is not int:
                raise TypeError
        except (KeyError, TypeError, ValueError):
            telemetry.mark_error(span, "invalid_response")
            raise ValueError(INVALID_RESPONSE) from None
        if status != 200:
            telemetry.mark_error(span, "prediction_failed")
            raise ValueError(
                UPLOAD_ERRORS.get(status, "Воркер не смог обработать снимок.")
            )
        return result


def request_prediction(content: bytes) -> tuple[str, dict[str, float], str]:
    return parse_prediction(request_inference(content))


def request_heatmap(
    content: bytes, *, predicted_class: str, model_version: str
) -> tuple[str, bytes]:
    return parse_heatmap(
        request_inference(content, include_heatmap=True),
        predicted_class=predicted_class,
        model_version=model_version,
    )
