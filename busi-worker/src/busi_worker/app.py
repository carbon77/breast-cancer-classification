"""FastAPI lifecycle for a single model replica and Kafka consumer."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from typing import TypedDict
from uuid import UUID

from aiokafka import AIOKafkaProducer, ConsumerRecord
from aiokafka.errors import KafkaError
from asyncpg import Pool
from busi_core import telemetry
from busi_core.db.connection import DatabaseConnection
from busi_core.db.jobs import (
    acquire_job_lock,
    fingerprint,
    finish,
    record_attempt,
    register,
)
from busi_core.kafka.client import consumer
from busi_core.kafka.topics import JOBS, WORKER_GROUP
from busi_core.serving import resources
from busi_core.triton.catalog import ModelEntry, adaptive_enabled, catalog
from busi_core.triton.control import ensure_loaded, selected
from fastapi import FastAPI, HTTPException, Request, UploadFile
from opentelemetry import trace
from prometheus_client import Counter, Gauge

from busi_worker.classification import classify
from busi_worker.metrics import ModelMetrics, metrics
from busi_worker.overload import LagPolicy, monitor
from busi_worker.remote import PredictionResult, TritonPredictor

model_metrics = ModelMetrics()
attempts = Counter(
    "busi_worker_attempts", "Model execution attempts.", registry=model_metrics.registry
)
completed = Counter(
    "busi_worker_jobs",
    "Final job outcomes.",
    ["outcome"],
    registry=model_metrics.registry,
)
group_lag_metric = Gauge(
    "busi_worker_adaptive_lag",
    "Total Kafka worker group lag observed by the adaptive model controller.",
    registry=model_metrics.registry,
)
fallback_metric = Gauge(
    "busi_worker_adaptive_fallback",
    "Whether the adaptive model controller has enabled baseline (1 or 0).",
    registry=model_metrics.registry,
)
group_lag_metric.set(float("nan"))
fallback_metric.set(float("nan"))


def infer(
    model: TritonPredictor, message: JobMessage, heatmap: bool
) -> PredictionResult:
    with telemetry.get_tracer("busi-worker").start_as_current_span(
        "process busi.jobs",
        context=telemetry.TRACE_CONTEXT.extract(message.headers),
        kind=trace.SpanKind.CONSUMER,
    ):
        with BytesIO(message.body) as stream:
            file = UploadFile(stream, size=len(message.body))
            token = telemetry.MODEL_SERVICE.set("busi-worker")
            try:
                return classify(file, heatmap, model, model_metrics)
            finally:
                telemetry.MODEL_SERVICE.reset(token)


async def execute(
    db: DatabaseConnection,
    model: Mapping[str, ModelEntry],
    message: JobMessage,
    sender: str,
    job: UUID,
    heatmap: bool,
) -> tuple[int, Mapping[str, object]]:
    row = await register(db, sender, job, fingerprint(message.body, heatmap))
    if row["status"]:
        return row["status"], json.loads(row["payload"])
    status = 500
    payload: Mapping[str, object] = {
        "detail": "Не удалось выполнить инференс после трёх попыток.",
    }
    async with selected(db, model) as entry:
        predictor = TritonPredictor(entry)
        model_metrics.model.info({"model_version": predictor.model_version})
        for previous in range(row["attempts"], 3):
            if previous:
                await asyncio.sleep(previous)
            await record_attempt(db, sender, job)
            attempts.inc()
            try:
                await ensure_loaded(db, predictor.model_version)
                payload = await asyncio.to_thread(infer, predictor, message, heatmap)
                status = 200
                break
            except HTTPException as error:
                status, payload = error.status_code, {"detail": error.detail}
                break
            except Exception:
                logging.exception("Model execution failed")
    await finish(db, sender, job, status, payload)
    completed.labels("success" if status == 200 else "error").inc()
    return status, payload


@dataclass
class JobMessage:
    body: bytes
    headers: dict[str, str]


async def process_record(
    pool: Pool,
    writer: AIOKafkaProducer,
    model: Mapping[str, ModelEntry],
    record: ConsumerRecord[bytes | None, bytes | None],
) -> None:
    try:
        job = UUID((record.key or b"").decode())
        headers = {
            key: value.decode() for key, value in record.headers if value is not None
        }
        sender = headers["reply_to"]
        if not re.fullmatch(r"busi\.reply\.[A-Za-z0-9._-]{1,230}", sender):
            raise ValueError
        mode = headers.get("include_heatmap", "false")
        if mode not in ("true", "false") or record.value is None:
            raise ValueError
    except (ValueError, KeyError):
        logging.warning(
            "Invalid job envelope at partition=%s offset=%s",
            record.partition,
            record.offset,
        )
        return

    async with pool.acquire() as db:
        await acquire_job_lock(db, sender, job)
        try:
            status, payload = await execute(
                db,
                model,
                JobMessage(record.value, headers),
                sender,
                job,
                mode == "true",
            )
        except HTTPException as error:
            status, payload = error.status_code, {"detail": error.detail}
    await writer.send_and_wait(
        sender,
        json.dumps({"status": status, "result": payload}).encode(),
        key=record.key,
        partition=0,
    )


async def consume_jobs(
    pool: Pool,
    writer: AIOKafkaProducer,
    model: Mapping[str, ModelEntry],
    policy: LagPolicy | None,
) -> None:
    while True:
        try:
            async with consumer(JOBS, group_id=WORKER_GROUP) as reader:
                controller = (
                    asyncio.create_task(
                        monitor(
                            pool,
                            reader,
                            model,
                            policy,
                            group_lag_metric,
                            fallback_metric,
                        )
                    )
                    if policy is not None
                    else None
                )
                try:
                    async for record in reader:
                        await process_record(pool, writer, model, record)
                        await reader.commit()
                finally:
                    if controller is not None:
                        controller.cancel()
                        with suppress(asyncio.CancelledError):
                            await controller
        except Exception:
            # Restart at the last committed offset after a rebalance or outage.
            logging.exception("Kafka job consumption interrupted")
            await asyncio.sleep(2)


class LifespanState(TypedDict):
    writer: AIOKafkaProducer
    consumer_task: asyncio.Task[None]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[LifespanState]:
    model = catalog()
    policy = LagPolicy.from_env() if adaptive_enabled() else None
    async with resources() as (pool, writer):
        task = asyncio.create_task(consume_jobs(pool, writer, model, policy))
        try:
            yield {"writer": writer, "consumer_task": task}
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="busi-worker", lifespan=lifespan)
app.state.metrics = model_metrics
app.get("/metrics")(metrics)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    if request.state.consumer_task.done():
        raise HTTPException(503, "Обработка заданий остановлена.")
    try:
        await request.state.writer.partitions_for(JOBS)
    except KafkaError as error:
        raise HTTPException(503, "Kafka недоступна.") from error
    return {"status": "ok"}
