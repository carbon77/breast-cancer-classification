"""FastAPI lifecycle for a single model replica and Kafka consumer."""

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from uuid import UUID

from aiokafka import TopicPartition
from aiokafka.errors import KafkaError
from busi_messaging.broker import JOBS, consumer, resources
from busi_messaging.database import (
    acquire_job_lock,
    fingerprint,
    finish,
    record_attempt,
    register,
    save_model,
)
from fastapi import FastAPI, HTTPException, Request, UploadFile
from opentelemetry import trace
from prometheus_client import Counter

from busi import telemetry
from busi_worker.classification import classify
from busi_worker.inference import BusiPredictor
from busi_worker.metrics import ModelMetrics, metrics
from busi_worker.prepare_model import DEFAULT_CONFIG_PATH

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


def infer(model, message, heatmap):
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


async def execute(db, model, message, sender, job, heatmap):
    row = await register(db, sender, job, fingerprint(message.body, heatmap))
    if row["status"]:
        return row["status"], json.loads(row["payload"])
    status, payload = (
        500,
        {"detail": "Не удалось выполнить инференс после трёх попыток."},
    )
    for previous in range(row["attempts"], 3):
        if previous:
            await asyncio.sleep(previous)
        await record_attempt(db, sender, job)
        attempts.inc()
        try:
            payload = await asyncio.to_thread(infer, model, message, heatmap)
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


async def process_record(pool, writer, model, record):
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


async def consume_jobs(pool, writer, model):
    while True:
        try:
            async with consumer(JOBS, group_id="busi-workers") as reader:
                async for record in reader:
                    await process_record(pool, writer, model, record)
                    partition = TopicPartition(record.topic, record.partition)
                    await reader.commit({partition: record.offset + 1})
        except Exception:
            # Restart at the last committed offset after a rebalance or outage.
            logging.exception("Kafka job consumption interrupted")
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(app):
    model = BusiPredictor(
        os.environ.get("MODEL_CONFIG_PATH") or DEFAULT_CONFIG_PATH,
        model_path=os.environ.get("MODEL_PATH") or None,
        expected_version=os.environ.get("MODEL_VERSION") or None,
    )
    model_metrics.model.info({"model_version": model.model_version})
    async with resources() as (pool, writer):
        metadata = dict(
            model_name=model.model_name,
            model_version=model.model_version,
            classes=model.classes,
            heatmap_available=model.heatmap_model is not None,
        )
        await save_model(pool, metadata)

        task = asyncio.create_task(consume_jobs(pool, writer, model))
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
async def health(request: Request):
    if request.state.consumer_task.done():
        raise HTTPException(503, "Обработка заданий остановлена.")
    try:
        await request.state.writer.partitions_for(JOBS)
    except KafkaError as error:
        raise HTTPException(503, "Kafka недоступна.") from error
    return {"status": "ok"}
