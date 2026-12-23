"""HTTP gateway. Model execution belongs to the AMQP consumer."""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, TypedDict
from urllib.parse import urlencode
from uuid import UUID, uuid4

from aiokafka import AIOKafkaProducer
from asyncpg import Pool
from busi_core import telemetry
from busi_core.db.jobs import fingerprint, register
from busi_core.db.queries import query_resolver
from busi_core.db.results import get_result, list_results
from busi_core.images.limits import MAX_FILE_BYTES, MAX_REQUEST_BYTES, UPLOAD_TOO_LARGE
from busi_core.kafka.jobs import publish_job, receive_reply, reply_reader
from busi_core.kafka.topics import API_REPLIES, JOBS
from busi_core.serving import resources
from busi_core.triton.catalog import ModelEntry, ModelMetadata, catalog, metadata
from busi_core.triton.control import active, switch
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel

from busi_api.metrics import PREDICT_PATH, ApiMetrics, metrics
from busi_api.middleware import internal_server_error, log_request


class LifespanState(TypedDict):
    pool: Pool
    writer: AIOKafkaProducer
    models: dict[str, ModelEntry]


Sender = Annotated[str, Query(pattern=r"^busi\.reply\.[A-Za-z0-9._-]{1,230}$")]


class ResultSummary(BaseModel):
    job_id: UUID
    finished_at: datetime
    status: int
    model_version: str | None
    predicted_class: str | None
    confidence: float | None
    error: str | None


class ResultCursor(BaseModel):
    before: AwareDatetime
    before_job: UUID


class ResultsPage(BaseModel):
    items: list[ResultSummary]
    next_cursor: ResultCursor | None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[LifespanState]:
    models = catalog()
    async with resources() as (pool, writer):
        yield LifespanState(pool=pool, writer=writer, models=models)


app = FastAPI(title="busi-api", lifespan=lifespan)
app.state.metrics = ApiMetrics()
app.middleware("http")(log_request)
app.add_exception_handler(500, internal_server_error)
app.get("/metrics")(metrics)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    await request.state.pool.fetchval(query_resolver.resolve("ping"))
    await request.state.writer.partitions_for(JOBS)
    return {"status": "ok"}


@app.get("/models/info")
async def model_info(request: Request) -> ModelMetadata:
    return metadata(request.state.models[await active(request.state.pool)])


@app.put("/models/{name}/active")
async def select_model(name: str, request: Request) -> ModelMetadata:
    async with request.state.pool.acquire() as db:
        return await switch(db, request.state.models, name)


@app.get("/models/results")
async def results(
    request: Request,
    sender: Sender,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    before: AwareDatetime | None = None,
    before_job: UUID | None = None,
) -> ResultsPage:
    if (before is None) != (before_job is None):
        raise HTTPException(422, "Передайте before и before_job вместе.")
    rows = await list_results(request.state.pool, sender, limit + 1, before, before_job)
    items = [ResultSummary.model_validate(dict(row)) for row in rows[:limit]]
    next_cursor = None
    if len(rows) > limit:
        last = items[-1]
        next_cursor = ResultCursor(before=last.finished_at, before_job=last.job_id)
    return ResultsPage(items=items, next_cursor=next_cursor)


@app.get("/models/results/{job}")
async def result(
    job: UUID, request: Request, sender: Sender = API_REPLIES
) -> JSONResponse:
    row = await get_result(request.state.pool, sender, job)
    if row is None:
        raise HTTPException(404, "Задание не найдено.")
    if row["status"]:
        return JSONResponse(json.loads(row["payload"]), status_code=row["status"])
    location = request.url_for("result", job=job).path
    if sender != API_REPLIES:
        location += "?" + urlencode({"sender": sender})
    return JSONResponse(
        {"job_id": str(job), "status_url": location}, 202, {"Location": location}
    )


@app.post(PREDICT_PATH, max_body_size=MAX_REQUEST_BYTES)
async def predict(
    request: Request, file: UploadFile, include_heatmap: bool = False
) -> JSONResponse:
    try:
        job = (
            UUID(request.headers["X-Job-ID"])
            if "X-Job-ID" in request.headers
            else uuid4()
        )
    except ValueError:
        raise HTTPException(422, "X-Job-ID должен быть UUID.") from None
    body = await file.read(MAX_FILE_BYTES + 1)
    if len(body) > MAX_FILE_BYTES:
        raise HTTPException(413, UPLOAD_TOO_LARGE)
    state = request.state
    headers = {"include_heatmap": include_heatmap}
    telemetry.TRACE_CONTEXT.inject(headers)
    async with reply_reader(API_REPLIES) as reader:
        async with state.pool.acquire() as db, db.transaction():
            row = await register(
                db, API_REPLIES, job, fingerprint(body, include_heatmap)
            )
            if row["status"]:
                return JSONResponse(
                    json.loads(row["payload"]), status_code=row["status"]
                )
            await publish_job(state.writer, body, job, API_REPLIES, headers)
        timeout = float(
            os.getenv(
                "HEATMAP_WAIT_SECONDS" if include_heatmap else "PREDICT_WAIT_SECONDS",
                "55" if include_heatmap else "8",
            )
        )
        try:
            await asyncio.wait_for(receive_reply(reader, job), timeout)
        except TimeoutError:
            pass
    return await result(job, request)
