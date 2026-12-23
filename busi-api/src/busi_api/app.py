"""HTTP gateway. Model execution belongs to the AMQP consumer."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from busi_messaging.broker import (
    API_REPLIES,
    JOBS,
    publish_job,
    receive_reply,
    reply_reader,
    resources,
)
from busi_messaging.database import fingerprint, get_result, register
from busi_messaging.queries import query_resolver
from busi_messaging.triton import active, catalog, metadata, switch
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from busi import telemetry
from busi.image_limits import MAX_FILE_BYTES, MAX_REQUEST_BYTES, UPLOAD_TOO_LARGE
from busi_api.metrics import PREDICT_PATH, ApiMetrics, metrics
from busi_api.middleware import internal_server_error, log_request


@asynccontextmanager
async def lifespan(app):
    models = catalog()
    async with resources() as (pool, writer):
        yield dict(pool=pool, writer=writer, models=models)


app = FastAPI(title="busi-api", lifespan=lifespan)
app.state.metrics = ApiMetrics()
app.middleware("http")(log_request)
app.add_exception_handler(500, internal_server_error)
app.get("/metrics")(metrics)


@app.get("/health")
async def health(request: Request):
    await request.state.pool.fetchval(query_resolver.resolve("ping"))
    await request.state.writer.partitions_for(JOBS)
    return {"status": "ok"}


@app.get("/model-info")
async def model_info(request: Request):
    return metadata(request.state.models[await active(request.state.pool)])


@app.put("/api/v1/models/{name}/active")
async def select_model(name: str, request: Request):
    async with request.state.pool.acquire() as db:
        return await switch(db, request.state.models, name)


@app.get("/api/v1/results/{job}")
async def result(job: UUID, request: Request):
    row = await get_result(request.state.pool, API_REPLIES, job)
    if row is None:
        raise HTTPException(404, "Задание не найдено.")
    if row["status"]:
        return JSONResponse(json.loads(row["payload"]), status_code=row["status"])
    location = f"/api/v1/results/{job}"
    return JSONResponse(
        {"job_id": str(job), "status_url": location}, 202, {"Location": location}
    )


@app.post(PREDICT_PATH, max_body_size=MAX_REQUEST_BYTES)
async def predict(request: Request, file: UploadFile, include_heatmap: bool = False):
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
