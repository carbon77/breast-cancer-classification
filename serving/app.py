"""HTTP API для инференса модели BUSI на CPU."""

import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from serving.inference import BusiPredictor
from serving.prepare_model import DEFAULT_CONFIG_PATH

request_logger = logging.getLogger("serving.requests")
if not request_logger.handlers:
    request_logger.addHandler(logging.StreamHandler(sys.stdout))
request_logger.setLevel(logging.INFO)
request_logger.propagate = False

Probability = Annotated[float, Field(ge=0, le=1)]


class ClassProbabilities(BaseModel):
    normal: Probability
    benign: Probability
    malignant: Probability


class PredictionResponse(BaseModel):
    predicted_class: Literal["normal", "benign", "malignant"]
    probabilities: ClassProbabilities
    model_version: str


class ImageErrorResponse(BaseModel):
    detail: str


class ModelInfoResponse(BaseModel):
    model_name: str | None
    model_version: str
    classes: tuple[str, ...]
    heatmap_available: bool = False


def create_app(config_path: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, BusiPredictor]]:
        path = config_path
        if path is None:
            path = os.environ.get("MODEL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
        yield {"predictor": BusiPredictor(path)}

    app = FastAPI(title="BUSI Inference API", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = uuid4().hex
        started = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            request_logger.info(
                json.dumps(
                    {
                        "request_id": request_id,
                        "status_code": status_code,
                        "duration_ms": round((perf_counter() - started) * 1000, 3),
                    }
                )
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info(request: Request) -> ModelInfoResponse:
        predictor = request.state.predictor
        return ModelInfoResponse(
            model_name=predictor.model_name,
            model_version=predictor.model_version,
            classes=predictor.classes,
        )

    @app.post(
        "/api/v1/predict",
        response_model=PredictionResponse,
        responses={
            400: {"model": ImageErrorResponse, "description": "Повреждённый файл"},
            415: {"model": ImageErrorResponse, "description": "Формат кроме PNG"},
        },
    )
    def predict(
        request: Request, file: Annotated[UploadFile, File(description="Снимок PNG")]
    ) -> dict:
        with ExitStack() as stack:
            try:
                image = stack.enter_context(Image.open(file.file))
                if image.format != "PNG":
                    raise HTTPException(
                        status_code=415, detail="Поддерживаются только изображения PNG."
                    )
                image.verify()
                image = stack.enter_context(Image.open(file.file))
                image.load()
            except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
                raise HTTPException(
                    status_code=400, detail="Не удалось прочитать изображение."
                ) from None

            return request.state.predictor.predict(image)

    return app


app = create_app()
