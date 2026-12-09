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

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from serving.heatmap import HeatmapMethod
from serving.inference import BusiPredictor
from serving.prepare_model import DEFAULT_CONFIG_PATH

request_logger = logging.getLogger("serving.requests")
if not request_logger.handlers:
    request_logger.addHandler(logging.StreamHandler(sys.stdout))
request_logger.setLevel(logging.INFO)
request_logger.propagate = False

Probability = Annotated[float, Field(ge=0, le=1)]
MAX_FILE_BYTES = 10 * 1024**2
MAX_REQUEST_BYTES = 11 * 1024**2
MAX_IMAGE_PIXELS = 16_000_000
INVALID_IMAGE = "Не удалось прочитать изображение."
UNSUPPORTED_IMAGE = "Поддерживаются только изображения PNG."
UPLOAD_TOO_LARGE = "Лимиты загрузки: файл 10 МиБ, запрос 11 МиБ, изображение 16 Мп."


class ClassProbabilities(BaseModel):
    normal: Probability
    benign: Probability
    malignant: Probability


class HeatmapImageResponse(BaseModel):
    available: Literal[True]
    method: HeatmapMethod
    format: Literal["png"]
    image_base64: str


class HeatmapUnavailableResponse(BaseModel):
    available: Literal[False]


class PredictionResponse(BaseModel):
    predicted_class: Literal["normal", "benign", "malignant"]
    probabilities: ClassProbabilities
    model_version: str
    heatmap: (
        Annotated[
            HeatmapImageResponse | HeatmapUnavailableResponse,
            Field(discriminator="available"),
        ]
        | None
    ) = None


class ImageErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfoResponse(BaseModel):
    model_name: str | None
    model_version: str
    classes: tuple[str, ...]
    heatmap_available: bool


def create_app(config_path: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, BusiPredictor]]:
        path = config_path
        if path is None:
            path = os.environ.get("MODEL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
        predictor = BusiPredictor(
            path,
            model_path=os.environ.get("MODEL_PATH") or None,
            expected_version=os.environ.get("MODEL_VERSION") or None,
        )
        yield {"predictor": predictor}

    app = FastAPI(
        title="BUSI Inference API",
        version="1.0.0",
        description="Классификация УЗИ-изображений на CPU. API исследовательского прототипа.",
        lifespan=lifespan,
    )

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
            if status_code == 413:
                # Ограничитель тела FastAPI может ответить обычным текстом.
                return JSONResponse({"detail": UPLOAD_TOO_LARGE}, status_code=413)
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

    @app.get(
        "/health",
        tags=["Сервис"],
        summary="Готовность к инференсу",
        responses={503: {"description": "Модель ещё не загружена"}},
    )
    def health(request: Request) -> HealthResponse:
        """Отвечает после загрузки модели и успешного пробного предсказания."""
        if getattr(request.state, "predictor", None) is None:
            raise HTTPException(status_code=503, detail="Модель ещё не загружена.")
        return HealthResponse(status="ok")

    @app.get("/model-info", tags=["Сервис"], summary="Загруженная модель")
    def model_info(request: Request) -> ModelInfoResponse:
        predictor = request.state.predictor
        return ModelInfoResponse(
            model_name=predictor.model_name,
            model_version=predictor.model_version,
            classes=predictor.classes,
            heatmap_available=predictor.heatmap_model is not None,
        )

    @app.post(
        "/api/v1/predict",
        tags=["Инференс"],
        summary="Классифицировать один снимок",
        max_body_size=MAX_REQUEST_BYTES,
        response_model=PredictionResponse,
        response_model_exclude_none=True,
        responses={
            200: {
                "content": {
                    "application/json": {
                        "example": {
                            "predicted_class": "benign",
                            "probabilities": {
                                "normal": 0.1,
                                "benign": 0.85,
                                "malignant": 0.05,
                            },
                            "model_version": "vit_tiny-seed42-f0fb0620553c9f14",
                        }
                    }
                }
            },
            400: {
                "model": ImageErrorResponse,
                "description": "Пустой или повреждённый файл либо некорректная форма",
                "content": {"application/json": {"example": {"detail": INVALID_IMAGE}}},
            },
            413: {
                "model": ImageErrorResponse,
                "description": "Превышен лимит файла, запроса или числа пикселей",
                "content": {
                    "application/json": {"example": {"detail": UPLOAD_TOO_LARGE}}
                },
            },
            415: {
                "model": ImageErrorResponse,
                "description": "Распознан формат изображения, отличный от PNG",
                "content": {
                    "application/json": {"example": {"detail": UNSUPPORTED_IMAGE}}
                },
            },
        },
    )
    def predict(
        request: Request,
        file: Annotated[
            UploadFile, File(description="Файл PNG до 10 МиБ и 16 мегапикселей.")
        ],
        include_heatmap: Annotated[
            bool,
            Query(
                description="Построить PNG-наложение Grad-CAM или Attention Rollout."
            ),
        ] = False,
    ) -> dict:
        """Принимает один PNG. Общий размер multipart-запроса ограничен 11 МиБ."""
        if file.size is not None and file.size > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE)

        with ExitStack() as stack:
            try:
                image = stack.enter_context(Image.open(file.file))
                if image.format != "PNG":
                    raise HTTPException(status_code=415, detail=UNSUPPORTED_IMAGE)
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE)
                image.verify()
                image = stack.enter_context(Image.open(file.file))
                image.load()
            except Image.DecompressionBombError:
                raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE) from None
            except (OSError, SyntaxError, ValueError):
                raise HTTPException(status_code=400, detail=INVALID_IMAGE) from None

            return request.state.predictor.predict(
                image, include_heatmap=include_heatmap
            )

    return app


app = create_app()
