"""Маршруты состояния сервиса и классификации снимков."""

from typing import Annotated

from busi_worker.classification import classify
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from busi.image_limits import (
    INVALID_IMAGE,
    MAX_REQUEST_BYTES,
    UNSUPPORTED_IMAGE,
    UPLOAD_TOO_LARGE,
)
from busi_api.metrics import PREDICT_PATH, metrics
from busi_api.schemas import (
    HealthResponse,
    ImageErrorResponse,
    ModelInfoResponse,
    PredictionResponse,
)

router = APIRouter()


router.get("/metrics", include_in_schema=False)(metrics)


@router.get(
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


@router.get("/model-info", tags=["Сервис"], summary="Загруженная модель")
def model_info(request: Request) -> ModelInfoResponse:
    """Возвращает имя и версию модели, список классов и доступность тепловой карты."""
    predictor = request.state.predictor
    return ModelInfoResponse(
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        classes=predictor.classes,
        heatmap_available=predictor.heatmap_model is not None,
    )


@router.post(
    PREDICT_PATH,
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
            "content": {"application/json": {"example": {"detail": UPLOAD_TOO_LARGE}}},
        },
        415: {
            "model": ImageErrorResponse,
            "description": "Распознан формат изображения, отличный от PNG",
            "content": {"application/json": {"example": {"detail": UNSUPPORTED_IMAGE}}},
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
        Query(description="Построить PNG-наложение Grad-CAM или Attention Rollout."),
    ] = False,
) -> dict:
    """Принимает один PNG. Общий размер multipart-запроса ограничен 11 МиБ."""
    return classify(
        file, include_heatmap, request.state.predictor, request.app.state.model_metrics
    )
