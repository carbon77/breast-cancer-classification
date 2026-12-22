"""Схемы ответов HTTP API."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from busi_worker.heatmap import HeatmapMethod

Probability = Annotated[float, Field(ge=0, le=1)]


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
