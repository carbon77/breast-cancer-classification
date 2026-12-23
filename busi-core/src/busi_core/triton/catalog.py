"""Versioned model catalog and configuration."""

import json
import os
from pathlib import Path

from typing_extensions import TypedDict


class Preprocessing(TypedDict):
    channels: str
    classes: list[str]
    interpolation: str
    mean: list[float]
    size: list[int]
    std: list[float]


class ModelEntry(TypedDict):
    model: str
    model_version: str
    input_name: str
    output_name: str
    preprocessing: Preprocessing
    heatmap: dict[str, object] | None


class ModelMetadata(TypedDict):
    model_name: str
    model_version: str
    classes: list[str]
    heatmap_available: bool


def catalog() -> dict[str, ModelEntry]:
    path = Path(os.getenv("TRITON_CATALOG", "/models/catalog.json"))
    models: dict[str, ModelEntry] = json.loads(path.read_text(encoding="utf-8"))
    if default_model() not in models:
        raise ValueError("TRITON_DEFAULT_MODEL is missing from the release catalog")
    if adaptive_enabled() and "baseline" not in models:
        raise ValueError("Adaptive model selection requires baseline in the catalog")
    return models


def metadata(entry: ModelEntry) -> ModelMetadata:
    return ModelMetadata(
        model_name=entry["model"],
        model_version=entry["model_version"],
        classes=entry["preprocessing"]["classes"],
        heatmap_available=bool(entry["heatmap"]),
    )


def default_model() -> str:
    return os.getenv("TRITON_DEFAULT_MODEL", "baseline")


def adaptive_enabled() -> bool:
    return os.getenv("BUSI_ADAPTIVE_MODEL", "false").lower() == "true"
