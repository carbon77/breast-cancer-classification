"""Preprocessing and postprocessing for BUSI models."""

from typing import TypedDict

import numpy as np
from busi_core import CLASSES
from busi_core.triton.catalog import Preprocessing
from PIL import Image


class PreprocessingManifest(TypedDict):
    preprocessing: Preprocessing


def preprocess_image(
    image: Image.Image,
    *,
    width: int,
    height: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Масштабировать снимок и вернуть нормализованный RGB-тензор (1, 3, H, W)."""
    with (
        image.convert("RGB") as rgb,
        rgb.resize((width, height), Image.Resampling.BILINEAR) as resized,
    ):
        pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((pixels - mean) / std)[None, ...]


def postprocess_logits(
    logits: np.ndarray, classes: tuple[str, ...]
) -> tuple[str, dict[str, float]]:
    """Вернуть класс с наибольшей вероятностью и распределение после softmax."""
    if logits.shape != (1, len(classes)) or not np.isfinite(logits).all():
        raise ValueError(
            "Выход ONNX должен содержать конечные логиты для каждого класса."
        )

    values = logits[0].astype(np.float64)
    scores = np.exp(values - values.max())
    scores /= scores.sum()
    probabilities = {
        label: float(score) for label, score in zip(classes, scores, strict=True)
    }
    return classes[int(scores.argmax())], probabilities


def preprocessing_config(
    manifest: PreprocessingManifest,
) -> tuple[tuple[str, ...], int, int, np.ndarray, np.ndarray]:
    preprocessing = manifest["preprocessing"]
    if (
        preprocessing["channels"] != "RGB"
        or preprocessing["interpolation"] != "bilinear"
    ):
        raise ValueError("Неподдерживаемый preprocessing модели BUSI.")
    classes = tuple(preprocessing["classes"])
    height, width = preprocessing["size"]
    mean = np.asarray(preprocessing["mean"], dtype=np.float32)
    std = np.asarray(preprocessing["std"], dtype=np.float32)
    if (
        classes != CLASSES
        or any(type(size) is not int or size < 1 for size in (height, width))
        or mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Некорректные параметры preprocessing модели BUSI.")
    return classes, height, width, mean[:, None, None], std[:, None, None]
