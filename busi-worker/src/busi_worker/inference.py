"""CPU-инференс версионированной модели, экспортированной ноутбуком BUSI."""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from opentelemetry.trace import Span
from PIL import Image

from busi import CLASSES, telemetry
from busi_worker.heatmap import prepare_heatmap, render_overlay

logger = logging.getLogger(__name__)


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


class BusiPredictor:
    def __init__(
        self,
        config_path: Path | str,
        *,
        model_path: Path | str | None = None,
        expected_version: str | None = None,
    ):
        """Проверить артефакт и загрузить ONNX-модель с пробным CPU-инференсом."""
        config_path = Path(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        manifest_path = config_path.parent / config["manifest_path"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["schema_version"] != 1
            or manifest["model_version"] != config["model_version"]
        ):
            raise ValueError("Несовместимый манифест модели BUSI.")
        if (
            expected_version is not None
            and manifest["model_version"] != expected_version
        ):
            raise ValueError(
                f"MODEL_VERSION={expected_version!r}, "
                f"в манифесте указана версия {manifest['model_version']!r}."
            )

        onnx_path = (
            Path(model_path)
            if model_path is not None
            else manifest_path.parent / manifest["model_path"]
        )
        # ONNX Runtime получает те же байты, для которых проверен SHA-256.
        model_bytes = onnx_path.read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != manifest["model_sha256"]:
            raise ValueError("SHA-256 файла ONNX отличается от манифеста.")

        self.configure(manifest)
        self.heatmap_model = None
        try:
            self.session = ort.InferenceSession(
                model_bytes, providers=["CPUExecutionProvider"]
            )
            with Image.new("RGB", (1, 1)) as image:
                self.predict(image)
        except Exception as error:
            raise ValueError(f"Ошибка пробного CPU-инференса BUSI: {error}") from error

        try:
            self.heatmap_model = prepare_heatmap(
                model_bytes,
                self.model_name,
                self.input_name,
                self.output_name,
                len(self.classes),
            )
        except Exception:
            logger.exception(
                "Не удалось подготовить тепловые карты для %s.", self.model_version
            )

    def configure(self, manifest):
        preprocessing = manifest["preprocessing"]
        if (
            preprocessing["channels"] != "RGB"
            or preprocessing["interpolation"] != "bilinear"
        ):
            raise ValueError("Неподдерживаемый preprocessing модели BUSI.")
        self.model_name = manifest.get("model")
        self.model_version = manifest["model_version"]
        self.classes = tuple(preprocessing["classes"])
        self.height, self.width = preprocessing["size"]
        mean = np.asarray(preprocessing["mean"], dtype=np.float32)
        std = np.asarray(preprocessing["std"], dtype=np.float32)
        if (
            self.classes != CLASSES
            or any(
                type(size) is not int or size < 1 for size in (self.height, self.width)
            )
            or mean.shape != (3,)
            or std.shape != (3,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("Некорректные параметры preprocessing модели BUSI.")
        self.mean = mean[:, None, None]
        self.std = std[:, None, None]
        self.input_name = manifest["input_name"]
        self.output_name = manifest["output_name"]

    def predict(
        self,
        image: Image.Image,
        *,
        include_heatmap: bool = False,
        observe_inference: Callable[[float], None] | None = None,
    ) -> dict:
        """Вернуть результат классификации и по запросу добавить тепловую карту."""
        started = perf_counter()
        with telemetry.model_span("model.preprocess", "preprocessing_failed"):
            images = preprocess_image(
                image,
                width=self.width,
                height=self.height,
                mean=self.mean,
                std=self.std,
            )
        with telemetry.model_span("model.inference", "inference_failed"):
            (logits,) = self.session.run([self.output_name], {self.input_name: images})
        with telemetry.model_span("model.postprocess", "postprocessing_failed"):
            predicted_class, probabilities = postprocess_logits(logits, self.classes)
        if observe_inference is not None:
            observe_inference(perf_counter() - started)
        result = {
            "predicted_class": predicted_class,
            "probabilities": probabilities,
            "model_version": self.model_version,
        }
        if include_heatmap:
            with telemetry.model_span(
                "model.heatmap", "heatmap_generation_failed"
            ) as span:
                heatmap = self._heatmap(image, images, predicted_class, span=span)
                span.set_attribute("busi.heatmap.available", heatmap["available"])
            result["heatmap"] = heatmap
        return result

    def _heatmap(
        self,
        image: Image.Image,
        images: np.ndarray,
        predicted_class: str,
        *,
        span: Span,
    ) -> dict:
        """Вернуть PNG-карту в base64 или признак её недоступности."""
        if self.heatmap_model is None:
            return {"available": False}
        try:
            importance = self.heatmap_model.saliency(
                images, self.classes.index(predicted_class)
            )
            image_base64 = render_overlay(image, importance)
        except Exception:
            telemetry.mark_error(span, "heatmap_generation_failed")
            logger.exception("Не удалось построить тепловую карту BUSI.")
            return {"available": False}
        return {
            "available": True,
            "method": self.heatmap_model.method,
            "format": "png",
            "image_base64": image_base64,
        }
