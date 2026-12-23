"""Triton HTTP binary tensor transport for BUSI prediction and saliency."""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
from busi_core import telemetry
from busi_core.triton.catalog import ModelEntry
from busi_core.triton.client import request
from opentelemetry.trace import Span
from PIL import Image

from busi_worker.heatmap import attention_rollout, grad_cam, render_overlay
from busi_worker.inference import (
    postprocess_logits,
    preprocess_image,
    preprocessing_config,
)

logger = logging.getLogger(__name__)


class GradCamConfig(TypedDict):
    method: Literal["grad-cam"]
    outputs: list[str]
    weights: list[list[float]]


class AttentionRolloutConfig(TypedDict):
    method: Literal["attention-rollout"]
    outputs: list[str]
    grid: Sequence[int]


class HeatmapResult(TypedDict):
    available: bool
    method: NotRequired[str]
    format: NotRequired[str]
    image_base64: NotRequired[str]


class PredictionResult(TypedDict):
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str
    heatmap: NotRequired[HeatmapResult]


class RemoteSession:
    def __init__(self, version: str) -> None:
        self.path = f"/v2/models/{version}/versions/1/infer"

    def run(
        self, outputs: Sequence[str], inputs: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        ((name, tensor),) = inputs.items()
        header = json.dumps(
            {
                "inputs": [
                    {
                        "name": name,
                        "datatype": "FP32",
                        "shape": tensor.shape,
                        "parameters": {"binary_data_size": tensor.nbytes},
                    }
                ],
                "outputs": [
                    {"name": key, "parameters": {"binary_data": True}}
                    for key in outputs
                ],
            }
        ).encode()
        with request(
            self.path,
            header + tensor.astype("<f4", copy=False).tobytes(),
            {
                "Content-Type": "application/octet-stream",
                "Inference-Header-Content-Length": str(len(header)),
            },
        ) as response:
            meta = json.loads(
                response.read(int(response.headers["Inference-Header-Content-Length"]))
            )
            results = {}
            for output in meta["outputs"]:
                if output["datatype"] != "FP32":
                    raise ValueError("Expected FP32 Triton output")
                buffer = response.read(output["parameters"]["binary_data_size"])
                results[output["name"]] = np.frombuffer(buffer, dtype="<f4").reshape(
                    output["shape"]
                )
        return [results[key] for key in outputs]


class TritonPredictor:
    def __init__(self, entry: ModelEntry) -> None:
        self.model_version = entry["model_version"]
        self.input_name = entry["input_name"]
        self.output_name = entry["output_name"]
        self.classes, self.height, self.width, self.mean, self.std = (
            preprocessing_config(entry)
        )
        self.session = RemoteSession(self.model_version)
        self.heatmap = cast(
            GradCamConfig | AttentionRolloutConfig | None, entry.get("heatmap")
        )

    def predict(
        self,
        image: Image.Image,
        *,
        include_heatmap: bool = False,
        observe_inference: Callable[[float], None] | None = None,
    ) -> PredictionResult:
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
        outputs = [self.output_name]
        if include_heatmap and self.heatmap:
            outputs.extend(self.heatmap["outputs"])
        with telemetry.model_span("model.inference", "inference_failed"):
            logits, *heatmap_tensors = self.session.run(
                outputs, {self.input_name: images}
            )
        with telemetry.model_span("model.postprocess", "postprocessing_failed"):
            predicted_class, probabilities = postprocess_logits(logits, self.classes)
        if observe_inference is not None:
            observe_inference(perf_counter() - started)
        result: PredictionResult = {
            "predicted_class": predicted_class,
            "probabilities": probabilities,
            "model_version": self.model_version,
        }
        if include_heatmap:
            with telemetry.model_span(
                "model.heatmap", "heatmap_generation_failed"
            ) as span:
                heatmap = self._heatmap(
                    image, heatmap_tensors, predicted_class, span=span
                )
                span.set_attribute("busi.heatmap.available", heatmap["available"])
            result["heatmap"] = heatmap
        return result

    def _heatmap(
        self,
        image: Image.Image,
        tensors: list[np.ndarray],
        predicted_class: str,
        *,
        span: Span,
    ) -> HeatmapResult:
        """Вернуть PNG-карту в base64 или признак её недоступности."""
        heatmap = self.heatmap
        if not heatmap:
            return {"available": False}
        try:
            if heatmap["method"] == "grad-cam":
                class_index = self.classes.index(predicted_class)
                weights = np.asarray(heatmap["weights"][class_index], dtype=np.float32)
                importance = grad_cam(tensors[0][0], weights)
            else:
                importance = attention_rollout(tensors, tuple(heatmap["grid"]))
            image_base64 = render_overlay(image, importance)
        except Exception:
            telemetry.mark_error(span, "heatmap_generation_failed")
            logger.exception("Не удалось построить тепловую карту BUSI.")
            return {"available": False}
        return {
            "available": True,
            "method": heatmap["method"],
            "format": "png",
            "image_base64": image_base64,
        }
