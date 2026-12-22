"""Построение тепловых карт по промежуточным выходам ONNX."""

import re
from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from typing import ClassVar, Literal

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference
from onnx.utils import Extractor
from PIL import Image

HeatmapMethod = Literal["grad-cam", "attention-rollout"]
MAX_OVERLAY_SIDE = 1024


def grad_cam(features: np.ndarray, class_weights: np.ndarray) -> np.ndarray:
    """Построить карту Grad-CAM формы (H, W) для выбранного класса.

    Признаки (C, H, W) берутся перед глобальным усреднением. Веса (C,)
    соответствуют одному классу линейной головы. Отрицательные суммы обнуляются.
    """
    _, height, width = features.shape
    # d(logit)/d(features[c, y, x]) одинаков для всех позиций канала c.
    gradients = class_weights / (height * width)
    return np.maximum(np.einsum("c,chw->hw", gradients, features), 0)


def attention_rollout(
    attention_layers: list[np.ndarray], patch_grid: tuple[int, int]
) -> np.ndarray:
    """Распространить внимание от CLS к патчам и вернуть карту формы (H, W).

    Каждый блок ViT Tiny даёт массив (1, 3, T, T), где T = 1 + H * W.
    Головы усредняются, затем учитываются остаточные связи и перемножаются
    нормированные матрицы блоков. Из строки CLS берутся значения для патчей.
    """
    tokens = 1 + patch_grid[0] * patch_grid[1]
    identity = np.eye(tokens, dtype=np.float32)
    joint = identity
    for attention in attention_layers:
        if (
            attention.shape != (1, 3, tokens, tokens)
            or not np.isfinite(attention).all()
        ):
            raise ValueError("Некорректная матрица внимания ViT Tiny.")
        with_residual = attention[0].mean(axis=0) + identity
        normalized = with_residual / with_residual.sum(axis=1, keepdims=True)
        joint = normalized @ joint
    return joint[0, 1:].reshape(patch_grid)


@dataclass(frozen=True)
class GradCamModel:
    """Подграф признаков ONNX и веса линейной головы для Grad-CAM."""

    method: ClassVar[HeatmapMethod] = "grad-cam"
    session: ort.InferenceSession
    input_name: str
    class_weights: np.ndarray

    def saliency(self, images: np.ndarray, class_index: int) -> np.ndarray:
        """Извлечь признаки снимка и построить карту для класса class_index."""
        (features,) = self.session.run(None, {self.input_name: images})
        return grad_cam(features[0], self.class_weights[class_index])


@dataclass(frozen=True)
class AttentionRolloutModel:
    """Подграф внимания ONNX и размеры сетки патчей ViT Tiny."""

    method: ClassVar[HeatmapMethod] = "attention-rollout"
    session: ort.InferenceSession
    input_name: str
    patch_grid: tuple[int, int]

    def saliency(self, images: np.ndarray, _class_index: int) -> np.ndarray:
        """Вернуть карту внимания CLS к патчам, общую для всех классов."""
        layers = self.session.run(None, {self.input_name: images})
        return attention_rollout(layers, self.patch_grid)


def extract_session(
    model: onnx.ModelProto, input_name: str, outputs: list[str]
) -> ort.InferenceSession:
    """Извлечь подграф до указанных выходов ONNX и открыть CPU-сессию."""
    extracted = Extractor(model).extract_model([input_name], outputs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        extracted.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def prepare_heatmap(
    model_bytes: bytes,
    model_name: str | None,
    input_name: str,
    output_name: str,
    class_count: int,
) -> GradCamModel | AttentionRolloutModel | None:
    """Подготовить Grad-CAM для CNN, Attention Rollout для ViT Tiny или вернуть None."""
    if model_name not in ("baseline", "resnet18", "vit_tiny"):
        return None

    model = shape_inference.infer_shapes(onnx.load_model_from_string(model_bytes))
    if model_name == "vit_tiny":
        return prepare_rollout(model, input_name)
    return prepare_grad_cam(model, input_name, output_name, class_count)


def prepare_grad_cam(
    model: onnx.ModelProto, input_name: str, output_name: str, class_count: int
) -> GradCamModel:
    """Найти признаки до GlobalAveragePool и веса Gemm для каждого класса.

    Ожидается цепочка GlobalAveragePool, Flatten, Gemm. Веса Gemm приводятся
    к форме (классы, каналы) с учётом транспонирования и коэффициента alpha.
    """
    outputs, weights = grad_cam_outputs(model, output_name, class_count)
    return GradCamModel(
        extract_session(model, input_name, outputs), input_name, weights
    )


def grad_cam_outputs(model, output_name, class_count):
    producers = {output: node for node in model.graph.node for output in node.output}
    head = producers[output_name]
    flatten = producers[head.input[0]]
    pool = producers[flatten.input[0]]
    head_attrs = {
        attr.name: helper.get_attribute_value(attr) for attr in head.attribute
    }
    flatten_attrs = {
        attr.name: helper.get_attribute_value(attr) for attr in flatten.attribute
    }
    if (
        head.op_type != "Gemm"
        or head_attrs.get("transA", 0) != 0
        or flatten.op_type != "Flatten"
        or flatten_attrs.get("axis", 1) != 1
        or pool.op_type != "GlobalAveragePool"
    ):
        raise ValueError(
            "Для Grad-CAM ожидается линейная голова после GlobalAveragePool."
        )

    kernel = next(t for t in model.graph.initializer if t.name == head.input[1])
    weights = numpy_helper.to_array(kernel)
    if not head_attrs.get("transB", 0):
        weights = weights.T
    weights = head_attrs.get("alpha", 1.0) * weights
    if (
        weights.ndim != 2
        or weights.shape[0] != class_count
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Некорректные веса классификатора для Grad-CAM.")

    return [pool.input[0]], weights


def prepare_rollout(model: onnx.ModelProto, input_name: str) -> AttentionRolloutModel:
    """Собрать выходы Softmax всех 12 блоков и определить сетку патчей ViT Tiny.

    Размер сетки читается из формы выхода свёртки, разбивающей снимок на патчи.
    """
    outputs, grid = rollout_outputs(model, input_name)
    return AttentionRolloutModel(
        extract_session(model, input_name, outputs), input_name, grid
    )


def rollout_outputs(model, input_name):
    attention_outputs = {}
    for node in model.graph.node:
        match = re.search(r"(?:^|/)blocks\.(\d+)/attn/Softmax$", node.name)
        if node.op_type == "Softmax" and match:
            attention_outputs[int(match[1])] = node.output[0]
    if attention_outputs.keys() != set(range(12)):
        raise ValueError("Ожидаются 12 блоков внимания ViT Tiny.")

    (projection,) = [
        node
        for node in model.graph.node
        if node.op_type == "Conv" and node.input[0] == input_name
    ]
    (patches,) = [
        value for value in model.graph.value_info if value.name == projection.output[0]
    ]
    _, _, rows, columns = patches.type.tensor_type.shape.dim
    patch_grid = (rows.dim_value, columns.dim_value)
    if min(patch_grid) < 1:
        raise ValueError("Не удалось определить размер сетки патчей ViT Tiny.")

    outputs = [attention_outputs[index] for index in range(12)]
    return outputs, patch_grid


def render_overlay(image: Image.Image, importance: np.ndarray) -> str:
    """Вернуть PNG с полупрозрачной картой поверх снимка в виде строки base64.

    Непрозрачность цвета масштабируется по максимуму карты. Длинная сторона
    изображения ограничена 1024 пикселями.
    """
    if not np.isfinite(importance).all():
        raise ValueError("Тепловая карта содержит неконечные значения.")
    peak = importance.max()
    opacity = (
        (importance * (153 / peak)).round().astype(np.uint8)
        if peak > 1e-6
        else np.zeros(importance.shape, dtype=np.uint8)
    )

    with (
        image.convert("RGB") as preview,
        Image.fromarray(opacity) as mask,
        BytesIO() as output,
    ):
        preview.thumbnail((MAX_OVERLAY_SIDE, MAX_OVERLAY_SIDE))
        with (
            mask.resize(preview.size, Image.Resampling.BILINEAR) as alpha,
            Image.new("RGB", preview.size, "#ff6d00") as color,
            Image.composite(color, preview, alpha) as overlay,
        ):
            overlay.save(output, format="PNG")
        return b64encode(output.getvalue()).decode("ascii")
