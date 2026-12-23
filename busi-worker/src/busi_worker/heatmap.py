"""Построение тепловых карт по промежуточным выходам ONNX."""

import re
from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO

import numpy as np
from onnx import ModelProto, helper, numpy_helper
from PIL import Image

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
    attention_layers: list[np.ndarray], patch_grid: Sequence[int]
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


def grad_cam_outputs(
    model: ModelProto, output_name: str, class_count: int
) -> tuple[list[str], np.ndarray]:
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


def rollout_outputs(
    model: ModelProto, input_name: str
) -> tuple[list[str], tuple[int, int]]:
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
