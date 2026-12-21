"""Extract the ONNX outputs used by Grad-CAM and attention rollout."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference
from onnx.utils import Extractor

SCHEMA_VERSION = 1
HEATMAP_MODELS = frozenset(("baseline", "resnet18", "vit_tiny"))


def _grad_cam_outputs(
    model: onnx.ModelProto, output_name: str, class_count: int
) -> tuple[list[str], dict]:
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
    return [pool.input[0]], {"method": "grad-cam", "class_weights": weights.tolist()}


def _rollout_outputs(model: onnx.ModelProto, input_name: str) -> tuple[list[str], dict]:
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
    return outputs, {"method": "attention-rollout", "patch_grid": patch_grid}


def stage_heatmap(
    staging_dir: Path,
    serving_dir: Path,
    manifest: dict,
    model_bytes: bytes,
    probe: np.ndarray,
) -> PurePosixPath | None:
    """Derive and warm the extra graph, or reuse a verified immutable copy."""
    model_name = manifest.get("model")
    if model_name not in HEATMAP_MODELS:
        return None

    digest = manifest["model_sha256"]
    directory = PurePosixPath("heatmaps", f"v{SCHEMA_VERSION}", digest)
    metadata_path = directory / "metadata.json"
    input_name = manifest["input_name"]
    published_path = serving_dir / metadata_path
    if published_path.is_file():
        metadata = json.loads(published_path.read_text(encoding="utf-8"))
        published_graph = (published_path.parent / "model.onnx").read_bytes()
        if (
            metadata["schema_version"] != SCHEMA_VERSION
            or metadata["source_sha256"] != digest
            or metadata["model_path"] != "model.onnx"
            or metadata["model_sha256"] != hashlib.sha256(published_graph).hexdigest()
            or metadata["input_name"] != input_name
            or metadata["output_name"] != manifest["output_name"]
            or metadata["model_name"] != model_name
        ):
            raise ValueError("Сохранённые файлы тепловой карты не прошли проверку.")
        _warm_graph(published_graph, metadata, input_name, probe)
        return metadata_path

    model = shape_inference.infer_shapes(onnx.load_model_from_string(model_bytes))
    if model_name == "vit_tiny":
        outputs, details = _rollout_outputs(model, input_name)
    else:
        outputs, details = _grad_cam_outputs(
            model, manifest["output_name"], len(manifest["preprocessing"]["classes"])
        )
    graph = Extractor(model).extract_model([input_name], outputs).SerializeToString()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source_sha256": digest,
        "model_sha256": hashlib.sha256(graph).hexdigest(),
        "model_path": "model.onnx",
        "model_name": model_name,
        "input_name": input_name,
        "output_name": manifest["output_name"],
        "outputs": outputs,
        **details,
    }
    _warm_graph(graph, metadata, input_name, probe)
    staged_directory = staging_dir / directory
    staged_directory.mkdir(parents=True)
    (staged_directory / "model.onnx").write_bytes(graph)
    (staging_dir / metadata_path).write_text(
        json.dumps(metadata, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata_path


def _warm_graph(
    graph: bytes, metadata: dict, input_name: str, probe: np.ndarray
) -> None:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        graph, sess_options=options, providers=["CPUExecutionProvider"]
    )
    outputs = session.run(metadata["outputs"], {input_name: probe})
    if metadata["method"] == "grad-cam":
        (features,) = outputs
        weights = np.asarray(metadata["class_weights"])
        valid = (
            features.ndim == 4
            and features.shape[0] == 1
            and weights.shape == (3, features.shape[1])
            and np.isfinite(weights).all()
        )
    else:
        rows, columns = metadata["patch_grid"]
        tokens = 1 + rows * columns
        valid = len(outputs) == 12 and all(
            array.shape == (1, 3, tokens, tokens) for array in outputs
        )
    if not valid or not all(np.isfinite(array).all() for array in outputs):
        raise ValueError("Некорректные выходы ONNX для тепловой карты.")
