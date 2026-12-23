"""Детерминированный артефакт и синтетический PNG для проверок инференса."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import onnx
import onnxruntime as ort
from busi_core.triton.catalog import ModelEntry
from busi_worker.heatmap import grad_cam_outputs, rollout_outputs
from busi_worker.remote import TritonPredictor
from onnx import ModelProto, TensorProto, helper
from onnx.utils import Extractor
from PIL import Image

FIXTURE_CONFIG = Path(__file__).resolve().parent / "fixtures/serving/config.json"
FIXTURE_VERSION = "synthetic-mean"
PIXELS = (32, 128, 224)


def fixture_png() -> bytes:
    with BytesIO() as stream, Image.new("RGB", (8, 8), PIXELS) as image:
        image.save(stream, format="PNG")
        return stream.getvalue()


def grad_cam_config(directory: Path) -> Path:
    config = json.loads(FIXTURE_CONFIG.read_text(encoding="utf-8"))
    manifest_path = FIXTURE_CONFIG.parent / config["manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    head_weights = helper.make_tensor(
        "weights", TensorProto.FLOAT, [3, 3], [1, 0, 0, 0, 1, 0, -1, 0, 1]
    )
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["images"], ["features"]),
            helper.make_node("GlobalAveragePool", ["features"], ["average"]),
            helper.make_node("Flatten", ["average"], ["flattened"]),
            helper.make_node("Gemm", ["flattened", "weights"], ["logits"], transB=1),
        ],
        "grad-cam-fixture",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 4, 6])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        initializer=[head_weights],
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]
    ).SerializeToString()
    (directory / "model.onnx").write_bytes(model)
    manifest.update(
        model="baseline",
        model_version="synthetic-grad-cam",
        model_sha256=hashlib.sha256(model).hexdigest(),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config.update(
        model_version=manifest["model_version"], manifest_path="manifest.json"
    )
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def reference_predictor(config_path: Path) -> TritonPredictor:
    """Use a local ONNX reference session only in test code."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = config_path.parent / config["manifest_path"]
    entry = json.loads(manifest_path.read_text(encoding="utf-8"))
    graph = onnx.load(manifest_path.parent / entry["model_path"])
    return reference_predictor_from_graph(entry, graph)


def reference_predictor_from_graph(
    entry: ModelEntry, graph: ModelProto
) -> TritonPredictor:
    model = entry["model"]
    input_name = entry["input_name"]
    if model in ("baseline", "resnet18", "vit_tiny"):
        graph = onnx.shape_inference.infer_shapes(graph)
        if model == "vit_tiny":
            outputs, grid = rollout_outputs(graph, input_name)
            entry["heatmap"] = dict(
                method="attention-rollout", outputs=outputs, grid=grid
            )
        else:
            outputs, weights = grad_cam_outputs(
                graph, entry["output_name"], len(entry["preprocessing"]["classes"])
            )
            entry["heatmap"] = dict(method="grad-cam", outputs=outputs, weights=weights)
    predictor = TritonPredictor(entry)
    predictor.session = ort.InferenceSession(
        graph.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    if predictor.heatmap:
        features = Extractor(graph).extract_model([input_name], outputs)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        feature_session = ort.InferenceSession(
            features.SerializeToString(),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        main_run = predictor.session.run

        def run(names, values):
            logits_name = entry["output_name"]
            if names == [logits_name, *outputs]:
                return [
                    *main_run([logits_name], values),
                    *feature_session.run(outputs, values),
                ]
            return main_run(names, values)

        predictor.session.run = run
    return predictor
