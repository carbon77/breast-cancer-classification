"""Triton HTTP binary tensor transport for BUSI prediction and saliency."""

import json

import numpy as np
from busi_messaging.triton import request

from busi_worker.heatmap import attention_rollout, grad_cam
from busi_worker.inference import BusiPredictor


class RemoteSession:
    def __init__(self, version):
        self.path = f"/v2/models/{version}/versions/1/infer"

    def run(self, outputs, inputs):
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


class TritonPredictor(BusiPredictor):
    def __init__(self, entry):
        self.configure(entry)
        self.session = RemoteSession(self.model_version)
        self.heatmap = entry["heatmap"]
        self.method = self.heatmap["method"]
        self.heatmap_model = self

    def saliency(self, images, class_index):
        arrays = self.session.run(self.heatmap["outputs"], {self.input_name: images})
        if self.method == "grad-cam":
            weights = np.asarray(self.heatmap["weights"][class_index], dtype=np.float32)
            return grad_cam(arrays[0][0], weights)
        return attention_rollout(arrays, tuple(self.heatmap["grid"]))
