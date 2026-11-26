"""CPU-инференс версионированной модели, экспортированной ноутбуком BUSI."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class BusiPredictor:
    def __init__(self, config_path: Path | str):
        config_path = Path(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        manifest_path = config_path.parent / config["manifest_path"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["schema_version"] != 1
            or manifest["model_version"] != config["model_version"]
        ):
            raise ValueError("Несовместимый манифест модели BUSI.")

        model_path = manifest_path.parent / manifest["model_path"]
        with model_path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != manifest["model_sha256"]
            ):
                raise ValueError("SHA-256 файла ONNX отличается от манифеста.")

        preprocessing = manifest["preprocessing"]
        if (
            preprocessing["channels"] != "RGB"
            or preprocessing["interpolation"] != "bilinear"
        ):
            raise ValueError("Неподдерживаемый preprocessing модели BUSI.")
        self.model_version = manifest["model_version"]
        self.classes = tuple(preprocessing["classes"])
        self.height, self.width = preprocessing["size"]
        self.mean = np.asarray(preprocessing["mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(preprocessing["std"], dtype=np.float32)[:, None, None]
        self.input_name = manifest["input_name"]
        self.output_name = manifest["output_name"]
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )

    def predict(self, image: Image.Image) -> dict:
        """Классифицировать декодированное изображение."""
        rgb = image.convert("RGB").resize(
            (self.width, self.height), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        images = ((pixels - self.mean) / self.std)[None, ...]
        (logits,) = self.session.run([self.output_name], {self.input_name: images})
        scores = np.exp(logits[0] - logits[0].max())
        scores /= scores.sum()
        return {
            "predicted_class": self.classes[int(scores.argmax())],
            "probabilities": {
                label: float(score)
                for label, score in zip(self.classes, scores, strict=True)
            },
            "model_version": self.model_version,
        }
