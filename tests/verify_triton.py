"""Compare the Compose prediction API with each original DVC release.

Run against an isolated, running serving stack: uv run python -m tests.verify_triton.
The check switches the selected model and restores the original selection.
"""

import argparse
import base64
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import httpx
import numpy as np
import onnx
from busi_worker.remote import TritonPredictor
from PIL import Image

from tests.fixture_model import reference_predictor_from_graph


def archive_reference(version: str) -> TritonPredictor:
    with ZipFile(Path("exports") / f"{version}.zip") as archive:
        config = json.loads(archive.read("serving/config.json"))
        manifest_path = PurePosixPath("serving", config["manifest_path"])
        manifest = json.loads(archive.read(manifest_path.as_posix()))
        model = archive.read((manifest_path.parent / manifest["model_path"]).as_posix())
    assert config["model_version"] == manifest["model_version"] == version
    assert manifest["schema_version"] == 1
    assert hashlib.sha256(model).hexdigest() == manifest["model_sha256"]
    return reference_predictor_from_graph(manifest, onnx.load_model_from_string(model))


def verify(client, name, image, png):
    response = client.get("/model-info")
    response.raise_for_status()
    if response.json()["model_name"] != name:
        response = client.put(f"/api/v1/models/{name}/active")
    response.raise_for_status()
    version = response.json()["model_version"]
    assert client.get("/model-info").json()["model_version"] == version
    reference = archive_reference(version)
    for heatmap in (False, True):
        expected = reference.predict(image, include_heatmap=heatmap)
        response = client.post(
            "/api/v1/predict",
            params={"include_heatmap": heatmap},
            files={"file": ("sample.png", png, "image/png")},
        )
        deadline = time.monotonic() + 120
        while response.status_code == 202 and time.monotonic() < deadline:
            time.sleep(0.25)
            response = client.get(response.json()["status_url"])
        assert response.status_code == 200, response.text
        actual = response.json()
        assert actual["model_version"] == version
        assert actual["predicted_class"] == expected["predicted_class"]
        for label, score in expected["probabilities"].items():
            np.testing.assert_allclose(actual["probabilities"][label], score, atol=1e-5)
        if heatmap:
            maps = []
            for result in (actual, expected):
                item = result["heatmap"]
                assert (
                    item["available"]
                    and item["method"] == expected["heatmap"]["method"]
                )
                with Image.open(
                    BytesIO(base64.b64decode(item["image_base64"]))
                ) as overlay:
                    maps.append(np.asarray(overlay))
            np.testing.assert_allclose(*maps, atol=1)
        else:
            assert "heatmap" not in actual
    print(f"{name}: predictions and heatmap match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    pixels = np.random.default_rng(42).integers(0, 256, (128, 128), dtype=np.uint8)
    with (
        httpx.Client(base_url=args.api, timeout=120) as client,
        Image.fromarray(pixels) as image,
    ):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        original = client.get("/model-info").json()["model_name"]
        try:
            for name in ("baseline", "resnet18", "vit_tiny"):
                verify(client, name, image, buffer.getvalue())
            assert client.put("/api/v1/models/missing/active").status_code == 404
        finally:
            client.put(f"/api/v1/models/{original}/active").raise_for_status()


if __name__ == "__main__":
    main()
