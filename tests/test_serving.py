import json
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from serving.app import create_app
from tests.fixture_model import FIXTURE_CONFIG, FIXTURE_VERSION, fixture_png

PREDICT_URL = "/api/v1/predict"


def image_bytes(format: str = "PNG") -> bytes:
    with BytesIO() as stream, Image.new("L", (8, 8)) as image:
        image.save(stream, format=format)
        return stream.getvalue()


class PredictionTest(unittest.TestCase):
    def test_predict_loads_model_once(self):
        result = {
            "predicted_class": "benign",
            "probabilities": {"normal": 0.15, "benign": 0.7, "malignant": 0.15},
            "model_version": "test-model",
        }
        config_path = Path("model-config.json")
        with patch("serving.app.BusiPredictor", autospec=True) as load_predictor:
            predictor = load_predictor.return_value
            predictor.predict.return_value = result
            with TestClient(create_app(config_path)) as client:
                load_predictor.assert_called_once_with(config_path)
                upload = {
                    "file": ("scan.png", image_bytes(), "application/octet-stream")
                }
                for _ in range(2):
                    response = client.post(PREDICT_URL, files=upload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), result)
                self.assertEqual(predictor.predict.call_count, 2)
                load_predictor.assert_called_once_with(config_path)

    def test_rejects_invalid_uploads(self):
        png = image_bytes()
        bad_crc = bytearray(png)
        idat_offset = png.index(b"IDAT")
        idat_length = int.from_bytes(png[idat_offset - 4 : idat_offset], "big")
        bad_crc[idat_offset + 4 + idat_length] ^= 0xFF

        with patch("serving.app.BusiPredictor", autospec=True) as load_predictor:
            with TestClient(create_app()) as client:
                for data, status in (
                    (b"", 400),
                    (b"corrupt", 400),
                    (png[:40], 400),
                    (bytes(bad_crc), 400),
                    (image_bytes("JPEG"), 415),
                ):
                    with self.subTest(status=status, length=len(data)):
                        response = client.post(
                            PREDICT_URL, files={"file": ("scan.png", data, "image/png")}
                        )
                        self.assertEqual(response.status_code, status)
                        self.assertIsInstance(response.json()["detail"], str)

                response = client.post(PREDICT_URL)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"][0]["loc"], ["body", "file"])

            load_predictor.return_value.predict.assert_not_called()

    def test_serves_real_fixture_and_logs_requests(self):
        with (
            patch.dict(os.environ, {"MODEL_CONFIG_PATH": str(FIXTURE_CONFIG)}),
            self.assertLogs("serving.requests", level="INFO") as captured,
            TestClient(create_app()) as client,
        ):
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok"})

            info = client.get("/model-info")
            self.assertEqual(info.status_code, 200)
            self.assertEqual(
                info.json(),
                {
                    "model_name": "channel-means",
                    "model_version": FIXTURE_VERSION,
                    "classes": ["normal", "benign", "malignant"],
                    "heatmap_available": False,
                },
            )

            response = client.post(
                PREDICT_URL,
                files={"file": ("private-scan.png", fixture_png(), "image/png")},
            )
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["predicted_class"], "malignant")
            self.assertEqual(result["model_version"], FIXTURE_VERSION)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
            bad_response = client.post(
                PREDICT_URL,
                files={"file": ("private-scan.png", b"private-content", "image/png")},
            )
            self.assertEqual(bad_response.status_code, 400)

        records = [json.loads(record.getMessage()) for record in captured.records]
        self.assertEqual(
            [record["status_code"] for record in records], [200, 200, 200, 400]
        )
        self.assertEqual(len({record["request_id"] for record in records}), 4)
        for record in records:
            self.assertEqual(set(record), {"request_id", "status_code", "duration_ms"})
            self.assertRegex(record["request_id"], r"^[0-9a-f]{32}$")
            self.assertGreaterEqual(record["duration_ms"], 0)

    def test_startup_fails_without_artifact(self):
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            with (
                self.assertRaises(FileNotFoundError),
                TestClient(create_app(config_path)),
            ):
                self.fail("Приложение запустилось без конфигурации модели.")
