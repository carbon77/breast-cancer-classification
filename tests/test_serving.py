import json
import os
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from serving.app import MAX_FILE_BYTES, MAX_REQUEST_BYTES, UPLOAD_TOO_LARGE, create_app
from tests.fixture_model import FIXTURE_CONFIG, FIXTURE_VERSION, fixture_png

PREDICT_URL = "/api/v1/predict"


def image_bytes(
    format: str = "PNG",
    *,
    size: tuple[int, int] = (8, 8),
    byte_count: int | None = None,
) -> bytes:
    with BytesIO() as stream, Image.new("L", size) as image:
        image.save(stream, format=format)
        if byte_count is not None:
            padding = PngImagePlugin.PngInfo()
            padding.add(b"vpAg", b"\x00" * (byte_count - stream.tell() - 12))
            stream.seek(0)
            image.save(stream, format=format, pnginfo=padding)
            assert stream.tell() == byte_count
        return stream.getvalue()


PREDICTION = {
    "predicted_class": "benign",
    "probabilities": {"normal": 0.15, "benign": 0.7, "malignant": 0.15},
    "model_version": "test-model",
}


class PredictionTest(unittest.TestCase):
    def test_health_requires_lifespan_startup(self):
        with closing(TestClient(create_app())) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 503)

    def test_predict_loads_model_once(self):
        config_path = Path("model-config.json")
        with (
            patch.dict(os.environ, {"MODEL_PATH": "", "MODEL_VERSION": ""}),
            patch("serving.app.BusiPredictor", autospec=True) as load_predictor,
        ):
            predictor = load_predictor.return_value
            predictor.predict.return_value = PREDICTION
            with TestClient(create_app(config_path)) as client:
                load_predictor.assert_called_once_with(
                    config_path, model_path=None, expected_version=None
                )
                upload = {
                    "file": ("scan.png", image_bytes(), "application/octet-stream")
                }
                for _ in range(2):
                    response = client.post(PREDICT_URL, files=upload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), PREDICTION)
                self.assertEqual(predictor.predict.call_count, 2)
                self.assertEqual(load_predictor.call_count, 1)

    def test_enforces_upload_limits(self):
        with patch("serving.app.BusiPredictor", autospec=True) as load_predictor:
            load_predictor.return_value.predict.return_value = PREDICTION
            with TestClient(create_app()) as client:
                for data, status in (
                    (image_bytes(byte_count=MAX_FILE_BYTES), 200),
                    (image_bytes(byte_count=MAX_FILE_BYTES + 1), 413),
                    (image_bytes(size=(4000, 4000)), 200),
                    (image_bytes(size=(4001, 4000)), 413),
                ):
                    with self.subTest(status=status, length=len(data)):
                        response = client.post(
                            PREDICT_URL, files={"file": ("scan.png", data)}
                        )
                        self.assertEqual(response.status_code, status, response.text)
                        if status == 413:
                            self.assertEqual(
                                response.json(), {"detail": UPLOAD_TOO_LARGE}
                            )

                multipart_head = (
                    b'--busi\r\nContent-Disposition: form-data; name="file"; filename="scan.png"'
                    b"\r\nContent-Type: image/png\r\n\r\n"
                )
                multipart_middle = (
                    b'\r\n--busi\r\nContent-Disposition: form-data; name="extra"; filename="extra.bin"'
                    b"\r\n\r\n"
                )
                multipart_end = b"\r\n--busi--\r\n"
                body = multipart_head + image_bytes() + multipart_middle
                body += b"\x00" * (MAX_REQUEST_BYTES - len(body) - len(multipart_end))
                body += multipart_end
                headers = {"Content-Type": "multipart/form-data; boundary=busi"}
                response = client.post(PREDICT_URL, headers=headers, content=body)
                self.assertEqual(response.status_code, 200, response.text)
                response = client.post(
                    PREDICT_URL, headers=headers, content=body + b"\x00"
                )
                self.assertEqual(response.status_code, 413, response.text)
                self.assertEqual(response.json(), {"detail": UPLOAD_TOO_LARGE})
            self.assertEqual(load_predictor.return_value.predict.call_count, 3)

    def test_swagger_describes_http_contract(self):
        with (
            patch("serving.app.BusiPredictor", autospec=True),
            TestClient(create_app()) as client,
        ):
            docs = client.get("/docs")
            self.assertEqual(docs.status_code, 200)
            self.assertIn("Swagger UI", docs.text)
            self.assertIn("/openapi.json", docs.text)
            response = client.get("/openapi.json")
            self.assertEqual(response.status_code, 200)

        schema = response.json()
        self.assertEqual(schema["info"]["version"], "1.0.0")
        for path in ("/health", "/model-info"):
            self.assertIn("200", schema["paths"][path]["get"]["responses"])
        operation = schema["paths"][PREDICT_URL]["post"]
        upload = operation["requestBody"]["content"]["multipart/form-data"]
        upload_schema = schema["components"]["schemas"][
            upload["schema"]["$ref"].split("/")[-1]
        ]
        self.assertEqual(upload_schema["required"], ["file"])
        self.assertIn("file", upload_schema["properties"])
        self.assertEqual(
            set(operation["responses"]), {"200", "400", "413", "415", "422"}
        )
        self.assertEqual(
            operation["responses"]["413"]["content"]["application/json"]["example"],
            {"detail": UPLOAD_TOO_LARGE},
        )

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
            patch.dict(
                os.environ,
                {
                    "MODEL_CONFIG_PATH": str(FIXTURE_CONFIG),
                    "MODEL_PATH": "",
                    "MODEL_VERSION": "",
                },
            ),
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

    def test_explicit_onnx_path_and_expected_version(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "copy.onnx"
            original = FIXTURE_CONFIG.parent / "models" / FIXTURE_VERSION / "model.onnx"
            model_path.write_bytes(original.read_bytes())
            variables = {
                "MODEL_PATH": str(model_path),
                "MODEL_VERSION": FIXTURE_VERSION,
            }
            with (
                patch.dict(os.environ, variables),
                TestClient(create_app(FIXTURE_CONFIG)) as client,
            ):
                info = client.get("/model-info")
                self.assertEqual(info.json()["model_version"], FIXTURE_VERSION)

            model_path.write_bytes(b"corrupt")
            with (
                patch.dict(os.environ, variables),
                self.assertRaisesRegex(ValueError, "SHA-256"),
                TestClient(create_app(FIXTURE_CONFIG)),
            ):
                self.fail("API принял другой ONNX с прежним манифестом.")

        with (
            patch.dict(
                os.environ, {"MODEL_VERSION": "wrong-version", "MODEL_PATH": ""}
            ),
            self.assertRaisesRegex(ValueError, "MODEL_VERSION"),
            TestClient(create_app(FIXTURE_CONFIG)),
        ):
            self.fail("API принял другую версию модели.")

    def test_startup_fails_without_artifact(self):
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            with (
                self.assertRaises(FileNotFoundError),
                TestClient(create_app(config_path)),
            ):
                self.fail("Приложение запустилось без конфигурации модели.")
