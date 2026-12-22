import json
import os
import unittest
from base64 import b64decode
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from busi_api.standalone import (
    MAX_FILE_BYTES,
    MAX_REQUEST_BYTES,
    UPLOAD_TOO_LARGE,
    create_app,
)
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
from prometheus_client.parser import text_string_to_metric_families

from tests.fixture_model import (
    FIXTURE_CONFIG,
    FIXTURE_VERSION,
    fixture_png,
    grad_cam_config,
)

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
            patch("busi_api.standalone.BusiPredictor", autospec=True) as load_predictor,
        ):
            predictor = load_predictor.return_value
            predictor.model_version = PREDICTION["model_version"]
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
        with patch(
            "busi_api.standalone.BusiPredictor", autospec=True
        ) as load_predictor:
            load_predictor.return_value.model_version = PREDICTION["model_version"]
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
        with TestClient(create_app(FIXTURE_CONFIG)) as client:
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
        self.assertIn(
            "include_heatmap",
            [parameter["name"] for parameter in operation["parameters"]],
        )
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

        with patch(
            "busi_api.standalone.BusiPredictor", autospec=True
        ) as load_predictor:
            load_predictor.return_value.model_version = PREDICTION["model_version"]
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
            self.assertLogs("busi_api.requests", level="INFO") as captured,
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

            request_id = "0ea2b1d1-2bf3-4f82-a5d1-89bdbcf4c67f"
            response = client.post(
                PREDICT_URL,
                headers={"X-Request-ID": request_id},
                files={"file": ("private-scan.png", fixture_png(), "image/png")},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["X-Request-ID"], request_id)
            result = response.json()
            self.assertNotIn("heatmap", result)
            self.assertEqual(result["predicted_class"], "malignant")
            self.assertEqual(result["model_version"], FIXTURE_VERSION)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
            bad_response = client.post(
                PREDICT_URL,
                headers={"X-Request-ID": "private-untrusted-id"},
                files={"file": ("private-scan.png", b"private-content", "image/png")},
            )
            self.assertEqual(bad_response.status_code, 400)
            self.assertRegex(bad_response.headers["X-Request-ID"], r"^[0-9a-f]{32}$")

        records = [json.loads(record.getMessage()) for record in captured.records]
        self.assertEqual(
            [record["status_code"] for record in records], [200, 200, 200, 400]
        )
        self.assertEqual(len({record["request_id"] for record in records}), 4)
        for record, reply, route in zip(
            records,
            (health, info, response, bad_response),
            ("/health", "/model-info", PREDICT_URL, PREDICT_URL),
            strict=True,
        ):
            self.assertEqual(
                set(record), {"request_id", "route", "status_code", "duration_ms"}
            )
            self.assertEqual(record["request_id"], reply.headers["X-Request-ID"])
            self.assertEqual(record["route"], route)
            self.assertGreaterEqual(record["duration_ms"], 0)

    def test_metrics_distinguish_http_outcomes_and_do_not_double_count_scans(self):
        files = {"file": ("private-scan.png", fixture_png(), "image/png")}
        with TestClient(
            create_app(FIXTURE_CONFIG), raise_server_exceptions=False
        ) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.post(PREDICT_URL, files=files).status_code, 200)
            explained = client.post(f"{PREDICT_URL}?include_heatmap=yes", files=files)
            self.assertFalse(explained.json()["heatmap"]["available"])
            invalid_file = client.post(
                PREDICT_URL, files={"file": ("scan.png", b"broken")}
            )
            self.assertEqual(invalid_file.status_code, 400)
            invalid_query = client.post(
                f"{PREDICT_URL}?include_heatmap=private", files=files
            )
            self.assertEqual(invalid_query.status_code, 422)
            with patch(
                "busi_worker.inference.preprocess_image", side_effect=RuntimeError
            ):
                failed = client.post(PREDICT_URL, files=files)
            self.assertEqual(failed.status_code, 500)
            self.assertRegex(failed.headers["X-Request-ID"], r"^[0-9a-f]{32}$")
            response = client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["Content-Type"].startswith("text/plain"))
        samples = {
            (sample.name, frozenset(sample.labels.items())): sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
        }

        def metric(name: str, **labels: str) -> float:
            return samples[name, frozenset(labels.items())]

        for code, mode in (
            ("200", "false"),
            ("200", "true"),
            ("400", "false"),
            ("422", "invalid"),
            ("500", "false"),
        ):
            self.assertEqual(
                metric(
                    "busi_http_requests_total", status_code=code, include_heatmap=mode
                ),
                1,
            )
        self.assertEqual(metric("busi_model_info", model_version=FIXTURE_VERSION), 1)
        self.assertEqual(metric("busi_inference_duration_seconds_count"), 2)
        self.assertEqual(metric("busi_prediction_score_count"), 1)
        self.assertEqual(
            metric("busi_predictions_total", predicted_class="malignant"), 1
        )
        self.assertEqual(metric("busi_heatmaps_available_total"), 0)
        self.assertEqual(metric("busi_input_size_pixels_count", dimension="width"), 2)
        self.assertNotIn("private", response.text)

    def test_optional_heatmap_highlights_evidence_for_predicted_class(self):
        with BytesIO() as stream, Image.new("RGB", (12, 8)) as scan:
            scan.paste((96, 0, 0), (0, 0, 6, 8))
            scan.paste((0, 0, 255), (6, 0, 12, 8))
            scan.save(stream, format="PNG")
            files = {"file": ("scan.png", stream.getvalue(), "image/png")}

        with (
            TemporaryDirectory() as directory,
            TestClient(create_app(grad_cam_config(Path(directory)))) as client,
        ):
            self.assertTrue(client.get("/model-info").json()["heatmap_available"])
            plain = client.post(PREDICT_URL, files=files)
            explained = client.post(
                PREDICT_URL, params={"include_heatmap": "true"}, files=files
            )
            metrics = client.get("/metrics")
        self.assertEqual(plain.status_code, 200, plain.text)
        self.assertEqual(explained.status_code, 200, explained.text)
        result = explained.json()
        heatmap = result.pop("heatmap")
        self.assertEqual(result, plain.json())
        self.assertEqual(result["predicted_class"], "malignant")
        self.assertTrue(heatmap["available"])
        self.assertIn("busi_heatmaps_available_total 1.0", metrics.text)
        self.assertEqual(heatmap["method"], "grad-cam")
        self.assertEqual(heatmap["format"], "png")
        with Image.open(
            BytesIO(b64decode(heatmap["image_base64"], validate=True))
        ) as overlay:
            self.assertEqual(overlay.format, "PNG")
            self.assertEqual(overlay.size, (12, 8))
            self.assertEqual(overlay.getpixel((1, 4)), (96, 0, 0))
            self.assertNotEqual(overlay.getpixel((10, 4)), (0, 0, 255))

    def test_heatmap_failure_preserves_prediction(self):
        files = {"file": ("scan.png", fixture_png(), "image/png")}
        with (
            TemporaryDirectory() as directory,
            TestClient(create_app(grad_cam_config(Path(directory)))) as client,
            patch("busi_worker.inference.render_overlay", side_effect=ValueError),
            self.assertLogs("busi_worker.inference", level="ERROR"),
        ):
            plain = client.post(PREDICT_URL, files=files)
            explained = client.post(
                PREDICT_URL, params={"include_heatmap": "true"}, files=files
            )
        self.assertEqual(plain.status_code, 200, plain.text)
        self.assertEqual(explained.status_code, 200, explained.text)
        self.assertEqual(
            explained.json(), {**plain.json(), "heatmap": {"available": False}}
        )

    def test_heatmap_is_unavailable_for_an_unsupported_model(self):
        files = {"file": ("scan.png", fixture_png(), "image/png")}
        with TestClient(create_app(FIXTURE_CONFIG)) as client:
            response = client.post(
                PREDICT_URL, params={"include_heatmap": "true"}, files=files
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["heatmap"], {"available": False})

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
