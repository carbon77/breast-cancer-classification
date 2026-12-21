"""Проверка живого HTTP-сервиса на синтетическом ONNX-артефакте."""

import os
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from math import isclose
from pathlib import Path
from queue import Empty, Queue
from socket import socket
from subprocess import STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from unittest.mock import patch

import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from PIL import Image

from busi import CLASSES, telemetry
from busi_ui.api_client import request_heatmap, request_prediction
from model_prep.prepare_model import prepare_model
from tests.fixture_model import (
    FIXTURE_CONFIG,
    FIXTURE_VERSION,
    fixture_png,
    grad_cam_config,
)
from tests.test_prepare_model import write_archive

PROJECT = Path(__file__).resolve().parents[2]
API_JAR = Path(
    os.environ.get("BUSI_API_JAR", PROJECT / "serving/build/libs/busi-api.jar")
).resolve()
MAX_REQUEST_BYTES = 11 * 1024**2
UPLOAD_TOO_LARGE = "Лимиты загрузки: файл 10 МиБ, запрос 11 МиБ, изображение 16 Мп."


def wait_for_health(client: httpx.Client, process: Popen) -> None:
    deadline = time.monotonic() + 60
    while process.poll() is None and time.monotonic() < deadline:
        try:
            response = client.get("/health", timeout=1)
            if response.status_code == 200:
                assert response.json() == {"status": "ok"}
                return
        except httpx.RequestError:
            pass
        time.sleep(0.2)
    raise RuntimeError("API не ответил на /health.")


def check_streaming_limit(client: httpx.Client) -> None:
    def multipart():
        yield (
            b'--busi\r\nContent-Disposition: form-data; name="file"; filename="scan.png"'
            b"\r\nContent-Type: image/png\r\n\r\n"
        )
        chunk = b"\x00" * 64 * 1024
        for _ in range(MAX_REQUEST_BYTES // len(chunk)):
            yield chunk
        yield b"\r\n--busi--\r\n"

    request = client.build_request(
        "POST",
        "/api/v1/predict",
        headers={"Content-Type": "multipart/form-data; boundary=busi"},
        content=multipart(),
    )
    assert "content-length" not in request.headers
    response = client.send(request)
    assert response.status_code == 413, response.text
    assert response.json() == {"detail": UPLOAD_TOO_LARGE}, response.text


@contextmanager
def api(config: Path, version: str, traces: str = ""):
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    java = "java.exe" if os.name == "nt" else "java"
    if java_home := os.environ.get("JAVA_HOME"):
        java = str(Path(java_home) / "bin" / java)
    command = [
        java,
        "--enable-native-access=ALL-UNNAMED",
        "-Djava.awt.headless=true",
        "-jar",
        str(API_JAR),
        "--server.address=127.0.0.1",
        f"--server.port={port}",
    ]
    env = {
        **os.environ,
        "MODEL_CONFIG_PATH": str(config),
        "MODEL_PATH": "",
        "MODEL_VERSION": version,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": traces,
    }
    with TemporaryFile() as output:
        process = Popen(command, env=env, stdout=output, stderr=STDOUT)
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False
            ) as client:
                wait_for_health(client, process)
                yield client
        except Exception:
            output.seek(0)
            print(output.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except TimeoutExpired:
                    process.kill()
                    process.wait()


@contextmanager
def trace_receiver():
    batches = Queue()

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            batches.put(ExportTraceServiceRequest.FromString(payload))
            response = ExportTraceServiceResponse().SerializeToString()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/traces", batches
        finally:
            server.shutdown()
            thread.join()


def verify_trace(batches) -> None:
    spans = {}
    deadline = time.monotonic() + 20
    expected = {
        "png.decode",
        "model.preprocess",
        "model.inference",
        "model.postprocess",
        "model.heatmap",
    }
    while time.monotonic() < deadline:
        try:
            batch = batches.get(timeout=max(0.1, deadline - time.monotonic()))
        except Empty:
            break
        for resource in batch.resource_spans:
            service = next(
                attr.value.string_value
                for attr in resource.resource.attributes
                if attr.key == "service.name"
            )
            for scope in resource.scope_spans:
                for span in scope.spans:
                    spans[span.span_id] = (service, span)
        for service, server in spans.values():
            if service != "busi-api" or server.name != "POST /api/v1/predict":
                continue
            children = {
                span.name
                for _, span in spans.values()
                if span.parent_span_id == server.span_id
            }
            if expected <= children and server.parent_span_id in spans:
                client_service, client = spans[server.parent_span_id]
                assert client_service == "busi-frontend"
                assert server.trace_id == client.trace_id
                assert all(not span.events for _, span in spans.values())
                return
    raise AssertionError("Did not receive linked Streamlit and Java OTLP spans")


def main() -> None:
    with api(FIXTURE_CONFIG, FIXTURE_VERSION) as client:
        response = client.post(
            "/api/v1/predict",
            files={"file": ("synthetic.png", fixture_png(), "image/png")},
        )
        response.raise_for_status()
        result = response.json()
        assert result["predicted_class"] == "malignant", result
        assert result["model_version"] == FIXTURE_VERSION, result
        assert set(result["probabilities"]) == set(CLASSES), result
        assert isclose(sum(result["probabilities"].values()), 1.0), result
        check_streaming_limit(client)

    with TemporaryDirectory() as directory, trace_receiver() as (endpoint, batches):
        root = Path(directory)
        source = root / "source"
        source.mkdir()
        grad_cam_config(source)
        archive = root / "grad-cam.zip"
        write_archive(
            archive,
            "synthetic-grad-cam",
            model=(source / "model.onnx").read_bytes(),
            manifest_updates={"model": "baseline"},
        )
        config = root / "serving/config.json"
        prepare_model(archive, config)
        with (
            api(config, "synthetic-grad-cam", endpoint) as client,
            patch.dict(
                os.environ,
                {
                    "BUSI_API_URL": str(client.base_url),
                    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": endpoint,
                },
            ),
        ):
            telemetry.get_tracer.cache_clear()
            with BytesIO() as stream, Image.new("RGB", (12, 8)) as scan:
                scan.paste((96, 0, 0), (0, 0, 6, 8))
                scan.paste((0, 0, 255), (6, 0, 12, 8))
                scan.save(stream, format="PNG")
                png = stream.getvalue()
            label, _, version = request_prediction(png, "synthetic.png")
            method, overlay = request_heatmap(
                png, "synthetic.png", predicted_class=label, model_version=version
            )
            assert label == "malignant" and method == "grad-cam"
            with Image.open(BytesIO(overlay)) as image:
                assert image.size == (12, 8)
                assert image.getpixel((1, 4)) == (96, 0, 0)
                assert image.getpixel((10, 4)) != (0, 0, 255)
            verify_trace(batches)
    print("Java CPU, streaming upload, Grad-CAM, and Streamlit tracing smoke passed")


if __name__ == "__main__":
    main()
