"""Проверка сквозных трасс без запущенного Tempo."""

import json
from base64 import b64encode
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from busi_api.metrics import PREDICT_PATH
from busi_api.standalone import create_app
from busi_worker.app import infer
from busi_worker.inference import BusiPredictor
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from busi import telemetry
from frontend.busi_ui import broker_client
from tests.fixture_model import FIXTURE_CONFIG, fixture_png, grad_cam_config

FILENAME = "private-scan.png"
PRIVATE_CONTENT = b"private-upload-content"
PRIVATE_ERROR = "private-inference-error"
MODEL_SPANS = {"png.decode", "model.preprocess", "model.inference", "model.postprocess"}


@pytest.fixture
def exporter(monkeypatch):
    exporter = InMemorySpanExporter()
    providers = {
        name: TracerProvider(
            resource=Resource({"service.name": name}), shutdown_on_exit=False
        )
        for name in ("busi-frontend", "busi-api", "busi-worker")
    }
    for provider in providers.values():
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        telemetry, "get_tracer", lambda name: providers[name].get_tracer("test")
    )
    yield exporter
    for provider in providers.values():
        provider.shutdown()


def assert_safe_spans(spans, png):
    assert all(not span.events and span.status.description is None for span in spans)
    serialized = "\n".join(span.to_json() for span in spans)
    for private in (
        FILENAME,
        PRIVATE_CONTENT.decode(),
        PRIVATE_ERROR,
        b64encode(png).decode(),
        "predicted_class",
        "probabilities",
        "malignant",
        "image_base64",
    ):
        assert private not in serialized


def test_streamlit_propagates_trace_to_worker(exporter, monkeypatch, tmp_path):
    model = BusiPredictor(grad_cam_config(tmp_path))
    jobs = []

    async def deliver(content, headers, job_id):
        jobs.append(job_id)
        message = SimpleNamespace(body=content, headers=headers)
        prediction = infer(model, message, headers["include_heatmap"])
        return json.dumps({"status": 200, "result": prediction}).encode()

    monkeypatch.setattr(broker_client, "exchange_prediction", deliver)
    png = fixture_png()
    predicted, _, version = broker_client.request_prediction(png)
    method, _ = broker_client.request_heatmap(
        png, predicted_class=predicted, model_version=version
    )
    assert method == "grad-cam"
    assert len(set(jobs)) == 2
    spans = exporter.get_finished_spans()
    consumers = [span for span in spans if span.kind == trace.SpanKind.CONSUMER]
    assert len(consumers) == 2
    for consumer in consumers:
        (producer,) = (
            span
            for span in spans
            if span.kind == trace.SpanKind.PRODUCER
            and span.context.trace_id == consumer.context.trace_id
        )
        assert consumer.parent.span_id == producer.context.span_id
        assert consumer.resource.attributes["service.name"] == "busi-worker"
    assert_safe_spans(spans, png)


def test_failed_and_unavailable_predictions(exporter):
    png = fixture_png()
    files = {"file": (FILENAME, png, "image/png")}
    with TestClient(
        create_app(FIXTURE_CONFIG), raise_server_exceptions=False
    ) as client:
        invalid = client.post(
            PREDICT_PATH,
            headers={"traceparent": "malformed"},
            files={"file": (FILENAME, PRIVATE_CONTENT, "image/png")},
        )
        with patch(
            "onnxruntime.InferenceSession.run", side_effect=RuntimeError(PRIVATE_ERROR)
        ):
            failed = client.post(PREDICT_PATH, files=files)
        unavailable = client.post(
            PREDICT_PATH, params={"include_heatmap": "true"}, files=files
        )
    assert invalid.status_code == 400
    assert failed.status_code == 500
    assert unavailable.status_code == 200
    assert unavailable.json()["heatmap"] == {"available": False}

    spans = exporter.get_finished_spans()
    servers = {
        span.attributes["http.response.status_code"]: span
        for span in spans
        if span.kind == trace.SpanKind.SERVER
    }
    assert set(servers) == {400, 500, 200}
    assert all(server.parent is None for server in servers.values())
    assert len({server.context.trace_id for server in servers.values()}) == 3
    assert servers[400].attributes["error.type"] == "invalid_upload"
    assert servers[500].attributes["error.type"] == "http_error"
    assert servers[500].status.status_code == trace.StatusCode.ERROR
    assert servers[200].attributes["busi.heatmap.available"] is False
    for status, name, key, value in (
        (400, "png.decode", "error.type", "invalid_upload"),
        (500, "model.inference", "error.type", "inference_failed"),
        (200, "model.heatmap", "busi.heatmap.available", False),
    ):
        server = servers[status]
        (span,) = (
            span
            for span in spans
            if span.name == name and span.context.trace_id == server.context.trace_id
        )
        assert span.parent.span_id == server.context.span_id
        assert span.attributes[key] == value
    assert_safe_spans(spans, png)
