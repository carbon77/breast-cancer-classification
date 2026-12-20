"""Проверка сквозных трасс без запущенного Tempo."""

import json
import logging
from base64 import b64encode
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from busi import telemetry
from frontend.busi_ui.api_client import request_heatmap, request_prediction
from serving.app import create_app
from serving.metrics import PREDICT_PATH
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
        for name in ("busi-frontend", "busi-api")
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


def test_streamlit_and_api_share_a_trace_per_request(
    exporter, monkeypatch, tmp_path, caplog
):
    png = fixture_png()
    for name in ("busi_ui.requests", "serving.requests"):
        monkeypatch.setattr(logging.getLogger(name), "handlers", [caplog.handler])
    with TestClient(create_app(grad_cam_config(tmp_path))) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        predicted_class, _, version = request_prediction(png, FILENAME)
        method, _ = request_heatmap(
            png, FILENAME, predicted_class=predicted_class, model_version=version
        )
        assert method == "grad-cam"
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200

    logs = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name in {"busi_ui.requests", "serving.requests"}
    ]
    assert len(logs) == 6
    assert all("trace_id" not in log for log in logs if log["route"] != PREDICT_PATH)
    spans = exporter.get_finished_spans()
    trace_ids = {span.context.trace_id for span in spans}
    assert len(trace_ids) == 2
    for trace_id in trace_ids:
        related = [span for span in spans if span.context.trace_id == trace_id]
        (frontend,) = (span for span in related if span.kind == trace.SpanKind.CLIENT)
        (server,) = (span for span in related if span.kind == trace.SpanKind.SERVER)
        assert frontend.parent is None
        assert server.parent.span_id == frontend.context.span_id
        assert server.parent.is_remote
        assert frontend.resource.attributes["service.name"] == "busi-frontend"
        assert server.resource.attributes["service.name"] == "busi-api"
        mode = server.attributes["busi.heatmap.mode"]
        for span in (frontend, server):
            assert span.attributes["http.route"] == PREDICT_PATH
            assert span.attributes["http.response.status_code"] == 200
            assert span.attributes["busi.heatmap.mode"] == mode
        children = {
            span.name: span for span in related if span not in (frontend, server)
        }
        expected = MODEL_SPANS
        if mode == "true":
            expected = expected | {"model.heatmap"}
            for span in (frontend, server, children["model.heatmap"]):
                assert span.attributes["busi.heatmap.available"] is True
        else:
            assert mode == "false"
            assert "busi.heatmap.available" not in server.attributes
        assert set(children) == expected
        for child in children.values():
            assert child.resource.attributes["service.name"] == "busi-api"
            assert child.parent.span_id == server.context.span_id

        matching = [
            log
            for log in logs
            if log.get("trace_id") == trace.format_trace_id(trace_id)
        ]
        api_log, frontend_log = matching
        assert api_log["request_id"] == frontend_log["request_id"]
    assert {
        span.attributes["busi.heatmap.mode"]
        for span in spans
        if span.kind == trace.SpanKind.SERVER
    } == {"true", "false"}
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
