"""Проверка сквозных трасс без запущенного Tempo."""

import json
from base64 import b64encode
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from busi_core import telemetry
from busi_worker.app import infer
from fastapi import HTTPException
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from frontend.busi_ui import broker_client
from tests.fixture_model import (
    FIXTURE_CONFIG,
    fixture_png,
    grad_cam_config,
    reference_predictor,
)

FILENAME = "private-scan.png"
PRIVATE_CONTENT = b"private-upload-content"
PRIVATE_ERROR = "private-inference-error"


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
    model = reference_predictor(grad_cam_config(tmp_path))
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
    model = reference_predictor(FIXTURE_CONFIG)
    message = SimpleNamespace(body=png, headers={})
    with pytest.raises(HTTPException) as invalid:
        infer(model, SimpleNamespace(body=PRIVATE_CONTENT, headers={}), False)
    assert invalid.value.status_code == 400
    with (
        patch.object(model.session, "run", side_effect=RuntimeError(PRIVATE_ERROR)),
        pytest.raises(RuntimeError, match=PRIVATE_ERROR),
    ):
        infer(model, message, False)
    assert infer(model, message, True)["heatmap"] == {"available": False}

    spans = exporter.get_finished_spans()
    for name, key, value in (
        ("png.decode", "error.type", "invalid_upload"),
        ("model.inference", "error.type", "inference_failed"),
        ("model.heatmap", "busi.heatmap.available", False),
    ):
        (span,) = (
            span
            for span in spans
            if span.name == name and span.attributes.get(key) == value
        )
        assert span.parent is not None
    assert_safe_spans(
        [span for span in spans if span.kind != trace.SpanKind.CONSUMER], png
    )
