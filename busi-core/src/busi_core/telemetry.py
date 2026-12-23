"""Трассировка запросов BUSI через OpenTelemetry."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

TRACE_CONTEXT = TraceContextTextMapPropagator()
HTTP_ERRORS = {
    400: "invalid_upload",
    413: "upload_too_large",
    415: "unsupported_image",
    422: "invalid_request",
}


@cache
def get_tracer(service_name: str) -> trace.Tracer:
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if not endpoint:
        return trace.NoOpTracerProvider().get_tracer("busi")
    provider = TracerProvider(resource=Resource({"service.name": service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=2))
    )
    return provider.get_tracer("busi")


def mark_error(span: trace.Span, category: str) -> None:
    span.set_attribute("error.type", category)
    span.set_status(trace.StatusCode.ERROR)


def record_http_status(span: trace.Span, status_code: int, *, server: bool) -> None:
    span.set_attribute("http.response.status_code", status_code)
    if status_code >= 400:
        span.set_attribute("error.type", HTTP_ERRORS.get(status_code, "http_error"))
        if status_code >= 500 or not server:
            span.set_status(trace.StatusCode.ERROR)


def trace_id_fields(span: trace.Span) -> dict[str, str]:
    context = span.get_span_context()
    return (
        {"trace_id": trace.format_trace_id(context.trace_id)}
        if context.is_valid
        else {}
    )


MODEL_SERVICE = ContextVar("model_service", default="busi-api")


@contextmanager
def model_span(name: str, error_category: str) -> Iterator[trace.Span]:
    if not trace.get_current_span().is_recording():
        yield trace.INVALID_SPAN
        return
    with get_tracer(MODEL_SERVICE.get()).start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except Exception:
            mark_error(span, error_category)
            raise
