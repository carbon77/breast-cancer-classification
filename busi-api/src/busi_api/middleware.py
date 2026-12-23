"""Журнал запросов и единый формат ответа при превышении лимита."""

import json
import logging
import sys
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from time import perf_counter
from uuid import UUID, uuid4

from busi_core import telemetry
from busi_core.images.limits import UPLOAD_TOO_LARGE
from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from opentelemetry import trace
from opentelemetry.context import Context
from pydantic import TypeAdapter, ValidationError

from busi_api.metrics import PREDICT_PATH

request_logger = logging.getLogger("busi_api.requests")
if not request_logger.handlers:
    request_logger.addHandler(logging.StreamHandler(sys.stdout))
request_logger.setLevel(logging.INFO)
request_logger.propagate = False
HEATMAP_QUERY = TypeAdapter(bool)


def request_uuid(value: str) -> str:
    if len(value) in (32, 36):
        try:
            identifier = UUID(value)
        except ValueError:
            pass
        else:
            if value.lower() in (identifier.hex, str(identifier)):
                return value
    return uuid4().hex


def heatmap_mode(request: Request) -> str:
    value = request.query_params.get("include_heatmap", "false")
    try:
        return "true" if HEATMAP_QUERY.validate_python(value) else "false"
    except ValidationError:
        return "invalid"


async def internal_server_error(request: Request, _: Exception) -> Response:
    return PlainTextResponse(
        "Internal Server Error",
        status_code=500,
        headers={"X-Request-ID": request.state.request_id},
    )


async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Записать статус и длительность запроса и привести ответ 413 к формату JSON."""
    request_id = request_uuid(request.headers.get("X-Request-ID", ""))
    request.state.request_id = request_id
    started = perf_counter()
    status_code = 500
    is_prediction = request.method == "POST" and request.url.path in (
        PREDICT_PATH,
        request.scope.get("root_path", "") + PREDICT_PATH,
    )
    mode = heatmap_mode(request) if is_prediction else None
    span_context = nullcontext(trace.INVALID_SPAN)
    if is_prediction:
        parent = telemetry.TRACE_CONTEXT.extract(request.headers, context=Context())
        span_context = telemetry.get_tracer("busi-api").start_as_current_span(
            f"POST {PREDICT_PATH}",
            context=parent,
            kind=trace.SpanKind.SERVER,
            attributes={
                "http.request.method": "POST",
                "http.route": PREDICT_PATH,
                "busi.heatmap.mode": mode,
            },
            record_exception=False,
            set_status_on_exception=False,
        )
    with span_context as span:
        try:
            response = await call_next(request)
            status_code = response.status_code
            if status_code == 413:
                # Ограничитель тела FastAPI может ответить обычным текстом.
                response = JSONResponse({"detail": UPLOAD_TOO_LARGE}, status_code=413)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration = perf_counter() - started
            route = getattr(request.scope.get("route"), "path", "unmatched")
            if mode is not None:
                route = PREDICT_PATH
                request.app.state.metrics.observe_request(status_code, mode, duration)
                telemetry.record_http_status(span, status_code, server=True)
            request_logger.info(
                json.dumps(
                    {
                        "request_id": request_id,
                        **telemetry.trace_id_fields(span),
                        "route": route,
                        "status_code": status_code,
                        "duration_ms": round(duration * 1000, 3),
                    }
                )
            )
