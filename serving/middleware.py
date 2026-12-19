"""Журнал запросов и единый формат ответа при превышении лимита."""

import json
import logging
import sys
from collections.abc import Awaitable, Callable
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import TypeAdapter, ValidationError

from serving.metrics import PREDICT_PATH
from serving.uploads import UPLOAD_TOO_LARGE

request_logger = logging.getLogger("serving.requests")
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
        if request.method == "POST" and PREDICT_PATH in (route, request.url.path):
            route = PREDICT_PATH
            request.app.state.metrics.observe_request(
                status_code, heatmap_mode(request), duration
            )
        request_logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "route": route,
                    "status_code": status_code,
                    "duration_ms": round(duration * 1000, 3),
                }
            )
        )
