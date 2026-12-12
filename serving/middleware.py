"""Журнал запросов и единый формат ответа при превышении лимита."""

import json
import logging
import sys
from collections.abc import Awaitable, Callable
from time import perf_counter
from uuid import uuid4

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from serving.uploads import UPLOAD_TOO_LARGE

request_logger = logging.getLogger("serving.requests")
if not request_logger.handlers:
    request_logger.addHandler(logging.StreamHandler(sys.stdout))
request_logger.setLevel(logging.INFO)
request_logger.propagate = False


async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Записать статус и длительность запроса и привести ответ 413 к формату JSON."""
    request_id = uuid4().hex
    started = perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        if status_code == 413:
            # Ограничитель тела FastAPI может ответить обычным текстом.
            return JSONResponse({"detail": UPLOAD_TOO_LARGE}, status_code=413)
        return response
    finally:
        request_logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "status_code": status_code,
                    "duration_ms": round((perf_counter() - started) * 1000, 3),
                }
            )
        )
