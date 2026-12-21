"""Запросы к API инференса и проверка ответов модели."""

import json
import logging
import os
import sys
from base64 import b64decode
from time import perf_counter
from uuid import uuid4

import httpx
from opentelemetry import trace
from opentelemetry.context import Context

from busi import telemetry

from .images import (
    INVALID_IMAGE,
    UNSUPPORTED_IMAGE,
    UPLOAD_TOO_LARGE,
    decode_preview,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"
CLASS_LABELS = {
    "normal": "Норма",
    "benign": "Доброкачественный",
    "malignant": "Злокачественный",
}
HEATMAP_LABELS = {
    "grad-cam": "Grad-CAM",
    "attention-rollout": "Attention Rollout",
}
INVALID_RESPONSE = "API вернул некорректный результат."
UPLOAD_ERRORS = {
    400: INVALID_IMAGE,
    413: UPLOAD_TOO_LARGE,
    415: UNSUPPORTED_IMAGE,
    422: "API не принял файл. Загрузите снимок повторно.",
}
request_logger = logging.getLogger("busi_ui.requests")
if not request_logger.handlers:
    request_logger.addHandler(logging.StreamHandler(sys.stdout))
request_logger.setLevel(logging.INFO)
request_logger.propagate = False


def request_inference(
    content: bytes, filename: str, *, include_heatmap: bool = False
) -> dict:
    """Отправить PNG в API и преобразовать ошибки запроса и ответа в ValueError."""
    api_url = os.environ.get("BUSI_API_URL", "").strip() or DEFAULT_API_URL
    route = "/api/v1/predict"
    prediction_url = f"{api_url.rstrip('/')}{route}"
    request_id = uuid4().hex
    started = perf_counter()
    status_code = None
    with telemetry.get_tracer("busi-frontend").start_as_current_span(
        f"POST {route}",
        context=Context(),
        kind=trace.SpanKind.CLIENT,
        attributes={
            "http.request.method": "POST",
            "http.route": route,
            "busi.heatmap.mode": "true" if include_heatmap else "false",
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        headers = {"X-Request-ID": request_id}
        telemetry.TRACE_CONTEXT.inject(headers)
        try:
            response = httpx.post(
                prediction_url,
                params={"include_heatmap": "true"} if include_heatmap else None,
                files={"file": (filename, content, "image/png")},
                headers=headers,
                timeout=60 if include_heatmap else 10,
            )
            status_code = response.status_code
            telemetry.record_http_status(span, status_code, server=False)
            if status_code != 200:
                raise ValueError(
                    UPLOAD_ERRORS.get(
                        status_code,
                        f"Ошибка API (HTTP {status_code}). Повторите попытку.",
                    )
                )
            try:
                result = response.json()
            except ValueError:
                telemetry.mark_error(span, "invalid_response")
                raise ValueError(INVALID_RESPONSE) from None
            if not isinstance(result, dict):
                telemetry.mark_error(span, "invalid_response")
                raise ValueError(INVALID_RESPONSE)
            heatmap = result.get("heatmap")
            if include_heatmap and isinstance(heatmap, dict):
                available = heatmap.get("available")
                if isinstance(available, bool):
                    span.set_attribute("busi.heatmap.available", available)
            return result
        except httpx.TimeoutException:
            telemetry.mark_error(span, "timeout")
            raise ValueError("API не ответил вовремя. Повторите попытку.") from None
        except (httpx.RequestError, httpx.InvalidURL):
            telemetry.mark_error(span, "connection_error")
            raise ValueError(
                "Не удалось подключиться к API. Проверьте, что он запущен."
            ) from None
        finally:
            request_logger.info(
                json.dumps(
                    {
                        "request_id": request_id,
                        **telemetry.trace_id_fields(span),
                        "route": route,
                        "status_code": status_code,
                        "duration_ms": round((perf_counter() - started) * 1000, 3),
                    }
                )
            )


def request_prediction(
    content: bytes, filename: str
) -> tuple[str, dict[str, float], str]:
    """Вернуть проверенные класс, вероятности и версию модели из ответа API."""
    result = request_inference(content, filename)
    predicted_class = result.get("predicted_class")
    probabilities = result.get("probabilities")
    model_version = result.get("model_version")

    if (
        not isinstance(predicted_class, str)
        or predicted_class not in CLASS_LABELS
        or not isinstance(probabilities, dict)
        or not isinstance(model_version, str)
        or not model_version.strip()
    ):
        raise ValueError(INVALID_RESPONSE)
    for label in CLASS_LABELS:
        score = probabilities.get(label)
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(INVALID_RESPONSE)
    return predicted_class, probabilities, model_version


def request_heatmap(
    content: bytes, filename: str, *, predicted_class: str, model_version: str
) -> tuple[str, bytes]:
    """Вернуть метод и байты PNG-карты для указанных класса и версии модели."""
    result = request_inference(content, filename, include_heatmap=True)
    # Между запросами модель могла смениться. Показываем карту для текущего результата.
    if (
        result.get("model_version") != model_version
        or result.get("predicted_class") != predicted_class
    ):
        raise ValueError("Результат модели изменился. Классифицируйте снимок повторно.")

    heatmap = result.get("heatmap")
    if not isinstance(heatmap, dict) or heatmap.get("available") is not True:
        raise ValueError("Тепловая карта недоступна для этого результата.")
    try:
        method = heatmap["method"]
        if heatmap["format"] != "png" or method not in HEATMAP_LABELS:
            raise ValueError
        overlay = b64decode(heatmap["image_base64"], validate=True)
        decode_preview(overlay).close()
    except (KeyError, TypeError, ValueError):
        raise ValueError("API вернул некорректную тепловую карту.") from None
    return method, overlay
