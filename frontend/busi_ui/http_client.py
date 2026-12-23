"""HTTP-клиент для демонстрационной страницы busi-api."""

import os
from time import sleep
from uuid import uuid4

import httpx

from .predictions import INVALID_RESPONSE, UPLOAD_ERRORS

RESULTS_PATH = "/models/results"
API_UNAVAILABLE = (
    "Не удалось связаться с busi-api. Для демонстрации запустите полный стек: make up."
)


def api_url() -> str:
    return os.getenv("BUSI_API_URL") or "http://127.0.0.1:8000"


def get_active_model() -> tuple[str, str] | None:
    try:
        with httpx.Client(base_url=api_url(), timeout=2) as client:
            response = client.get("/models/info")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    name = payload.get("model_name")
    version = payload.get("model_version")
    if isinstance(name, str) and isinstance(version, str) and name and version:
        return name, version
    return None


def request_inference(content: bytes, *, include_heatmap: bool = False) -> dict:
    job_id = str(uuid4())
    result_url = f"{RESULTS_PATH}/{job_id}"
    try:
        with httpx.Client(
            base_url=api_url(), timeout=60 if include_heatmap else 10
        ) as client:
            try:
                response = client.post(
                    "/models/predict",
                    headers={"X-Job-ID": job_id},
                    files={"file": ("scan.png", content, "image/png")},
                    params={"include_heatmap": str(include_heatmap).lower()},
                )
            except httpx.ReadTimeout:
                response = client.get(result_url)

            while response.status_code == 202:
                sleep(1)
                response = client.get(result_url)
    except httpx.RequestError as error:
        raise ValueError(API_UNAVAILABLE) from error

    if response.status_code != 200:
        raise ValueError(
            UPLOAD_ERRORS.get(
                response.status_code,
                f"busi-api вернул ошибку HTTP {response.status_code}.",
            )
        )
    try:
        payload = response.json()
    except ValueError:
        raise ValueError(INVALID_RESPONSE) from None
    if not isinstance(payload, dict):
        raise ValueError(INVALID_RESPONSE)
    return payload


def get_history(sender: str, cursor: dict[str, str] | None) -> dict:
    return get_history_json(RESULTS_PATH, {"sender": sender, **(cursor or {})})


def get_saved_prediction(sender: str, job_id: str) -> dict:
    return get_history_json(f"{RESULTS_PATH}/{job_id}", {"sender": sender})


def get_history_json(path: str, params: dict[str, str]) -> dict:
    try:
        with httpx.Client(base_url=api_url(), timeout=10) as client:
            response = client.get(path, params=params)
    except httpx.RequestError as error:
        raise ValueError(API_UNAVAILABLE) from error
    if response.status_code == 422:
        raise ValueError("Укажите Kafka-топик отправителя в формате busi.reply.<имя>.")
    if response.status_code == 404:
        raise ValueError("Результат больше недоступен. Обновите историю.")
    if response.status_code != 200:
        raise ValueError(f"Не удалось получить историю. HTTP {response.status_code}.")
    try:
        payload = response.json()
    except ValueError:
        raise ValueError(INVALID_RESPONSE) from None
    if not isinstance(payload, dict):
        raise ValueError(INVALID_RESPONSE)
    return payload
