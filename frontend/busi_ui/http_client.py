"""HTTP-клиент для демонстрационной страницы busi-api."""

import os
from time import sleep
from uuid import uuid4

import httpx

from .predictions import INVALID_RESPONSE, UPLOAD_ERRORS


def request_inference(content: bytes, *, include_heatmap: bool = False) -> dict:
    job_id = str(uuid4())
    base_url = os.getenv("BUSI_API_URL") or "http://127.0.0.1:8000"
    result_url = f"/api/v1/results/{job_id}"
    try:
        with httpx.Client(
            base_url=base_url, timeout=60 if include_heatmap else 10
        ) as client:
            try:
                response = client.post(
                    "/api/v1/predict",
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
        raise ValueError(
            "Не удалось связаться с busi-api. Для демонстрации запустите полный стек: make up."
        ) from error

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
