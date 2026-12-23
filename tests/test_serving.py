import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from busi_api import app as gateway
from busi_core.images.limits import MAX_FILE_BYTES, UPLOAD_TOO_LARGE
from busi_worker.uploads import open_uploaded_png
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from tests.fixture_model import FIXTURE_CONFIG

PREDICT_URL = "/models/predict"
RESULTS_URL = "/models/results"
UI_SENDER = "busi.reply.streamlit"


def image_bytes(
    format: str = "PNG",
    *,
    size: tuple[int, int] = (8, 8),
    byte_count: int | None = None,
) -> bytes:
    with BytesIO() as stream, Image.new("L", size) as image:
        image.save(stream, format=format)
        if byte_count is not None:
            padding = PngImagePlugin.PngInfo()
            padding.add(b"vpAg", b"\x00" * (byte_count - stream.tell() - 12))
            stream.seek(0)
            image.save(stream, format=format, pnginfo=padding)
            assert stream.tell() == byte_count
        return stream.getvalue()


@pytest.fixture
def client(monkeypatch):
    manifest_path = (
        FIXTURE_CONFIG.parent / json.loads(FIXTURE_CONFIG.read_bytes())["manifest_path"]
    )
    manifest = json.loads(manifest_path.read_bytes())
    manifest["heatmap"] = None
    monkeypatch.setattr(gateway, "catalog", lambda: {"baseline": manifest})

    @asynccontextmanager
    async def resources():
        yield AsyncMock(fetchval=AsyncMock(return_value=None)), AsyncMock()

    monkeypatch.setattr(gateway, "resources", resources)
    monkeypatch.setenv("TRITON_DEFAULT_MODEL", "baseline")
    with TestClient(gateway.app) as client:
        yield client


def test_http_contract(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/models/info").json()["model_version"] == "synthetic-mean"
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][PREDICT_URL]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert "include_heatmap" in {param["name"] for param in operation["parameters"]}
    assert client.post(PREDICT_URL).status_code == 422
    assert all(
        path.startswith("/models/") or path in {"/health", "/metrics"}
        for path in schema["paths"]
    )


def test_results_history_paginates_by_sender(client, monkeypatch):
    finished = datetime(2026, 12, 23, tzinfo=UTC)
    latest = {
        "job_id": uuid4(),
        "finished_at": finished,
        "status": 200,
        "model_version": "synthetic-mean",
        "predicted_class": "benign",
        "confidence": "0.91",
        "error": None,
    }
    earlier = {
        **latest,
        "job_id": uuid4(),
        "status": 400,
        "model_version": None,
        "predicted_class": None,
        "confidence": None,
        "error": "Invalid PNG",
    }
    fetch = AsyncMock(side_effect=[[latest, earlier], [earlier], []])
    monkeypatch.setattr(gateway, "list_results", fetch)

    response = client.get(RESULTS_URL, params={"sender": UI_SENDER, "limit": 1})
    assert response.status_code == 200
    page = response.json()
    assert page["items"] == [
        {
            **latest,
            "job_id": str(latest["job_id"]),
            "finished_at": "2026-12-23T00:00:00Z",
            "confidence": 0.91,
        }
    ]
    assert fetch.await_args.args[1:] == (UI_SENDER, 2, None, None)

    response = client.get(
        RESULTS_URL, params={"sender": UI_SENDER, "limit": 1, **page["next_cursor"]}
    )
    assert response.status_code == 200
    assert response.json()["items"][0]["error"] == "Invalid PNG"
    assert response.json()["items"][0]["model_version"] is None
    assert response.json()["next_cursor"] is None
    assert fetch.await_args.args[1:] == (UI_SENDER, 2, finished, latest["job_id"])

    response = client.get(RESULTS_URL, params={"sender": "busi.reply.unknown"})
    assert response.json() == {"items": [], "next_cursor": None}


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"sender": "invalid"},
        {"sender": UI_SENDER, "limit": 101},
        {"sender": UI_SENDER, "before": "2026-12-23T00:00:00Z"},
    ],
)
def test_history_rejects_invalid_query(client, params):
    assert client.get(RESULTS_URL, params=params).status_code == 422


def test_result_detail_uses_sender_and_returns_saved_payload(client, monkeypatch):
    path = f"{RESULTS_URL}/{uuid4()}"
    payload = {"predicted_class": "benign", "heatmap": {"image_base64": "stored"}}
    fetch = AsyncMock(
        side_effect=[
            {"status": None, "payload": None},
            {"status": 200, "payload": json.dumps(payload)},
            None,
        ]
    )
    monkeypatch.setattr(gateway, "get_result", fetch)

    response = client.get(path, params={"sender": UI_SENDER})
    assert response.status_code == 202
    assert response.headers["Location"] == f"{path}?sender={UI_SENDER}"
    assert response.json()["status_url"] == response.headers["Location"]
    assert fetch.await_args.args[1] == UI_SENDER
    assert client.get(response.headers["Location"]).json() == payload

    assert client.get(path).status_code == 404
    assert fetch.await_args.args[1] == gateway.API_REPLIES


def test_gateway_file_size_limit(client):
    response = client.post(
        PREDICT_URL,
        files={"file": ("scan.png", image_bytes(byte_count=MAX_FILE_BYTES + 1))},
    )
    assert response.status_code == 413
    assert response.json() == {"detail": UPLOAD_TOO_LARGE}


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (b"", 400),
        (b"corrupt", 400),
        (image_bytes("JPEG"), 415),
        (image_bytes(size=(4001, 4000)), 413),
    ],
)
def test_worker_rejects_invalid_images(payload, status):
    with pytest.raises(HTTPException) as error:
        with open_uploaded_png(UploadFile(BytesIO(payload), size=len(payload))):
            pytest.fail("Invalid image was accepted")
    assert error.value.status_code == status
