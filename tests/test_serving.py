import json
from contextlib import asynccontextmanager
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from busi_api import app as gateway
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from busi.image_limits import MAX_FILE_BYTES, UPLOAD_TOO_LARGE
from busi_worker.uploads import open_uploaded_png
from busi_worker.uploads import open_uploaded_png
from tests.fixture_model import FIXTURE_CONFIG

PREDICT_URL = "/api/v1/predict"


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
    manifest_path = FIXTURE_CONFIG.parent / json.loads(
        FIXTURE_CONFIG.read_bytes()
    )["manifest_path"]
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
    assert client.get("/model-info").json()["model_version"] == "synthetic-mean"
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][PREDICT_URL]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert "include_heatmap" in {param["name"] for param in operation["parameters"]}
    assert client.post(PREDICT_URL).status_code == 422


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
