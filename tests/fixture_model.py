"""Детерминированный артефакт и синтетический PNG для проверок инференса."""

from io import BytesIO
from pathlib import Path

from PIL import Image

FIXTURE_CONFIG = Path(__file__).resolve().parent / "fixtures/serving/config.json"
FIXTURE_VERSION = "synthetic-mean"
PIXELS = (32, 128, 224)


def fixture_png() -> bytes:
    with BytesIO() as stream, Image.new("RGB", (8, 8), PIXELS) as image:
        image.save(stream, format="PNG")
        return stream.getvalue()
