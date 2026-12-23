"""Лимиты загрузки и проверка снимка перед инференсом."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from busi_core.images.limits import (
    INVALID_IMAGE,
    MAX_FILE_BYTES,
    MAX_IMAGE_PIXELS,
    UNSUPPORTED_IMAGE,
    UPLOAD_TOO_LARGE,
)
from fastapi import HTTPException, UploadFile
from PIL import Image


@contextmanager
def open_uploaded_png(file: UploadFile) -> Iterator[Image.Image]:
    """Проверить загрузку и предоставить декодированный PNG до выхода из контекста."""
    if file.size is not None and file.size > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE)

    with ExitStack() as stack:
        try:
            image = stack.enter_context(Image.open(file.file))
            if image.format != "PNG":
                raise HTTPException(status_code=415, detail=UNSUPPORTED_IMAGE)
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE)
            image.verify()
            # После verify() Pillow требует заново открыть PNG для чтения пикселей.
            image = stack.enter_context(Image.open(file.file))
            image.load()
        except Image.DecompressionBombError:
            raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE) from None
        except (OSError, SyntaxError, ValueError):
            raise HTTPException(status_code=400, detail=INVALID_IMAGE) from None

        yield image
