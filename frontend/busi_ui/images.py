"""Проверка PNG перед показом в интерфейсе."""

from io import BytesIO

from PIL import Image

MAX_FILE_MIB = 10
MAX_IMAGE_PIXELS = 16_000_000
INVALID_IMAGE = "Не удалось прочитать изображение. Выберите исправный PNG."
UNSUPPORTED_IMAGE = "Поддерживаются только изображения PNG."
UPLOAD_TOO_LARGE = "Загрузите PNG размером до 10 МиБ и 16 мегапикселей."


def decode_preview(content: bytes) -> Image.Image:
    """Проверить формат и лимиты PNG и вернуть копию снимка для предпросмотра."""
    if len(content) > MAX_FILE_MIB * 1024**2:
        raise ValueError(UPLOAD_TOO_LARGE)
    if not content:
        raise ValueError("Файл пуст. Выберите другой PNG.")

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            pixels = image.width * image.height
            if image_format == "PNG" and pixels <= MAX_IMAGE_PIXELS:
                image.verify()
    except Image.DecompressionBombError:
        raise ValueError(UPLOAD_TOO_LARGE) from None
    except (OSError, SyntaxError, ValueError):
        raise ValueError(INVALID_IMAGE) from None

    if image_format != "PNG":
        raise ValueError(UNSUPPORTED_IMAGE)
    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError(UPLOAD_TOO_LARGE)

    # После verify() Pillow требует заново открыть PNG для чтения пикселей.
    try:
        with Image.open(BytesIO(content)) as image:
            return image.copy()
    except (OSError, SyntaxError, ValueError):
        raise ValueError(INVALID_IMAGE) from None
