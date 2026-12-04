"""Интерфейс исследовательского прототипа BUSI."""

import os
from io import BytesIO

import httpx
import streamlit as st
from PIL import Image

MAX_FILE_MIB = 10
MAX_IMAGE_PIXELS = 16_000_000
DEFAULT_API_URL = "http://127.0.0.1:8000"
CLASS_LABELS = {
    "normal": "Норма",
    "benign": "Доброкачественный",
    "malignant": "Злокачественный",
}
INVALID_IMAGE = "Не удалось прочитать изображение. Выберите исправный PNG."
UNSUPPORTED_IMAGE = "Поддерживаются только изображения PNG."
UPLOAD_TOO_LARGE = "Загрузите PNG размером до 10 МиБ и 16 мегапикселей."
INVALID_RESPONSE = "API вернул некорректный результат."
UPLOAD_ERRORS = {
    400: INVALID_IMAGE,
    413: UPLOAD_TOO_LARGE,
    415: UNSUPPORTED_IMAGE,
    422: "API не принял файл. Загрузите снимок повторно.",
}


def decode_preview(content: bytes) -> Image.Image:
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

    try:
        with Image.open(BytesIO(content)) as image:
            return image.copy()
    except (OSError, SyntaxError, ValueError):
        raise ValueError(INVALID_IMAGE) from None


def request_prediction(
    content: bytes, filename: str
) -> tuple[str, dict[str, float], str]:
    api_url = os.environ.get("BUSI_API_URL", "").strip() or DEFAULT_API_URL
    prediction_url = f"{api_url.rstrip('/')}/api/v1/predict"
    try:
        response = httpx.post(
            prediction_url,
            files={"file": (filename, content, "image/png")},
            timeout=10,
        )
    except httpx.TimeoutException:
        raise ValueError("API не ответил вовремя. Повторите попытку.") from None
    except (httpx.RequestError, httpx.InvalidURL):
        raise ValueError(
            "Не удалось подключиться к API. Проверьте, что он запущен."
        ) from None

    if response.status_code != 200:
        raise ValueError(
            UPLOAD_ERRORS.get(
                response.status_code,
                f"Ошибка API (HTTP {response.status_code}). Повторите попытку.",
            )
        )

    try:
        result = response.json()
    except ValueError:
        raise ValueError(INVALID_RESPONSE) from None

    if not isinstance(result, dict):
        raise ValueError(INVALID_RESPONSE)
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


def clear_prediction() -> None:
    st.session_state.pop("prediction", None)


def main() -> None:
    st.set_page_config(page_title="Классификация УЗИ", layout="wide")
    st.title("Классификация УЗИ молочной железы")
    st.caption("Исследовательский прототип. Оценки модели без клинической калибровки.")

    upload_column, results_column = st.columns(2, gap="large")
    results_column.subheader("Результаты классификации")

    with upload_column:
        uploaded = st.file_uploader(
            "Загрузите снимок в формате PNG",
            type=["png"],
            max_upload_size=MAX_FILE_MIB,
            on_change=clear_prediction,
        )
        if uploaded is None:
            return

        content = uploaded.getvalue()
        try:
            preview = decode_preview(content)
        except ValueError as error:
            st.error(str(error))
            return
        with preview:
            st.image(preview, caption="Исходный снимок", output_format="PNG")
        submitted = st.button("Классифицировать", type="primary")

    with results_column:
        if submitted:
            clear_prediction()
            try:
                with st.spinner("Модель обрабатывает снимок…"):
                    st.session_state.prediction = request_prediction(
                        content, uploaded.name
                    )
            except ValueError as error:
                st.error(str(error))

        if prediction := st.session_state.get("prediction"):
            predicted_class, probabilities, model_version = prediction
            st.markdown(f"Класс модели — **{CLASS_LABELS[predicted_class]}**")
            for label, title in CLASS_LABELS.items():
                st.metric(title, f"{probabilities[label]:.1%}")
            st.text(f"Версия модели — {model_version}")


if __name__ == "__main__":
    main()
