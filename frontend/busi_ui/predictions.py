"""Проверка результатов классификации и тепловых карт."""

from base64 import b64decode

from .images import INVALID_IMAGE, UNSUPPORTED_IMAGE, UPLOAD_TOO_LARGE, decode_preview


CLASS_LABELS = {
    "normal": "Норма",
    "benign": "Доброкачественный",
    "malignant": "Злокачественный",
}
HEATMAP_LABELS = {
    "grad-cam": "Grad-CAM",
    "attention-rollout": "Attention Rollout",
}
INVALID_RESPONSE = "Воркер вернул некорректный результат."
UPLOAD_ERRORS = {
    400: INVALID_IMAGE,
    413: UPLOAD_TOO_LARGE,
    415: UNSUPPORTED_IMAGE,
    422: "Воркер не принял файл. Загрузите снимок повторно.",
}


def parse_prediction(result: dict) -> tuple[str, dict[str, float], str]:
    """Вернуть проверенные класс, вероятности и версию модели из ответа воркера."""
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


def parse_heatmap(
    result: dict, *, predicted_class: str, model_version: str
) -> tuple[str, bytes]:
    """Вернуть метод и байты PNG-карты для указанных класса и версии модели."""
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
        raise ValueError("Воркер вернул некорректную тепловую карту.") from None
    return method, overlay
