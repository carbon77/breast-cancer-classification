"""Классификация снимка и отображение результата в Streamlit."""

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from .api_client import (
    CLASS_LABELS,
    HEATMAP_LABELS,
    request_heatmap,
    request_prediction,
)


def clear_prediction() -> None:
    """Удалить из сессии результат классификации, карту и её переключатель."""
    for key in ("prediction", "heatmap", "show_heatmap"):
        st.session_state.pop(key, None)


def render_results(
    content: bytes, filename: str, *, submitted: bool, preview_area: DeltaGenerator
) -> None:
    """Запросить классификацию по кнопке и показать сохранённый результат."""
    if submitted:
        clear_prediction()
        try:
            with st.spinner("Модель обрабатывает снимок…"):
                st.session_state.prediction = request_prediction(content, filename)
        except ValueError as error:
            st.error(str(error))

    prediction = st.session_state.get("prediction")
    if not prediction:
        return

    predicted_class, probabilities, model_version = prediction
    st.markdown(f"Класс модели — **{CLASS_LABELS[predicted_class]}**")
    for label, title in CLASS_LABELS.items():
        st.metric(title, f"{probabilities[label]:.1%}")
    st.text(f"Версия модели — {model_version}")

    # Строим карту по переключателю, чтобы сразу показать результат классификации.
    if st.toggle("Показать тепловую карту", key="show_heatmap"):
        render_heatmap(content, filename, predicted_class, model_version, preview_area)


def render_heatmap(
    content: bytes,
    filename: str,
    predicted_class: str,
    model_version: str,
    preview_area: DeltaGenerator,
) -> None:
    """Загрузить карту при первом показе и подставить её вместо предпросмотра."""
    try:
        if "heatmap" not in st.session_state:
            with st.spinner("Строим тепловую карту…"):
                st.session_state.heatmap = request_heatmap(
                    content,
                    filename,
                    predicted_class=predicted_class,
                    model_version=model_version,
                )
    except ValueError as error:
        st.warning(str(error))
        return

    method, overlay = st.session_state.heatmap
    if method == "grad-cam":
        target = CLASS_LABELS[predicted_class]
        description = "Цвет показывает области, поддерживающие оценку этого класса."
    else:
        target = "внимание токена CLS"
        description = "Цвет показывает распределение внимания по участкам снимка."
    preview_area.image(
        overlay,
        caption=f"{HEATMAP_LABELS[method]} · {target}",
        output_format="PNG",
    )
    st.caption(f"{description} Границы образования оценивают отдельно.")
