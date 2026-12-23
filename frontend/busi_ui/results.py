"""Классификация снимка и отображение результата в Streamlit."""

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from .predictions import CLASS_LABELS, HEATMAP_LABELS, parse_heatmap, parse_prediction


def clear_prediction(page: str) -> None:
    for key in ("prediction", "heatmap", "show_heatmap"):
        st.session_state.pop(f"{page}.{key}", None)


def render_results(content, *, submitted, preview_area, page, infer) -> None:
    if submitted:
        clear_prediction(page)
        try:
            with st.spinner("Снимок в обработке…"):
                st.session_state[f"{page}.prediction"] = parse_prediction(
                    infer(content)
                )
        except ValueError as error:
            st.error(str(error))

    prediction = st.session_state.get(f"{page}.prediction")
    if not prediction:
        return

    predicted_class, probabilities, model_version = prediction
    show_prediction(predicted_class, probabilities, model_version)

    # Строим карту по переключателю, чтобы сразу показать результат классификации.
    if st.toggle("Показать тепловую карту", key=f"{page}.show_heatmap"):
        render_heatmap(
            content, predicted_class, model_version, preview_area, page, infer
        )


def show_prediction(
    predicted_class: str, probabilities: dict[str, float], model_version: str
) -> None:
    st.markdown(f"Класс модели — **{CLASS_LABELS[predicted_class]}**")
    for label, title in CLASS_LABELS.items():
        st.metric(title, f"{probabilities[label]:.1%}")
    st.text(f"Версия модели — {model_version}")


def render_heatmap(
    content: bytes,
    predicted_class: str,
    model_version: str,
    preview_area: DeltaGenerator,
    page: str,
    infer,
) -> None:
    """Загрузить карту при первом показе и подставить её вместо предпросмотра."""
    try:
        if f"{page}.heatmap" not in st.session_state:
            with st.spinner("Строим тепловую карту…"):
                st.session_state[f"{page}.heatmap"] = parse_heatmap(
                    infer(content, include_heatmap=True),
                    predicted_class=predicted_class,
                    model_version=model_version,
                )
    except ValueError as error:
        st.warning(str(error))
        return

    method, overlay = st.session_state[f"{page}.heatmap"]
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
