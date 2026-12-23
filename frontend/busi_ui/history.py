"""Просмотр сохранённых прогнозов в Streamlit."""

import streamlit as st
from busi_core.kafka.topics import API_REPLIES, UI_REPLIES

from . import http_client
from .predictions import CLASS_LABELS, HEATMAP_LABELS, parse_heatmap, parse_prediction
from .results import show_prediction


def history_page() -> None:
    st.title("История прогнозов")
    sender = st.selectbox(
        "Отправитель",
        [API_REPLIES, UI_REPLIES],
        accept_new_options=True,
        key="history.sender",
        help="Выберите или введите имя Kafka-топика ответов.",
    )
    if st.session_state.get("history.active_sender") != sender:
        st.session_state["history.active_sender"] = sender
        st.session_state["history.cursors"] = [None]
    cursors = st.session_state["history.cursors"]
    if st.button("Обновить историю"):
        cursors[:] = [None]

    try:
        with st.spinner("Загружаем историю…"):
            page = http_client.get_history(sender, cursors[-1])
    except ValueError as error:
        st.error(str(error))
        return

    items = page["items"]
    if items:
        st.dataframe(
            [
                {
                    "Завершено (UTC)": item["finished_at"],
                    "ID задания": item["job_id"],
                    "Модель": item.get("model_version") or "—",
                    "Класс": CLASS_LABELS.get(item["predicted_class"], "—"),
                    "Уверенность": (
                        f"{item['confidence']:.1%}"
                        if item["confidence"] is not None
                        else "—"
                    ),
                    "Ошибка": item["error"]
                    or (f"HTTP {item['status']}" if item["status"] != 200 else "—"),
                }
                for item in items
            ],
            hide_index=True,
        )
    else:
        st.info("На этой странице нет завершённых заданий.")

    previous, following = st.columns(2)
    if previous.button("Предыдущая страница", disabled=len(cursors) == 1):
        cursors.pop()
        st.rerun()
    if following.button("Следующая страница", disabled=page["next_cursor"] is None):
        cursors.append(page["next_cursor"])
        st.rerun()

    if items:
        jobs = {item["job_id"]: item for item in items}
        job_id = st.selectbox("Открыть результат по ID задания", jobs, index=None)
        if job_id is not None:
            show_saved_result(sender, jobs[job_id])


def show_saved_result(sender: str, item: dict) -> None:
    st.subheader("Результат задания")
    if item["status"] != 200:
        st.error(item["error"] or f"HTTP {item['status']}")
        return
    try:
        with st.spinner("Загружаем результат…"):
            payload = http_client.get_saved_prediction(sender, item["job_id"])
        predicted_class, probabilities, model_version = parse_prediction(payload)
        show_prediction(predicted_class, probabilities, model_version)
        heatmap = payload.get("heatmap")
        if isinstance(heatmap, dict) and heatmap.get("available") is True:
            method, overlay = parse_heatmap(
                payload, predicted_class=predicted_class, model_version=model_version
            )
            st.image(overlay, caption=HEATMAP_LABELS[method], output_format="PNG")
    except ValueError as error:
        st.error(str(error))
