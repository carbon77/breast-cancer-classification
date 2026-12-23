"""Интерфейс исследовательского прототипа BUSI."""

import streamlit as st
from busi_ui import broker_client, http_client
from busi_ui.history import history_page
from busi_ui.images import MAX_FILE_MIB, decode_preview
from busi_ui.results import clear_prediction, render_results


def prediction_page(page, title, infer):
    st.title(title)
    if page == "http":
        st.caption(
            "Этот пример передаёт PNG через POST /models/predict и получает результат от busi-api."
        )
    st.caption("Исследовательский прототип. Оценки модели без клинической калибровки.")

    upload_column, results_column = st.columns(2, gap="large")
    results_column.subheader("Результаты классификации")

    with upload_column:
        uploaded = st.file_uploader(
            "Загрузите снимок в формате PNG",
            type=["png"],
            max_upload_size=MAX_FILE_MIB,
            key=f"{page}.upload",
            on_change=clear_prediction,
            args=(page,),
        )
        if uploaded is None:
            clear_prediction(page)
            return

        content = uploaded.getvalue()
        try:
            preview = decode_preview(content)
        except ValueError as error:
            st.error(str(error))
            return
        preview_area = st.empty()
        with preview:
            preview_area.image(preview, caption="Исходный снимок", output_format="PNG")
        submitted = st.button("Классифицировать", type="primary")

    with results_column:
        render_results(
            content,
            submitted=submitted,
            preview_area=preview_area,
            page=page,
            infer=infer,
        )


def kafka_page():
    prediction_page(
        "kafka", "Классификация УЗИ молочной железы", broker_client.request_inference
    )


def api_page():
    prediction_page(
        "http", "Обработка УЗИ через busi-api", http_client.request_inference
    )


def main():
    st.set_page_config(page_title="Классификация УЗИ", layout="wide")
    active_model = http_client.get_active_model()
    if active_model is None:
        st.caption("Сведения об активной модели недоступны")
    else:
        name, version = active_model
        st.caption(f"Активная модель — {name} · {version}")
    st.navigation(
        [
            st.Page(kafka_page, title="Через Kafka", default=True),
            st.Page(api_page, title="Через busi-api", url_path="api-demo"),
            st.Page(history_page, title="История прогнозов", url_path="results"),
        ]
    ).run()


if __name__ == "__main__":
    main()
