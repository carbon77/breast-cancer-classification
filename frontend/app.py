"""Интерфейс исследовательского прототипа BUSI."""

import streamlit as st

from busi_ui.images import MAX_FILE_MIB, decode_preview
from busi_ui.results import clear_prediction, render_results


def main() -> None:
    """Собрать страницу загрузки снимка и показа результата классификации."""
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
        preview_area = st.empty()
        with preview:
            preview_area.image(preview, caption="Исходный снимок", output_format="PNG")
        submitted = st.button("Классифицировать", type="primary")

    with results_column:
        render_results(
            content, uploaded.name, submitted=submitted, preview_area=preview_area
        )


if __name__ == "__main__":
    main()
