"""Сборка HTTP API и загрузка модели на старте приложения."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from serving.inference import BusiPredictor
from serving.middleware import log_request
from serving.prepare_model import DEFAULT_CONFIG_PATH
from serving.routes import router
from serving.uploads import MAX_FILE_BYTES as MAX_FILE_BYTES
from serving.uploads import MAX_REQUEST_BYTES as MAX_REQUEST_BYTES
from serving.uploads import UPLOAD_TOO_LARGE as UPLOAD_TOO_LARGE


def create_app(config_path: Path | str | None = None) -> FastAPI:
    """Собрать FastAPI с маршрутизацией и загрузкой модели на старте."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, BusiPredictor]]:
        """Загрузить один предиктор и передать его в состояние запросов."""
        path = config_path
        if path is None:
            path = os.environ.get("MODEL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
        predictor = BusiPredictor(
            path,
            model_path=os.environ.get("MODEL_PATH") or None,
            expected_version=os.environ.get("MODEL_VERSION") or None,
        )
        yield {"predictor": predictor}

    app = FastAPI(
        title="BUSI Inference API",
        version="1.0.0",
        description="Классификация УЗИ-изображений на CPU. API исследовательского прототипа.",
        lifespan=lifespan,
    )
    app.middleware("http")(log_request)
    app.include_router(router)
    return app


app = create_app()
