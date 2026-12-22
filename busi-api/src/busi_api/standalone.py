"""Сборка HTTP API и загрузка модели на старте приложения."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from busi_worker.inference import BusiPredictor
from busi_worker.metrics import ModelMetrics
from busi_worker.prepare_model import DEFAULT_CONFIG_PATH
from fastapi import FastAPI

from busi.image_limits import MAX_FILE_BYTES as MAX_FILE_BYTES
from busi.image_limits import MAX_REQUEST_BYTES as MAX_REQUEST_BYTES
from busi.image_limits import UPLOAD_TOO_LARGE as UPLOAD_TOO_LARGE
from busi_api.metrics import ApiMetrics
from busi_api.middleware import internal_server_error, log_request
from busi_api.standalone_routes import router


def create_app(config_path: Path | str | None = None) -> FastAPI:
    """Собрать FastAPI с маршрутизацией и загрузкой модели на старте."""
    metrics = ApiMetrics()
    model_metrics = ModelMetrics(metrics.registry)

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
        model_metrics.model.info({"model_version": predictor.model_version})
        yield {"predictor": predictor}

    app = FastAPI(
        title="BUSI Inference API",
        version="1.0.0",
        description="Классификация УЗИ-изображений на CPU. API исследовательского прототипа.",
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.model_metrics = model_metrics
    app.middleware("http")(log_request)
    app.add_exception_handler(500, internal_server_error)
    app.include_router(router)
    return app


app = create_app()
