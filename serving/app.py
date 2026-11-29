"""HTTP API для инференса модели BUSI на CPU."""

from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from serving.inference import BusiPredictor
from serving.prepare_model import DEFAULT_CONFIG_PATH

Probability = Annotated[float, Field(ge=0, le=1)]


class ClassProbabilities(BaseModel):
    normal: Probability
    benign: Probability
    malignant: Probability


class PredictionResponse(BaseModel):
    predicted_class: Literal["normal", "benign", "malignant"]
    probabilities: ClassProbabilities
    model_version: str


class ImageErrorResponse(BaseModel):
    detail: str


def create_app(config_path: Path | str = DEFAULT_CONFIG_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, BusiPredictor]]:
        yield {"predictor": BusiPredictor(config_path)}

    app = FastAPI(title="BUSI Inference API", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/api/v1/predict",
        response_model=PredictionResponse,
        responses={
            400: {"model": ImageErrorResponse, "description": "Повреждённый файл"},
            415: {"model": ImageErrorResponse, "description": "Формат кроме PNG"},
        },
    )
    def predict(
        request: Request, file: Annotated[UploadFile, File(description="Снимок PNG")]
    ) -> dict:
        with ExitStack() as stack:
            try:
                image = stack.enter_context(Image.open(file.file))
                if image.format != "PNG":
                    raise HTTPException(
                        status_code=415, detail="Поддерживаются только изображения PNG."
                    )
                image.verify()
                image = stack.enter_context(Image.open(file.file))
                image.load()
            except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
                raise HTTPException(
                    status_code=400, detail="Не удалось прочитать изображение."
                ) from None

            return request.state.predictor.predict(image)

    return app


app = create_app()
