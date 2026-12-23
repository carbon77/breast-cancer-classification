from contextlib import ExitStack

from busi_core import telemetry
from fastapi import UploadFile
from opentelemetry import trace

from busi_worker.metrics import ModelMetrics
from busi_worker.remote import PredictionResult, TritonPredictor
from busi_worker.uploads import open_uploaded_png


def classify(
    file: UploadFile,
    include_heatmap: bool,
    predictor: TritonPredictor,
    metrics: ModelMetrics,
) -> PredictionResult:
    with ExitStack() as stack:
        with telemetry.model_span("png.decode", "invalid_upload"):
            image = stack.enter_context(open_uploaded_png(file))
        if not include_heatmap:
            metrics.input_size.labels("width").observe(image.width)
            metrics.input_size.labels("height").observe(image.height)
        result = predictor.predict(
            image,
            include_heatmap=include_heatmap,
            observe_inference=metrics.inference_duration.observe,
        )
    if include_heatmap:
        available = result["heatmap"]["available"]
        trace.get_current_span().set_attribute("busi.heatmap.available", available)
        if available:
            metrics.heatmaps_available.inc()
    else:
        metrics.predictions.labels(result["predicted_class"]).inc()
        metrics.prediction_score.observe(max(result["probabilities"].values()))
    return result
