from busi_core import CLASSES
from fastapi import Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    Info,
    ProcessCollector,
    generate_latest,
)

LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40, 60)


class ModelMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        if registry is None:
            ProcessCollector(registry=self.registry)
        self.model = Info(
            "busi_model", "Loaded BUSI model version.", registry=self.registry
        )
        self.inference_duration = Histogram(
            "busi_inference_duration_seconds",
            "Successful preprocessing and prediction time before heatmap rendering.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.heatmaps_available = Counter(
            "busi_heatmaps_available",
            "Prediction requests that produced a usable heatmap.",
            registry=self.registry,
        )
        self.predictions = Counter(
            "busi_predictions",
            "Predicted classes for requests without a heatmap.",
            ("predicted_class",),
            registry=self.registry,
        )
        for label in CLASSES:
            self.predictions.labels(label)
        self.prediction_score = Histogram(
            "busi_prediction_score",
            "Largest output score for requests without a heatmap.",
            buckets=(0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1),
            registry=self.registry,
        )
        self.input_size = Histogram(
            "busi_input_size_pixels",
            "Original dimensions of valid PNG uploads without a heatmap.",
            ("dimension",),
            buckets=(128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192),
            registry=self.registry,
        )


def metrics(request: Request) -> Response:
    """Вернуть метрики экземпляра API в формате Prometheus."""
    return Response(
        generate_latest(request.app.state.metrics.registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
