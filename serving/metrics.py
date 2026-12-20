"""Метрики BUSI с отдельным реестром для каждого экземпляра FastAPI."""

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    Info,
    ProcessCollector,
)

from busi import CLASSES

PREDICT_PATH = "/api/v1/predict"
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40, 60)


class ServingMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        self.model = Info(
            "busi_model", "Loaded BUSI model version.", registry=self.registry
        )
        self.requests = Counter(
            "busi_http_requests",
            "Prediction requests by HTTP status and requested heatmap mode.",
            ("status_code", "include_heatmap"),
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "busi_http_request_duration_seconds",
            "Time to respond to a prediction request.",
            ("include_heatmap",),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        for mode in ("false", "true", "invalid"):
            self.request_duration.labels(mode)
            for status in (200, 400, 413, 415, 422, 500):
                self.requests.labels(status, mode)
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

    def observe_request(
        self, status_code: int, heatmap_mode: str, duration: float
    ) -> None:
        self.requests.labels(status_code, heatmap_mode).inc()
        self.request_duration.labels(heatmap_mode).observe(duration)
