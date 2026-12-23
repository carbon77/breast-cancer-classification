from fastapi import Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    ProcessCollector,
    generate_latest,
)

PREDICT_PATH = "/api/v1/predict"
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40, 60)


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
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

    def observe_request(
        self, status_code: int, heatmap_mode: str, duration: float
    ) -> None:
        self.requests.labels(status_code, heatmap_mode).inc()
        self.request_duration.labels(heatmap_mode).observe(duration)


def metrics(request: Request) -> Response:
    """Вернуть метрики экземпляра API в формате Prometheus."""
    return Response(
        generate_latest(request.app.state.metrics.registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
