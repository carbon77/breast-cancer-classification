package org.busi.api.observability;

import io.prometheus.metrics.core.metrics.Counter;
import io.prometheus.metrics.core.metrics.Histogram;
import io.prometheus.metrics.core.metrics.Info;
import io.prometheus.metrics.expositionformats.PrometheusTextFormatWriter;
import io.prometheus.metrics.instrumentation.jvm.JvmMetrics;
import io.prometheus.metrics.model.registry.PrometheusRegistry;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.List;
import org.springframework.stereotype.Component;

/** Собирает метрики запросов, модели и предсказаний для Prometheus. */
@Component
public final class ServingMetrics {
    private static final double[] LATENCY = {0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40, 60};
    private static final double[] SCORES = {0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1};
    private static final double[] DIMENSIONS = {128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192};
    private final PrometheusRegistry registry = new PrometheusRegistry();
    private final PrometheusTextFormatWriter writer = new PrometheusTextFormatWriter(false);
    private final Info model = Info.builder()
            .name("busi_model")
            .help("Loaded BUSI model version.")
            .labelNames("model_version")
            .register(registry);
    private final Counter requests = Counter.builder()
            .name("busi_http_requests_total")
            .help("Prediction requests by HTTP status and requested heatmap mode.")
            .labelNames("status_code", "include_heatmap")
            .register(registry);
    private final Histogram requestDuration = histogram(
            "busi_http_request_duration_seconds",
            "Time to respond to a prediction request.",
            LATENCY,
            "include_heatmap");
    private final Histogram inference = histogram(
            "busi_inference_duration_seconds",
            "Successful preprocessing and prediction time before heatmap rendering.",
            LATENCY);
    private final Counter heatmaps = Counter.builder()
            .name("busi_heatmaps_available_total")
            .help("Prediction requests that produced a usable heatmap.")
            .register(registry);
    private final Counter predictions = Counter.builder()
            .name("busi_predictions_total")
            .help("Predicted classes for requests without a heatmap.")
            .labelNames("predicted_class")
            .register(registry);
    private final Histogram scores =
            histogram("busi_prediction_score", "Largest output score for requests without a heatmap.", SCORES);
    private final Histogram imageSize = histogram(
            "busi_input_size_pixels",
            "Original dimensions of valid PNG uploads without a heatmap.",
            DIMENSIONS,
            "dimension");

    public ServingMetrics() {
        JvmMetrics.builder().register(registry);
        for (String mode : new String[] {"false", "true", "invalid"}) {
            requestDuration.initLabelValues(mode);
            for (String status : new String[] {"200", "400", "413", "415", "422", "500"}) {
                requests.initLabelValues(status, mode);
            }
        }
    }

    private Histogram histogram(String name, String help, double[] buckets, String... labels) {
        return Histogram.builder()
                .name(name)
                .help(help)
                .labelNames(labels)
                .classicOnly()
                .classicUpperBounds(buckets)
                .register(registry);
    }

    public void modelLoaded(String version, List<String> classes) {
        model.addLabelValues(version);
        classes.forEach(predictions::initLabelValues);
    }

    public void observeRequest(int status, String mode, double seconds) {
        requests.labelValues(Integer.toString(status), mode).inc();
        requestDuration.labelValues(mode).observe(seconds);
    }

    public void observeImage(int width, int height) {
        imageSize.labelValues("width").observe(width);
        imageSize.labelValues("height").observe(height);
    }

    public void observeInference(double seconds) {
        inference.observe(seconds);
    }

    public void observePrediction(String label, double score) {
        predictions.labelValues(label).inc();
        scores.observe(score);
    }

    public void observeHeatmap() {
        heatmaps.inc();
    }

    public byte[] scrape() throws IOException {
        var buffer = new ByteArrayOutputStream();
        writer.write(buffer, registry.scrape());
        return buffer.toByteArray();
    }
}
