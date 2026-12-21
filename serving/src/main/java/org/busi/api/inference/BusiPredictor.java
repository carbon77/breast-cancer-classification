package org.busi.api.inference;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import io.opentelemetry.api.trace.Span;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import org.busi.api.dto.ApiResponses;
import org.busi.api.observability.ApiTracing;
import org.busi.api.observability.ServingMetrics;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

/** Управляет прогретыми сессиями ONNX и выполняет инференс загруженных изображений на CPU. */
@Component
public final class BusiPredictor implements AutoCloseable {
    private static final Logger LOG = LoggerFactory.getLogger(BusiPredictor.class);
    private static final Set<String> HEATMAP_MODELS = Set.of("baseline", "resnet18", "vit_tiny");
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final ModelBundle.Manifest manifest;
    private final OrtSession session;
    private final HeatmapModel heatmap;
    private final ServingMetrics metrics;
    private final ApiTracing tracing;

    public BusiPredictor(JsonMapper mapper, ModelProperties properties, ServingMetrics metrics, ApiTracing tracing)
            throws IOException, OrtException {
        this.metrics = metrics;
        this.tracing = tracing;
        ModelBundle bundle = ModelBundle.read(mapper, properties);
        manifest = bundle.manifest();
        try (var options = new OrtSession.SessionOptions()) {
            // These small CPU models serve concurrent requests. Keep each session's thread pool bounded.
            options.setIntraOpNumThreads(2);
            session = environment.createSession(bundle.model(), options);
        }
        var blank = new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
        try (var tensor = inputTensor(preprocess(blank, manifest.preprocessing()))) {
            scores(logits(tensor));
            heatmap = warmHeatmap(mapper, bundle, tensor);
        } catch (OrtException | RuntimeException error) {
            try {
                session.close();
            } catch (OrtException cleanup) {
                error.addSuppressed(cleanup);
            }
            throw error;
        }
        metrics.modelLoaded(manifest.version(), ModelBundle.CLASSES);
    }

    private HeatmapModel warmHeatmap(JsonMapper mapper, ModelBundle bundle, OnnxTensor warmup) {
        if (manifest.model() == null || !HEATMAP_MODELS.contains(manifest.model())) {
            return null;
        }
        if (bundle.heatmapPath() == null) {
            LOG.warn("Heatmap graphs are missing for {}. Run make prepare-model for this release.", manifest.version());
            return null;
        }
        HeatmapModel candidate = null;
        try {
            candidate = HeatmapModel.load(mapper, environment, bundle);
            candidate.saliency(warmup, 0);
            return candidate;
        } catch (IOException | OrtException | RuntimeException error) {
            if (candidate != null) {
                try {
                    candidate.close();
                } catch (OrtException cleanup) {
                    error.addSuppressed(cleanup);
                }
            }
            LOG.warn("Could not load heatmap graph for {}", manifest.version(), error);
            return null;
        }
    }

    public ApiResponses.ModelInfo info() {
        return new ApiResponses.ModelInfo(manifest.model(), manifest.version(), ModelBundle.CLASSES, heatmap != null);
    }

    public ApiResponses.Prediction predict(BufferedImage image, boolean includeHeatmap) throws OrtException {
        long start = System.nanoTime();
        float[] input = tracing.step(
                "model.preprocess", "preprocessing_failed", () -> preprocess(image, manifest.preprocessing()));
        try (var tensor = inputTensor(input)) {
            float[][] logits = tracing.step("model.inference", "inference_failed", () -> logits(tensor));
            Scores prediction = tracing.step("model.postprocess", "postprocessing_failed", () -> scores(logits));
            metrics.observeInference((System.nanoTime() - start) / 1e9);
            ApiResponses.Heatmap overlay = null;
            if (includeHeatmap) {
                overlay = heatmap(image, tensor, prediction.index());
                Span.current().setAttribute("busi.heatmap.available", overlay.available());
                if (overlay.available()) {
                    metrics.observeHeatmap();
                }
            } else {
                metrics.observePrediction(
                        prediction.label(), prediction.probabilities().get(prediction.label()));
            }
            return new ApiResponses.Prediction(
                    prediction.label(), prediction.probabilities(), manifest.version(), overlay);
        }
    }

    private ApiResponses.Heatmap heatmap(BufferedImage image, OnnxTensor tensor, int classIndex) {
        try {
            return tracing.step("model.heatmap", "heatmap_generation_failed", () -> {
                ApiResponses.Heatmap overlay = heatmap == null
                        ? ApiResponses.Heatmap.unavailable()
                        : heatmap.overlay(image, tensor, classIndex);
                Span.current().setAttribute("busi.heatmap.available", overlay.available());
                return overlay;
            });
        } catch (Exception error) {
            LOG.warn("Could not render heatmap for {}", manifest.version(), error);
            return ApiResponses.Heatmap.unavailable();
        }
    }

    public static float[] preprocess(BufferedImage image, ModelBundle.Preprocessing config) {
        int[] pixels = ImagePixels.bilinear(
                ImagePixels.rgb(image), image.getWidth(), image.getHeight(), config.width(), config.height());
        float[] tensor = new float[Math.multiplyExact(3, pixels.length)];
        for (int channel = 0; channel < 3; channel++) {
            int offset = channel * pixels.length;
            int shift = (2 - channel) * 8;
            for (int i = 0; i < pixels.length; i++) {
                float value = ((pixels[i] >>> shift) & 255) / 255f;
                tensor[offset + i] = (value - config.mean()[channel]) / config.std()[channel];
            }
        }
        return tensor;
    }

    private OnnxTensor inputTensor(float[] input) throws OrtException {
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), new long[] {
            1, 3, manifest.preprocessing().height(), manifest.preprocessing().width()
        });
    }

    private float[][] logits(OnnxTensor tensor) throws OrtException {
        try (var result = session.run(Map.of(manifest.input(), tensor), Set.of(manifest.output()))) {
            return (float[][]) result.get(manifest.output()).orElseThrow().getValue();
        }
    }

    /**
     * Хранит выбранный класс и нормализованные вероятности в порядке классов модели.
     *
     * @param index индекс выбранного класса
     * @param label название выбранного класса
     * @param probabilities вероятности по классам
     */
    public record Scores(int index, String label, Map<String, Double> probabilities) {}

    public static Scores scores(float[][] logits) {
        var classes = ModelBundle.CLASSES;
        if (logits.length != 1 || logits[0].length != classes.size()) {
            throw new IllegalArgumentException("Expected one finite logit per BUSI class");
        }
        int best = 0;
        for (int i = 0; i < classes.size(); i++) {
            if (!Float.isFinite(logits[0][i])) {
                throw new IllegalArgumentException("Expected one finite logit per BUSI class");
            }
            if (logits[0][i] > logits[0][best]) {
                best = i;
            }
        }
        double[] scores = new double[classes.size()];
        double max = logits[0][best];
        for (int i = 0; i < scores.length; i++) {
            scores[i] = Math.exp(logits[0][i] - max);
        }
        double sum = Arrays.stream(scores).sum();
        Map<String, Double> probabilities = new LinkedHashMap<>();
        for (int i = 0; i < scores.length; i++) {
            probabilities.put(classes.get(i), scores[i] / sum);
        }
        return new Scores(best, classes.get(best), Collections.unmodifiableMap(probabilities));
    }

    @Override
    public void close() throws OrtException {
        try (session;
                heatmap) {
            // Both sessions are released even if closing one fails.
        }
    }
}
