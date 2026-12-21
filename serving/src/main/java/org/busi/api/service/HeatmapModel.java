package org.busi.api.service;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import javax.imageio.ImageIO;
import lombok.AccessLevel;
import lombok.RequiredArgsConstructor;
import org.busi.api.dto.HeatmapResponse;
import tools.jackson.databind.json.JsonMapper;

/** Строит PNG-наложение методом Grad-CAM или Attention Rollout с помощью вспомогательной сессии ONNX. */
@RequiredArgsConstructor(access = AccessLevel.PRIVATE)
public final class HeatmapModel implements AutoCloseable {
    private static final int MAX_OVERLAY_SIDE = 1024;
    private static final int VIT_HEADS = 3;
    private static final int VIT_LAYERS = 12;

    /**
     * Связывает вспомогательный граф с исходной моделью и описывает его выходы.
     *
     * @param schemaVersion версия схемы метаданных
     * @param sourceSha256 контрольная сумма исходной модели
     * @param modelSha256 контрольная сумма вспомогательного графа
     * @param modelPath путь к вспомогательному графу относительно метаданных
     * @param method метод построения тепловой карты
     * @param outputs имена выходов вспомогательного графа
     * @param classWeights веса классов для Grad-CAM
     * @param patchGrid число строк и столбцов сетки патчей для Attention Rollout
     */
    public record Metadata(
            @JsonProperty("schema_version") int schemaVersion,
            @JsonProperty("source_sha256") String sourceSha256,
            @JsonProperty("model_sha256") String modelSha256,
            @JsonProperty("model_path") String modelPath,
            String method,
            List<String> outputs,
            @JsonProperty("class_weights") float[][] classWeights,
            @JsonProperty("patch_grid") List<Integer> patchGrid) {}

    private final Metadata metadata;
    private final OrtSession session;
    private final String input;

    public static HeatmapModel load(JsonMapper mapper, OrtEnvironment environment, ModelBundle bundle)
            throws IOException, OrtException {
        Path metadataPath = bundle.heatmapPath();
        Metadata metadata = mapper.readValue(Files.readAllBytes(metadataPath), Metadata.class);
        var manifest = bundle.manifest();
        if (metadata.schemaVersion() != 1 || !manifest.sha256().equals(metadata.sourceSha256())) {
            throw new IllegalArgumentException("Invalid BUSI heatmap metadata");
        }
        switch (metadata.method()) {
            case "grad-cam" -> {
                if (!List.of("baseline", "resnet18").contains(manifest.model())
                        || metadata.outputs().size() != 1
                        || metadata.classWeights().length != ModelBundle.CLASSES.size()) {
                    throw new IllegalArgumentException("Invalid Grad-CAM metadata");
                }
            }
            case "attention-rollout" -> {
                if (!"vit_tiny".equals(manifest.model())
                        || metadata.outputs().size() != VIT_LAYERS
                        || metadata.patchGrid().size() != 2
                        || metadata.patchGrid().stream().anyMatch(side -> side == null || side < 1)) {
                    throw new IllegalArgumentException("Invalid attention rollout metadata");
                }
            }
            default -> throw new IllegalArgumentException("Unknown heatmap method");
        }
        Path model = ModelBundle.resolve(metadataPath.getParent(), metadata.modelPath());
        byte[] bytes = ModelBundle.verifiedBytes(model, metadata.modelSha256());
        try (var options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(2);
            return new HeatmapModel(metadata, environment.createSession(bytes, options), manifest.input());
        }
    }

    public HeatmapResponse overlay(BufferedImage image, OnnxTensor tensor, int classIndex)
            throws OrtException, IOException {
        float[][] importance = saliency(tensor, classIndex);
        return new HeatmapResponse(true, metadata.method(), "png", renderOverlay(image, importance));
    }

    public float[][] saliency(OnnxTensor tensor, int classIndex) throws OrtException {
        try (var results = session.run(Map.of(input, tensor))) {
            if ("grad-cam".equals(metadata.method())) {
                float[][][][] features = output(results, metadata.outputs().getFirst());
                return gradCam(features[0], metadata.classWeights()[classIndex]);
            }
            return rollout(
                    results,
                    metadata.outputs(),
                    metadata.patchGrid().get(0),
                    metadata.patchGrid().get(1));
        }
    }

    private static float[][][][] output(OrtSession.Result results, String name) throws OrtException {
        return (float[][][][]) results.get(name).orElseThrow().getValue();
    }

    public static float[][] gradCam(float[][][] features, float[] weights) {
        int height = features[0].length;
        int width = features[0][0].length;
        if (weights.length != features.length) {
            throw new IllegalArgumentException("Grad-CAM channel count does not match model weights");
        }
        float[][] importance = new float[height][width];
        for (int channel = 0; channel < weights.length; channel++) {
            float gradient = weights[channel] / (height * width);
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    importance[y][x] += features[channel][y][x] * gradient;
                }
            }
        }
        for (float[] row : importance) {
            for (int x = 0; x < row.length; x++) {
                row[x] = Math.max(0, row[x]);
            }
        }
        return importance;
    }

    private static float[][] rollout(OrtSession.Result results, List<String> outputs, int rows, int columns)
            throws OrtException {
        int tokens = Math.addExact(1, Math.multiplyExact(rows, columns));
        float[] cls = new float[tokens];
        cls[0] = 1;
        // Only the CLS row is needed. Multiply it by each attention matrix in reverse layer order.
        for (String layer : outputs.reversed()) {
            float[][][] attention = output(results, layer)[0];
            if (attention.length != VIT_HEADS || attention[0].length != tokens) {
                throw new IllegalArgumentException("Invalid ViT attention shape");
            }
            float[] next = new float[tokens];
            float[] combined = new float[tokens];
            for (int row = 0; row < tokens; row++) {
                float sum = 0;
                for (int column = 0; column < tokens; column++) {
                    float average = (attention[0][row][column] + attention[1][row][column] + attention[2][row][column])
                            / VIT_HEADS;
                    combined[column] = average + (row == column ? 1 : 0);
                    sum += combined[column];
                }
                for (int column = 0; column < tokens; column++) {
                    next[column] += cls[row] * (combined[column] / sum);
                }
            }
            cls = next;
        }
        float[][] importance = new float[rows][];
        for (int row = 0; row < rows; row++) {
            importance[row] = Arrays.copyOfRange(cls, 1 + row * columns, 1 + (row + 1) * columns);
        }
        return importance;
    }

    public static String renderOverlay(BufferedImage image, float[][] importance) throws IOException {
        float peak = 0;
        for (float[] row : importance) {
            for (float value : row) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("Non-finite heatmap value");
                }
                peak = Math.max(peak, value);
            }
        }
        int maskHeight = importance.length;
        int maskWidth = importance[0].length;
        int[] opacity = new int[maskHeight * maskWidth];
        if (peak > 1e-6) {
            float scale = 153 / peak;
            for (int y = 0; y < maskHeight; y++) {
                for (int x = 0; x < maskWidth; x++) {
                    opacity[y * maskWidth + x] = (int) Math.rint(importance[y][x] * scale) * 0x010101;
                }
            }
        }

        int width = image.getWidth();
        int height = image.getHeight();
        int previewWidth = width;
        int previewHeight = height;
        double aspect = (double) width / height;
        if (height > MAX_OVERLAY_SIDE && height >= width) {
            previewHeight = MAX_OVERLAY_SIDE;
            previewWidth = Math.max(1, (int) Math.ceil(previewHeight * aspect - 0.5));
        } else if (width > MAX_OVERLAY_SIDE) {
            previewWidth = MAX_OVERLAY_SIDE;
            double exact = previewWidth / aspect;
            int lower = Math.max(1, (int) exact);
            int upper = (int) Math.ceil(exact);
            previewHeight =
                    Math.abs(aspect - (double) previewWidth / lower) <= Math.abs(aspect - (double) previewWidth / upper)
                            ? lower
                            : upper;
        }
        BufferedImage overlay = resizePreview(image, previewWidth, previewHeight);
        int[] preview = rgbBuffer(overlay);
        int[] mask = ImagePixels.bilinear(opacity, maskWidth, maskHeight, previewWidth, previewHeight);
        for (int i = 0; i < preview.length; i++) {
            int alpha = mask[i] & 255;
            int rgb = preview[i];
            preview[i] = (blend((rgb >>> 16) & 255, 255, alpha) << 16)
                    | (blend((rgb >>> 8) & 255, 109, alpha) << 8)
                    | blend(rgb & 255, 0, alpha);
        }
        var png = new ByteArrayOutputStream();
        ImageIO.write(overlay, "png", png);
        return Base64.getEncoder().encodeToString(png.toByteArray());
    }

    private static BufferedImage resizePreview(BufferedImage image, int targetWidth, int targetHeight) {
        var preview = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_RGB);
        ImagePixels.rgb(image, rgbBuffer(preview));
        // Downscale in stages to limit aliasing on large reductions.
        while (preview.getWidth() > targetWidth || preview.getHeight() > targetHeight) {
            int width = Math.max(targetWidth, Math.ceilDiv(preview.getWidth(), 2));
            int height = Math.max(targetHeight, Math.ceilDiv(preview.getHeight(), 2));
            var resized = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
            var graphics = resized.createGraphics();
            try {
                graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
                graphics.drawImage(preview, 0, 0, width, height, null);
            } finally {
                graphics.dispose();
            }
            preview = resized;
        }
        return preview;
    }

    private static int[] rgbBuffer(BufferedImage image) {
        return ((DataBufferInt) image.getRaster().getDataBuffer()).getData();
    }

    private static int blend(int background, int foreground, int opacity) {
        return (foreground * opacity + background * (255 - opacity) + 127) / 255;
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
