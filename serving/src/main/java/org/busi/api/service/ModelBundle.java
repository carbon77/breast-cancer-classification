package org.busi.api.service;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import org.busi.api.config.ModelProperties;
import tools.jackson.databind.json.JsonMapper;

/**
 * Проверенный комплект файлов для инференса.
 *
 * @param manifest манифест модели
 * @param model содержимое файла ONNX
 * @param heatmapPath путь к метаданным тепловой карты, если они доступны
 */
public record ModelBundle(Manifest manifest, byte[] model, Path heatmapPath) {
    public static final List<String> CLASSES = List.of("normal", "benign", "malignant");

    /**
     * Выбирает версию модели и задаёт пути к её манифесту и метаданным тепловой карты.
     *
     * @param version выбранная версия модели
     * @param manifestPath путь к манифесту относительно конфигурации
     * @param heatmapPath путь к метаданным тепловой карты относительно конфигурации
     */
    public record Configuration(
            @JsonProperty("model_version") String version,
            @JsonProperty("manifest_path") String manifestPath,
            @JsonProperty("heatmap_path") String heatmapPath) {}

    /**
     * Описывает артефакт модели, контрольную сумму и контракт инференса.
     *
     * @param schemaVersion версия схемы манифеста
     * @param model имя модели
     * @param version версия модели
     * @param path путь к файлу ONNX относительно манифеста
     * @param sha256 контрольная сумма файла ONNX
     * @param input имя входного тензора
     * @param output имя выходного тензора
     * @param preprocessing параметры подготовки снимка для модели
     */
    public record Manifest(
            @JsonProperty("schema_version") int schemaVersion,
            String model,
            @JsonProperty("model_version") String version,
            @JsonProperty("model_path") String path,
            @JsonProperty("model_sha256") String sha256,
            @JsonProperty("input_name") String input,
            @JsonProperty("output_name") String output,
            Preprocessing preprocessing) {}

    /**
     * Задаёт размер снимка, порядок каналов, нормализацию и порядок классов.
     *
     * @param size высота и ширина входного снимка
     * @param channels порядок цветовых каналов
     * @param interpolation метод интерполяции при масштабировании
     * @param mean средние значения каналов для нормализации
     * @param std стандартные отклонения каналов для нормализации
     * @param classes названия классов в порядке выходов модели
     */
    public record Preprocessing(
            List<Integer> size,
            String channels,
            String interpolation,
            float[] mean,
            float[] std,
            List<String> classes) {
        public void verify() {
            if (!"RGB".equals(channels)
                    || !"bilinear".equals(interpolation)
                    || !CLASSES.equals(classes)
                    || size == null
                    || size.size() != 2
                    || size.stream().anyMatch(side -> side == null || side < 1)
                    || mean == null
                    || mean.length != 3
                    || std == null
                    || std.length != 3) {
                throw new IllegalArgumentException("Invalid BUSI preprocessing");
            }
            for (int channel = 0; channel < 3; channel++) {
                if (!Float.isFinite(mean[channel]) || !Float.isFinite(std[channel]) || std[channel] <= 0) {
                    throw new IllegalArgumentException("Invalid BUSI normalization");
                }
            }
        }

        public int height() {
            return size.get(0);
        }

        public int width() {
            return size.get(1);
        }
    }

    public static ModelBundle read(JsonMapper mapper, ModelProperties properties) throws IOException {
        Path configPath = properties.configuration().toAbsolutePath();
        Configuration config = mapper.readValue(Files.readAllBytes(configPath), Configuration.class);
        Path manifestPath = resolve(configPath.getParent(), config.manifestPath());
        Manifest manifest = mapper.readValue(Files.readAllBytes(manifestPath), Manifest.class);
        if (manifest.schemaVersion() != 1
                || manifest.version() == null
                || !manifest.version().equals(config.version())) {
            throw new IllegalArgumentException("Incompatible BUSI model manifest");
        }
        if (properties.version() != null
                && !properties.version().isBlank()
                && !Objects.equals(properties.version(), manifest.version())) {
            throw new IllegalArgumentException("MODEL_VERSION does not match the model manifest");
        }
        manifest.preprocessing().verify();
        Path modelPath = properties.modelOverride();
        if (modelPath == null) {
            modelPath = resolve(manifestPath.getParent(), manifest.path());
        }
        byte[] model = verifiedBytes(modelPath, manifest.sha256());
        Path heatmapPath = config.heatmapPath() == null ? null : resolve(configPath.getParent(), config.heatmapPath());
        return new ModelBundle(manifest, model, heatmapPath);
    }

    public static Path resolve(Path directory, String entry) {
        if (entry == null || entry.isBlank() || entry.contains("\\") || entry.contains(":")) {
            throw new IllegalArgumentException("Model files must use relative paths");
        }
        Path relative = Path.of(entry);
        Path resolved = directory.resolve(relative).normalize();
        if (relative.isAbsolute()
                || !relative.normalize().equals(relative)
                || !resolved.startsWith(directory.normalize())) {
            throw new IllegalArgumentException("Model files must use relative paths");
        }
        return resolved;
    }

    public static byte[] verifiedBytes(Path path, String expected) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        try {
            String actual = HexFormat.of()
                    .formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
            if (!actual.equals(expected)) {
                throw new IllegalArgumentException("SHA-256 does not match the model manifest");
            }
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
        return bytes;
    }
}
