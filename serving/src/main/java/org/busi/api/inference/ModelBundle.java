package org.busi.api.inference;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import tools.jackson.databind.json.JsonMapper;

/** A verified ONNX model, its manifest, and the optional path to heatmap metadata. */
record ModelBundle(Manifest manifest, byte[] model, Path heatmapPath) {
    static final List<String> CLASSES = List.of("normal", "benign", "malignant");

    /** Selects a version and locates its manifest and heatmap metadata within the installation. */
    record Configuration(
            @JsonProperty("model_version") String version,
            @JsonProperty("manifest_path") String manifestPath,
            @JsonProperty("heatmap_path") String heatmapPath) {}

    /** Describes the model artifact, its checksum, and the inputs and outputs used at inference. */
    record Manifest(
            @JsonProperty("schema_version") int schemaVersion,
            String model,
            @JsonProperty("model_version") String version,
            @JsonProperty("model_path") String path,
            @JsonProperty("model_sha256") String sha256,
            @JsonProperty("input_name") String input,
            @JsonProperty("output_name") String output,
            Preprocessing preprocessing) {}

    /** Defines the expected image size, channel order, normalization, and class labels. */
    record Preprocessing(
            List<Integer> size,
            String channels,
            String interpolation,
            float[] mean,
            float[] std,
            List<String> classes) {
        void verify() {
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

        int height() {
            return size.get(0);
        }

        int width() {
            return size.get(1);
        }
    }

    static ModelBundle read(JsonMapper mapper, ModelProperties properties) throws IOException {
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

    static Path resolve(Path directory, String entry) {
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

    static byte[] verifiedBytes(Path path, String expected) throws IOException {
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
