package org.busi.api.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

/** JSON response types shared by the inference service and its HTTP endpoints. */
public final class ApiResponses {
    private ApiResponses() {}

    /** Reports readiness after the model has loaded. */
    public record Health(String status) {}

    /** Describes the loaded model, its classes, and its heatmap support. */
    public record ModelInfo(
            @JsonProperty("model_name") String modelName,
            @JsonProperty("model_version") String modelVersion,
            List<String> classes,
            @JsonProperty("heatmap_available") boolean heatmapAvailable) {}

    /** Contains the selected class, class probabilities, model version, and optional heatmap. */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record Prediction(
            @JsonProperty("predicted_class") String predictedClass,
            Map<String, Double> probabilities,
            @JsonProperty("model_version") String modelVersion,
            Heatmap heatmap) {}

    /** Describes the availability and contents of a PNG heatmap overlay. */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record Heatmap(
            boolean available,
            String method,
            String format,
            @JsonProperty("image_base64") String imageBase64) {
        public static Heatmap unavailable() {
            return new Heatmap(false, null, null, null);
        }
    }

    /** Carries an error message or a list of request-validation issues. */
    public record Error(Object detail) {}
}
