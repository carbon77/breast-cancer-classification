package org.busi.api;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

final class ApiResponses {
    private ApiResponses() {}

    record Health(String status) {}

    record ModelInfo(
            @JsonProperty("model_name") String modelName,
            @JsonProperty("model_version") String modelVersion,
            List<String> classes,
            @JsonProperty("heatmap_available") boolean heatmapAvailable) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record Prediction(
            @JsonProperty("predicted_class") String predictedClass,
            Map<String, Double> probabilities,
            @JsonProperty("model_version") String modelVersion,
            Heatmap heatmap) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record Heatmap(
            boolean available,
            String method,
            String format,
            @JsonProperty("image_base64") String imageBase64) {
        static Heatmap unavailable() {
            return new Heatmap(false, null, null, null);
        }
    }

    record Error(Object detail) {}
}
