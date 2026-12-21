package org.busi.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import io.swagger.v3.oas.annotations.media.Schema;
import java.util.List;

/**
 * Описывает загруженную модель, её классы и поддержку тепловых карт.
 *
 * @param modelName имя модели
 * @param modelVersion версия модели
 * @param classes названия классов в порядке выходов модели
 * @param heatmapAvailable доступность тепловых карт
 */
@Schema(name = "ModelInfo")
public record ModelInfoResponse(
        @JsonProperty("model_name") String modelName,
        @JsonProperty("model_version") String modelVersion,
        List<String> classes,
        @JsonProperty("heatmap_available") boolean heatmapAvailable) {}
