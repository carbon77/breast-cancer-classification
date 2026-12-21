package org.busi.api.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import io.swagger.v3.oas.annotations.media.Schema;

/**
 * Описывает доступность и содержимое тепловой карты.
 *
 * @param available удалось ли построить карту
 * @param method метод построения карты
 * @param format формат изображения карты
 * @param imageBase64 PNG-наложение в кодировке Base64
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
@Schema(name = "Heatmap")
public record HeatmapResponse(
        boolean available,
        String method,
        String format,
        @JsonProperty("image_base64") String imageBase64) {
    public static HeatmapResponse unavailable() {
        return new HeatmapResponse(false, null, null, null);
    }
}
