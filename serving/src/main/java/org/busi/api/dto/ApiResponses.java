package org.busi.api.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

/** Типы JSON-ответов, используемые сервисом инференса и его HTTP-эндпоинтами. */
public final class ApiResponses {
    private ApiResponses() {}

    /**
     * Сообщает о готовности сервиса после загрузки модели.
     *
     * @param status состояние готовности сервиса
     */
    public record Health(String status) {}

    /**
     * Описывает загруженную модель, её классы и поддержку тепловых карт.
     *
     * @param modelName имя модели
     * @param modelVersion версия модели
     * @param classes названия классов в порядке выходов модели
     * @param heatmapAvailable доступность тепловых карт
     */
    public record ModelInfo(
            @JsonProperty("model_name") String modelName,
            @JsonProperty("model_version") String modelVersion,
            List<String> classes,
            @JsonProperty("heatmap_available") boolean heatmapAvailable) {}

    /**
     * Содержит результат классификации и запрошенную тепловую карту.
     *
     * @param predictedClass класс с наибольшей вероятностью
     * @param probabilities вероятности по классам
     * @param modelVersion версия модели, выполнившей предсказание
     * @param heatmap тепловая карта, если её запрашивали
     */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record Prediction(
            @JsonProperty("predicted_class") String predictedClass,
            Map<String, Double> probabilities,
            @JsonProperty("model_version") String modelVersion,
            Heatmap heatmap) {}

    /**
     * Описывает доступность и содержимое тепловой карты.
     *
     * @param available удалось ли построить карту
     * @param method метод построения карты
     * @param format формат изображения карты
     * @param imageBase64 PNG-наложение в кодировке Base64
     */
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

    /**
     * Содержит описание ошибки запроса.
     *
     * @param detail сообщение или список ошибок проверки запроса
     */
    public record Error(Object detail) {}
}
