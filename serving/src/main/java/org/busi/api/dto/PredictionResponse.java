package org.busi.api.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import io.swagger.v3.oas.annotations.media.Schema;
import java.util.Map;

/**
 * Содержит результат классификации и запрошенную тепловую карту.
 *
 * @param predictedClass класс с наибольшей вероятностью
 * @param probabilities вероятности по классам
 * @param modelVersion версия модели, выполнившей предсказание
 * @param heatmap тепловая карта, если её запрашивали
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
@Schema(name = "Prediction")
public record PredictionResponse(
        @JsonProperty("predicted_class") String predictedClass,
        Map<String, Double> probabilities,
        @JsonProperty("model_version") String modelVersion,
        HeatmapResponse heatmap) {}
