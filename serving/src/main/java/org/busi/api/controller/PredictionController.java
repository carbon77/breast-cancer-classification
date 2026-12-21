package org.busi.api.controller;

import ai.onnxruntime.OrtException;
import io.swagger.v3.oas.annotations.Hidden;
import io.swagger.v3.oas.annotations.OpenAPIDefinition;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.Parameter;
import io.swagger.v3.oas.annotations.enums.ParameterIn;
import io.swagger.v3.oas.annotations.info.Info;
import io.swagger.v3.oas.annotations.media.Content;
import io.swagger.v3.oas.annotations.media.ExampleObject;
import io.swagger.v3.oas.annotations.media.Schema;
import io.swagger.v3.oas.annotations.responses.ApiResponse;
import jakarta.servlet.http.HttpServletRequest;
import java.io.IOException;
import lombok.RequiredArgsConstructor;
import org.busi.api.dto.HealthResponse;
import org.busi.api.dto.ModelInfoResponse;
import org.busi.api.dto.PredictionResponse;
import org.busi.api.exception.ApiException;
import org.busi.api.exception.PredictionFailedException;
import org.busi.api.observability.ApiTracing;
import org.busi.api.observability.RequestObservability;
import org.busi.api.observability.ServingMetrics;
import org.busi.api.service.BusiPredictor;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

/** Предоставляет HTTP-эндпоинты для проверки готовности, сведений о модели, инференса и метрик. */
@RestController
@RequiredArgsConstructor
@OpenAPIDefinition(
        info =
                @Info(
                        title = "BUSI Inference API",
                        version = "1.0.0",
                        description = "Классификация УЗИ-изображений на CPU. API исследовательского прототипа."))
public final class PredictionController {
    public static final String PREDICT_PATH = "/api/v1/predict";
    private final BusiPredictor predictor;
    private final ServingMetrics metrics;
    private final ApiTracing tracing;

    @GetMapping("/health")
    public HealthResponse health() {
        return new HealthResponse("ok");
    }

    @GetMapping("/model-info")
    public ModelInfoResponse modelInfo() {
        return predictor.info();
    }

    @Hidden
    @GetMapping(value = "/metrics", produces = MediaType.TEXT_PLAIN_VALUE)
    public ResponseEntity<byte[]> metrics() throws IOException {
        return ResponseEntity.ok()
                .header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                .body(metrics.scrape());
    }

    @Operation(
            summary = "Классифицировать один снимок",
            parameters =
                    @Parameter(
                            name = "include_heatmap",
                            in = ParameterIn.QUERY,
                            description = "Построить PNG-наложение Grad-CAM или Attention Rollout.",
                            schema = @Schema(type = "boolean", defaultValue = "false")))
    @ApiResponse(
            responseCode = "200",
            description = "Результат классификации",
            content = @Content(schema = @Schema(implementation = PredictionResponse.class)))
    @ApiResponse(responseCode = "400", description = "Пустой или повреждённый файл")
    @ApiResponse(
            responseCode = "413",
            description = "Превышен лимит загрузки",
            content =
                    @Content(
                            mediaType = MediaType.APPLICATION_JSON_VALUE,
                            examples = @ExampleObject(value = "{\"detail\":\"" + PngImages.UPLOAD_TOO_LARGE + "\"}")))
    @ApiResponse(responseCode = "415", description = "Поддерживаются только изображения PNG")
    @ApiResponse(responseCode = "422", description = "Некорректный параметр запроса")
    @PostMapping(value = PREDICT_PATH, consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public PredictionResponse predict(HttpServletRequest request, @RequestPart("file") MultipartFile file) {
        String mode = (String) request.getAttribute(RequestObservability.MODE_ATTRIBUTE);
        if ("invalid".equals(mode)) {
            throw ApiException.validation(
                    "query", "include_heatmap", "bool_parsing", "Input should be a valid boolean");
        }
        boolean includeHeatmap = "true".equals(mode);
        try {
            var image = tracing.step("png.decode", "invalid_upload", () -> PngImages.decode(file));
            if (!includeHeatmap) {
                metrics.observeImage(image.getWidth(), image.getHeight());
            }
            return predictor.predict(image, includeHeatmap);
        } catch (ApiException error) {
            throw error;
        } catch (OrtException | RuntimeException error) {
            throw new PredictionFailedException(error);
        }
    }
}
