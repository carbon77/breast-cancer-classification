package org.busi.api.web;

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
import java.util.List;
import java.util.Map;
import org.busi.api.dto.ApiResponses;
import org.busi.api.inference.BusiPredictor;
import org.busi.api.observability.ApiTracing;
import org.busi.api.observability.ServingMetrics;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.HttpMediaTypeNotSupportedException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.MultipartException;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.multipart.support.MissingServletRequestPartException;

/** Exposes readiness, model metadata, inference, and metrics over HTTP. */
@RestController
@OpenAPIDefinition(
        info =
                @Info(
                        title = "BUSI Inference API",
                        version = "1.0.0",
                        description = "Классификация УЗИ-изображений на CPU. API исследовательского прототипа."))
final class PredictionController {
    static final String PREDICT_PATH = "/api/v1/predict";
    private final BusiPredictor predictor;
    private final ServingMetrics metrics;
    private final ApiTracing tracing;

    PredictionController(BusiPredictor predictor, ServingMetrics metrics, ApiTracing tracing) {
        this.predictor = predictor;
        this.metrics = metrics;
        this.tracing = tracing;
    }

    @GetMapping("/health")
    ApiResponses.Health health() {
        return new ApiResponses.Health("ok");
    }

    @GetMapping("/model-info")
    ApiResponses.ModelInfo modelInfo() {
        return predictor.info();
    }

    @Hidden
    @GetMapping(value = "/metrics", produces = MediaType.TEXT_PLAIN_VALUE)
    ResponseEntity<byte[]> metrics() throws IOException {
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
            content = @Content(schema = @Schema(implementation = ApiResponses.Prediction.class)))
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
    ApiResponses.Prediction predict(HttpServletRequest request, @RequestPart("file") MultipartFile file) {
        String mode = (String) request.getAttribute(RequestObservability.MODE_ATTRIBUTE);
        if ("invalid".equals(mode)) {
            throw Errors.validation("query", "include_heatmap", "bool_parsing", "Input should be a valid boolean");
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
            throw new PredictionFailed(error);
        }
    }

    /** Wraps unexpected failures while processing a prediction request. */
    private static final class PredictionFailed extends RuntimeException {
        private PredictionFailed(Exception cause) {
            super(cause);
        }
    }

    /** Converts serving and multipart failures to the API's error responses. */
    @RestControllerAdvice
    static class Errors {
        private static final Logger LOG = LoggerFactory.getLogger(Errors.class);

        static ApiException validation(String location, String parameter, String type, String message) {
            return new ApiException(
                    422, List.of(Map.of("loc", List.of(location, parameter), "type", type, "msg", message)));
        }

        @ExceptionHandler(ApiException.class)
        ResponseEntity<ApiResponses.Error> apiError(ApiException error) {
            return ResponseEntity.status(error.status()).body(new ApiResponses.Error(error.detail()));
        }

        @ExceptionHandler(MaxUploadSizeExceededException.class)
        ResponseEntity<ApiResponses.Error> tooLarge() {
            return apiError(new ApiException(413, PngImages.UPLOAD_TOO_LARGE));
        }

        @ExceptionHandler(MultipartException.class)
        ResponseEntity<ApiResponses.Error> malformedMultipart() {
            return apiError(new ApiException(400, "Некорректное тело запроса."));
        }

        @ExceptionHandler(MissingServletRequestPartException.class)
        ResponseEntity<ApiResponses.Error> missingPart(MissingServletRequestPartException error) {
            return apiError(validation("body", error.getRequestPartName(), "missing", "Field required"));
        }

        @ExceptionHandler(HttpMediaTypeNotSupportedException.class)
        ResponseEntity<ApiResponses.Error> missingBody(HttpServletRequest request) {
            if (PREDICT_PATH.equals(request.getServletPath()) || PREDICT_PATH.equals(request.getRequestURI())) {
                return apiError(validation("body", "file", "missing", "Field required"));
            }
            return apiError(new ApiException(415, "Unsupported Media Type"));
        }

        @ExceptionHandler(PredictionFailed.class)
        ResponseEntity<String> failedPrediction(PredictionFailed error) {
            LOG.error("BUSI prediction failed", error.getCause());
            return ResponseEntity.internalServerError()
                    .contentType(MediaType.TEXT_PLAIN)
                    .body("Internal Server Error");
        }
    }
}
