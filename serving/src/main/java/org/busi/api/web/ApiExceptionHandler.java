package org.busi.api.web;

import static org.busi.api.web.PredictionController.PREDICT_PATH;

import jakarta.servlet.http.HttpServletRequest;
import org.busi.api.dto.ApiResponses;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.HttpMediaTypeNotSupportedException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.MultipartException;
import org.springframework.web.multipart.support.MissingServletRequestPartException;

/** Преобразует ошибки проверки запроса, загрузки файла и инференса в HTTP-ответы API. */
@RestControllerAdvice
public final class ApiExceptionHandler {
    private static final Logger LOG = LoggerFactory.getLogger(ApiExceptionHandler.class);

    @ExceptionHandler(ApiException.class)
    public ResponseEntity<ApiResponses.Error> apiError(ApiException error) {
        return ResponseEntity.status(error.status()).body(new ApiResponses.Error(error.detail()));
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<ApiResponses.Error> tooLarge() {
        return apiError(new ApiException(413, PngImages.UPLOAD_TOO_LARGE));
    }

    @ExceptionHandler(MultipartException.class)
    public ResponseEntity<ApiResponses.Error> malformedMultipart() {
        return apiError(new ApiException(400, "Некорректное тело запроса."));
    }

    @ExceptionHandler(MissingServletRequestPartException.class)
    public ResponseEntity<ApiResponses.Error> missingPart(MissingServletRequestPartException error) {
        return apiError(ApiException.validation("body", error.getRequestPartName(), "missing", "Field required"));
    }

    @ExceptionHandler(HttpMediaTypeNotSupportedException.class)
    public ResponseEntity<ApiResponses.Error> missingBody(HttpServletRequest request) {
        if (PREDICT_PATH.equals(request.getServletPath()) || PREDICT_PATH.equals(request.getRequestURI())) {
            return apiError(ApiException.validation("body", "file", "missing", "Field required"));
        }
        return apiError(new ApiException(415, "Unsupported Media Type"));
    }

    @ExceptionHandler(PredictionFailedException.class)
    public ResponseEntity<String> failedPrediction(PredictionFailedException error) {
        LOG.error("BUSI prediction failed", error.getCause());
        return ResponseEntity.internalServerError()
                .contentType(MediaType.TEXT_PLAIN)
                .body("Internal Server Error");
    }
}
