package org.busi.api.exception;

import static org.busi.api.controller.PredictionController.PREDICT_PATH;

import jakarta.servlet.http.HttpServletRequest;
import lombok.extern.slf4j.Slf4j;
import org.busi.api.controller.PngImages;
import org.busi.api.dto.ErrorResponse;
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
@Slf4j
public final class ApiExceptionHandler {
    @ExceptionHandler(ApiException.class)
    public ResponseEntity<ErrorResponse> apiError(ApiException error) {
        return ResponseEntity.status(error.status()).body(new ErrorResponse(error.detail()));
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<ErrorResponse> tooLarge() {
        return apiError(new ApiException(413, PngImages.UPLOAD_TOO_LARGE));
    }

    @ExceptionHandler(MultipartException.class)
    public ResponseEntity<ErrorResponse> malformedMultipart() {
        return apiError(new ApiException(400, "Некорректное тело запроса."));
    }

    @ExceptionHandler(MissingServletRequestPartException.class)
    public ResponseEntity<ErrorResponse> missingPart(MissingServletRequestPartException error) {
        return apiError(ApiException.validation("body", error.getRequestPartName(), "missing", "Field required"));
    }

    @ExceptionHandler(HttpMediaTypeNotSupportedException.class)
    public ResponseEntity<ErrorResponse> missingBody(HttpServletRequest request) {
        if (PREDICT_PATH.equals(request.getServletPath()) || PREDICT_PATH.equals(request.getRequestURI())) {
            return apiError(ApiException.validation("body", "file", "missing", "Field required"));
        }
        return apiError(new ApiException(415, "Unsupported Media Type"));
    }

    @ExceptionHandler(PredictionFailedException.class)
    public ResponseEntity<String> failedPrediction(PredictionFailedException error) {
        log.error("BUSI prediction failed", error.getCause());
        return ResponseEntity.internalServerError()
                .contentType(MediaType.TEXT_PLAIN)
                .body("Internal Server Error");
    }
}
