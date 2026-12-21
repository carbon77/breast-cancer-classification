package org.busi.api.web;

import java.util.List;
import java.util.Map;

/** Хранит HTTP-статус и описание ошибки для ответа API. */
public final class ApiException extends RuntimeException {
    private final int status;
    private final Object detail;

    public ApiException(int status, Object detail) {
        super("HTTP " + status);
        this.status = status;
        this.detail = detail;
    }

    public static ApiException validation(String location, String parameter, String type, String message) {
        return new ApiException(
                422, List.of(Map.of("loc", List.of(location, parameter), "type", type, "msg", message)));
    }

    public int status() {
        return status;
    }

    public Object detail() {
        return detail;
    }
}
