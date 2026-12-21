package org.busi.api.web;

/** Carries an HTTP status and the detail to return for a request error. */
final class ApiException extends RuntimeException {
    private final int status;
    private final Object detail;

    ApiException(int status, Object detail) {
        super("HTTP " + status);
        this.status = status;
        this.detail = detail;
    }

    int status() {
        return status;
    }

    Object detail() {
        return detail;
    }
}
