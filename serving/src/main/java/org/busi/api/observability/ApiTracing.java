package org.busi.api.observability;

import io.opentelemetry.api.OpenTelemetry;
import io.opentelemetry.api.trace.Span;
import io.opentelemetry.api.trace.SpanKind;
import io.opentelemetry.api.trace.StatusCode;
import io.opentelemetry.api.trace.Tracer;
import io.opentelemetry.api.trace.propagation.W3CTraceContextPropagator;
import io.opentelemetry.context.Context;
import io.opentelemetry.context.propagation.TextMapGetter;
import io.opentelemetry.exporter.otlp.http.trace.OtlpHttpSpanExporter;
import io.opentelemetry.sdk.resources.Resource;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.export.BatchSpanProcessor;
import jakarta.servlet.http.HttpServletRequest;
import java.time.Duration;
import java.util.Collections;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

/** Creates OpenTelemetry spans for prediction requests and their inference steps. */
@Component
public final class ApiTracing implements AutoCloseable {
    private static final TextMapGetter<HttpServletRequest> HEADERS = new TextMapGetter<>() {
        @Override
        public Iterable<String> keys(HttpServletRequest request) {
            return Collections.list(request.getHeaderNames());
        }

        @Override
        public String get(HttpServletRequest request, String name) {
            return request == null ? null : request.getHeader(name);
        }
    };

    /**
     * An inference step that can return a result or throw a checked exception.
     *
     * @param <T> the result type
     * @param <E> the checked exception type
     */
    @FunctionalInterface
    public interface Operation<T, E extends Exception> {
        T run() throws E;
    }

    private final SdkTracerProvider provider;
    private final Tracer tracer;

    ApiTracing(@Value("${busi.traces-endpoint:}") String endpoint) {
        if (endpoint.isBlank()) {
            provider = null;
            tracer = OpenTelemetry.noop().getTracer("busi-api");
        } else {
            var exporter = OtlpHttpSpanExporter.builder()
                    .setEndpoint(endpoint.strip())
                    .setTimeout(Duration.ofSeconds(2))
                    .build();
            provider = SdkTracerProvider.builder()
                    .setResource(Resource.getDefault().toBuilder()
                            .put("service.name", "busi-api")
                            .build())
                    .addSpanProcessor(BatchSpanProcessor.builder(exporter).build())
                    .build();
            tracer = provider.get("busi-api");
        }
    }

    public Span request(HttpServletRequest request, String route, String mode) {
        if (provider == null) {
            return Span.getInvalid();
        }
        Context parent = W3CTraceContextPropagator.getInstance().extract(Context.root(), request, HEADERS);
        String method = request.getMethod();
        return tracer.spanBuilder(method + " " + route)
                .setParent(parent)
                .setSpanKind(SpanKind.SERVER)
                .setAttribute("http.request.method", method)
                .setAttribute("http.route", route)
                .setAttribute("busi.heatmap.mode", mode)
                .startSpan();
    }

    public static void httpStatus(Span span, int status) {
        span.setAttribute("http.response.status_code", status);
        if (status >= 400) {
            span.setAttribute(
                    "error.type",
                    switch (status) {
                        case 400 -> "invalid_upload";
                        case 413 -> "upload_too_large";
                        case 415 -> "unsupported_image";
                        case 422 -> "invalid_request";
                        default -> "http_error";
                    });
        }
        if (status >= 500) {
            span.setStatus(StatusCode.ERROR);
        }
    }

    public <T, E extends Exception> T step(String name, String errorType, Operation<T, E> operation) throws E {
        if (!Span.current().isRecording()) {
            return operation.run();
        }
        Span span = tracer.spanBuilder(name).startSpan();
        try (var scope = span.makeCurrent()) {
            return operation.run();
        } catch (Exception error) {
            span.setAttribute("error.type", errorType);
            span.setStatus(StatusCode.ERROR);
            throw error;
        } finally {
            span.end();
        }
    }

    @Override
    public void close() {
        if (provider != null) {
            provider.close();
        }
    }
}
