package org.busi.api.web;

import io.opentelemetry.api.trace.Span;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.UUID;
import java.util.regex.Pattern;
import org.busi.api.dto.ApiResponses;
import org.busi.api.observability.ApiTracing;
import org.busi.api.observability.ServingMetrics;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.Ordered;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;
import org.springframework.web.servlet.HandlerMapping;
import tools.jackson.databind.json.JsonMapper;

/** Назначает идентификаторы HTTP-запросов, собирает метрики и трассы предсказаний и ведёт структурированный журнал. */
@Component
@Order(Ordered.HIGHEST_PRECEDENCE + 10)
public final class RequestObservability extends OncePerRequestFilter {
    private static final Logger LOG = LoggerFactory.getLogger("busi.requests");
    private static final Pattern REQUEST_ID =
            Pattern.compile("(?i)([a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})");
    public static final String MODE_ATTRIBUTE = RequestObservability.class.getName() + ".heatmap";
    private final JsonMapper json;
    private final ServingMetrics metrics;
    private final ApiTracing tracing;

    public RequestObservability(JsonMapper json, ServingMetrics metrics, ApiTracing tracing) {
        this.json = json;
        this.metrics = metrics;
        this.tracing = tracing;
    }

    @Override
    protected void doFilterInternal(HttpServletRequest request, HttpServletResponse response, FilterChain chain)
            throws ServletException, IOException {
        long start = System.nanoTime();
        String requestId = requestId(request.getHeader("X-Request-ID"));
        response.setHeader("X-Request-ID", requestId);
        boolean prediction = "POST".equals(request.getMethod())
                && request.getRequestURI().equals(request.getContextPath() + PredictionController.PREDICT_PATH);
        String mode = prediction ? heatmapMode(request.getQueryString()) : null;
        Span span = prediction ? tracing.request(request, PredictionController.PREDICT_PATH, mode) : Span.getInvalid();
        if (prediction) {
            request.setAttribute(MODE_ATTRIBUTE, mode);
        }
        int status = 500;
        try (var scope = span.makeCurrent()) {
            if (prediction && request.getContentLengthLong() > PngImages.MAX_REQUEST_BYTES) {
                response.setStatus(413);
                response.setContentType("application/json");
                json.writeValue(response.getOutputStream(), new ApiResponses.Error(PngImages.UPLOAD_TOO_LARGE));
            } else {
                chain.doFilter(request, response);
            }
            status = response.getStatus();
        } finally {
            double elapsed = (System.nanoTime() - start) / 1e9;
            if (prediction) {
                metrics.observeRequest(status, mode, elapsed);
                ApiTracing.httpStatus(span, status);
            }
            var log = new LinkedHashMap<String, Object>();
            log.put("request_id", requestId);
            if (span.getSpanContext().isValid()) {
                log.put("trace_id", span.getSpanContext().getTraceId());
            }
            Object route = request.getAttribute(HandlerMapping.BEST_MATCHING_PATTERN_ATTRIBUTE);
            log.put("route", prediction ? PredictionController.PREDICT_PATH : route == null ? "unmatched" : route);
            log.put("status_code", status);
            log.put("duration_ms", Math.round(elapsed * 1_000_000) / 1000.0);
            span.end();
            LOG.info("{}", json.writeValueAsString(log));
        }
    }

    public static String requestId(String candidate) {
        return candidate != null && REQUEST_ID.matcher(candidate).matches()
                ? candidate
                : UUID.randomUUID().toString().replace("-", "");
    }

    public static String heatmapMode(String query) {
        String mode = "false";
        if (query == null) {
            return mode;
        }
        for (String parameter : query.split("&")) {
            String[] pair = parameter.split("=", 2);
            try {
                if ("include_heatmap".equals(URLDecoder.decode(pair[0], StandardCharsets.UTF_8))) {
                    String value = pair.length == 2 ? URLDecoder.decode(pair[1], StandardCharsets.UTF_8) : "";
                    mode = switch (value.toLowerCase(Locale.ROOT)) {
                        case "1", "on", "t", "true", "y", "yes" -> "true";
                        case "0", "off", "f", "false", "n", "no" -> "false";
                        default -> "invalid";
                    };
                }
            } catch (IllegalArgumentException malformedEncoding) {
                mode = "invalid";
            }
        }
        return mode;
    }
}
