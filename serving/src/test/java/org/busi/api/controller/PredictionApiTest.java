package org.busi.api.controller;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doThrow;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Arrays;
import javax.imageio.ImageIO;
import org.busi.api.service.BusiPredictor;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.bean.override.mockito.MockitoSpyBean;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

/** Проверяет работающий HTTP API на синтетической модели ONNX. */
@SpringBootTest(
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = {
            "busi.model.config-path=frontend/tests/fixtures/serving/config.json",
            "busi.model.version=synthetic-mean",
            "busi.traces-endpoint="
        })
public class PredictionApiTest {
    private static final String PREDICT = "/api/v1/predict";
    private static final byte[] HEAD = ("--busi\r\nContent-Disposition: form-data; name=\"file\"; "
                    + "filename=\"scan.png\"\r\nContent-Type: application/octet-stream\r\n\r\n")
            .getBytes(StandardCharsets.US_ASCII);
    private static final byte[] TAIL = "\r\n--busi--\r\n".getBytes(StandardCharsets.US_ASCII);
    private static final HttpClient HTTP =
            HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    private static final JsonMapper JSON = JsonMapper.builder().build();

    @LocalServerPort
    private int port;

    @MockitoSpyBean
    private BusiPredictor predictor;

    @AfterAll
    public static void closeClient() {
        HTTP.close();
    }

    @Test
    public void exposesHealthModelInfoAndSwagger() throws Exception {
        assertThat(json(get("/health"))).isEqualTo(JSON.readTree("{\"status\":\"ok\"}"));
        JsonNode info = json(get("/model-info"));
        assertThat(info.path("model_name").asString()).isEqualTo("channel-means");
        assertThat(info.path("model_version").asString()).isEqualTo("synthetic-mean");
        assertThat(info.path("heatmap_available").asBoolean()).isFalse();
        assertThat(get("/docs").statusCode()).isEqualTo(302);
        JsonNode openApi = json(get("/openapi.json"));
        assertThat(openApi.path("info").path("version").asString()).isEqualTo("1.0.0");
        assertThat(openApi.at("/components/schemas").propertyNames())
                .contains("Health", "ModelInfo", "Prediction", "Heatmap");
        JsonNode predict = openApi.path("paths").path(PREDICT).path("post");
        assertThat(predict.path("requestBody").path("content").has("multipart/form-data"))
                .isTrue();
        assertThat(predict.path("parameters").toString()).contains("include_heatmap");
        assertThat(predict.path("responses").propertyNames())
                .containsExactlyInAnyOrder("200", "400", "413", "415", "422");
    }

    @Test
    public void predictsAndReportsUnavailableHeatmapsWithoutCountingTheScanTwice() throws Exception {
        byte[] image = image("png", 8, 8);
        String requestId = "0ea2b1d1-2bf3-4f82-a5d1-89bdbcf4c67f";
        var plain = post(PREDICT, image, requestId);
        assertThat(plain.headers().firstValue("X-Request-ID")).contains(requestId);
        JsonNode prediction = json(plain);
        assertThat(prediction.path("predicted_class").asString()).isEqualTo("malignant");
        assertThat(prediction.path("model_version").asString()).isEqualTo("synthetic-mean");
        assertThat(prediction.has("heatmap")).isFalse();
        double sum = prediction.path("probabilities").values().stream()
                .mapToDouble(JsonNode::asDouble)
                .sum();
        assertThat(sum).isCloseTo(1, org.assertj.core.data.Offset.offset(1e-12));
        JsonNode explained = json(post(PREDICT + "?include_heatmap=yes", image, "untrusted"));
        assertThat(explained.path("heatmap")).isEqualTo(JSON.readTree("{\"available\":false}"));
        var metrics = get("/metrics");
        assertThat(metrics.headers().firstValue("Content-Type").orElseThrow()).startsWith("text/plain");
        assertThat(metrics.body())
                .contains(
                        "busi_model_info{model_version=\"synthetic-mean\"} 1",
                        "busi_predictions_total{predicted_class=\"malignant\"} 1",
                        "busi_inference_duration_seconds_count ",
                        "busi_input_size_pixels_bucket{dimension=\"width\",le=\"128");
    }

    @Test
    public void validatesFileFormatIntegrityAndQuery() throws Exception {
        var invalid = post(PREDICT, new byte[0], "invalid");
        assertThat(invalid.statusCode()).isEqualTo(400);
        assertThat(invalid.headers().firstValue("X-Request-ID").orElseThrow()).matches("[0-9a-f]{32}");
        assertThat(invalid.body()).contains(PngImages.INVALID_IMAGE);
        byte[] corrupted = image("png", 8, 8);
        int idat = new String(corrupted, StandardCharsets.ISO_8859_1).indexOf("IDAT");
        corrupted[idat + 4] ^= 0xff;
        assertThat(post(PREDICT, corrupted, null).statusCode()).isEqualTo(400);
        assertThat(post(PREDICT, image("jpeg", 8, 8), null).statusCode()).isEqualTo(415);
        var query = post(PREDICT + "?include_heatmap=wrong", image("png", 8, 8), null);
        assertThat(query.statusCode()).isEqualTo(422);
        assertThat(JSON.readTree(query.body()).at("/detail/0/loc/1").asString()).isEqualTo("include_heatmap");
        var missing = HTTP.send(
                request(PREDICT).POST(HttpRequest.BodyPublishers.noBody()).build(),
                HttpResponse.BodyHandlers.ofString());
        assertThat(missing.statusCode()).isEqualTo(422);
        assertThat(JSON.readTree(missing.body()).at("/detail/0/loc/1").asString())
                .isEqualTo("file");
    }

    @Test
    public void limitsPixelsFileBytesAndChunkedMultipartRequests() throws Exception {
        assertTooLarge(post(PREDICT, image("png", 4001, 4000), null));
        assertTooLarge(post(PREDICT, new byte[PngImages.MAX_FILE_BYTES + 1], null));
        byte[] body = multipart(new byte[PngImages.MAX_REQUEST_BYTES]);
        var chunked = request(PREDICT)
                .header("Content-Type", "multipart/form-data; boundary=busi")
                .POST(HttpRequest.BodyPublishers.ofInputStream(() -> new ByteArrayInputStream(body)))
                .build();
        assertTooLarge(HTTP.send(chunked, HttpResponse.BodyHandlers.ofString()));
    }

    @Test
    public void returnsPlainTextForUnexpectedPredictionFailures() throws Exception {
        doThrow(new IllegalStateException("synthetic backend failure"))
                .when(predictor)
                .predict(any(BufferedImage.class), eq(false));

        var response = post(PREDICT, image("png", 8, 8), null);
        assertThat(response.statusCode()).isEqualTo(500);
        assertThat(response.headers().firstValue("Content-Type").orElseThrow()).startsWith("text/plain");
        assertThat(response.body()).isEqualTo("Internal Server Error");
    }

    private static void assertTooLarge(HttpResponse<String> response) {
        assertThat(response.statusCode()).withFailMessage(response::body).isEqualTo(413);
        assertThat(JSON.readTree(response.body()).path("detail").asString()).isEqualTo(PngImages.UPLOAD_TOO_LARGE);
    }

    private HttpRequest.Builder request(String route) {
        return HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + route))
                .timeout(Duration.ofSeconds(20));
    }

    private HttpResponse<String> get(String route) throws IOException, InterruptedException {
        return HTTP.send(request(route).GET().build(), HttpResponse.BodyHandlers.ofString());
    }

    private HttpResponse<String> post(String route, byte[] png, String requestId)
            throws IOException, InterruptedException {
        var request = request(route)
                .header("Content-Type", "multipart/form-data; boundary=busi")
                .POST(HttpRequest.BodyPublishers.ofByteArray(multipart(png)));
        if (requestId != null) {
            request.header("X-Request-ID", requestId);
        }
        return HTTP.send(request.build(), HttpResponse.BodyHandlers.ofString());
    }

    private static JsonNode json(HttpResponse<String> response) {
        assertThat(response.statusCode()).withFailMessage(response::body).isEqualTo(200);
        return JSON.readTree(response.body());
    }

    private static byte[] multipart(byte[] file) {
        byte[] body = Arrays.copyOf(HEAD, HEAD.length + file.length + TAIL.length);
        System.arraycopy(file, 0, body, HEAD.length, file.length);
        System.arraycopy(TAIL, 0, body, HEAD.length + file.length, TAIL.length);
        return body;
    }

    private static byte[] image(String format, int width, int height) throws IOException {
        var image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        var fill = image.createGraphics();
        try {
            fill.setColor(new java.awt.Color(32, 128, 224));
            fill.fillRect(0, 0, width, height);
        } finally {
            fill.dispose();
        }
        var output = new ByteArrayOutputStream();
        ImageIO.write(image, format, output);
        return output.toByteArray();
    }
}
