package org.busi.api.inference;

import java.nio.file.Path;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Задаёт параметры загрузки модели при запуске сервиса.
 *
 * @param configPath путь к файлу конфигурации
 * @param path путь к файлу модели, если он задан отдельно
 * @param version версия модели, которую сервис ожидает загрузить
 */
@ConfigurationProperties("busi.model")
public record ModelProperties(String configPath, String path, String version) {
    private static final Path DEFAULT_CONFIGURATION = Path.of("artifacts/local-inference/serving/config.json");

    public Path configuration() {
        return hasValue(configPath) ? Path.of(configPath) : DEFAULT_CONFIGURATION;
    }

    public Path modelOverride() {
        return hasValue(path) ? Path.of(path) : null;
    }

    private static boolean hasValue(String value) {
        return value != null && !value.isBlank();
    }
}
