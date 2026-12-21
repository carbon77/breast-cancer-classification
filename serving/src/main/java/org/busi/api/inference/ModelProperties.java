package org.busi.api.inference;

import java.nio.file.Path;
import org.springframework.boot.context.properties.ConfigurationProperties;

/** Binds the configuration path, model file override, and expected version used at startup. */
@ConfigurationProperties("busi.model")
record ModelProperties(String configPath, String path, String version) {
    private static final Path DEFAULT_CONFIGURATION = Path.of("artifacts/local-inference/serving/config.json");

    Path configuration() {
        return hasValue(configPath) ? Path.of(configPath) : DEFAULT_CONFIGURATION;
    }

    Path modelOverride() {
        return hasValue(path) ? Path.of(path) : null;
    }

    private static boolean hasValue(String value) {
        return value != null && !value.isBlank();
    }
}
