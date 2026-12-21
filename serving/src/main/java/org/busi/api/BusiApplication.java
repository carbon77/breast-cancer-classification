package org.busi.api;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/** Точка входа сервиса инференса BUSI и его конфигурации Spring Boot. */
@SpringBootApplication
@ConfigurationPropertiesScan
public class BusiApplication {
    public static void main(String[] args) {
        SpringApplication.run(BusiApplication.class, args);
    }
}
