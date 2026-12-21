package org.busi.api;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/** Entry point for the BUSI inference API and its Spring Boot configuration. */
@SpringBootApplication
@ConfigurationPropertiesScan
public class BusiApplication {
    public static void main(String[] args) {
        SpringApplication.run(BusiApplication.class, args);
    }
}
