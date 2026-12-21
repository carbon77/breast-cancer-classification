package org.busi.api.dto;

import io.swagger.v3.oas.annotations.media.Schema;

/**
 * Сообщает о готовности сервиса после загрузки модели.
 *
 * @param status состояние готовности сервиса
 */
@Schema(name = "Health")
public record HealthResponse(String status) {}
