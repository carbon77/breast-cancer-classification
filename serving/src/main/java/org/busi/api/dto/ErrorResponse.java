package org.busi.api.dto;

/**
 * Содержит описание ошибки запроса.
 *
 * @param detail сообщение или список ошибок проверки запроса
 */
public record ErrorResponse(Object detail) {}
