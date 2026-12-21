package org.busi.api.web;

/** Сохраняет причину непредвиденного сбоя при обработке запроса на предсказание. */
public final class PredictionFailedException extends RuntimeException {
    public PredictionFailedException(Exception cause) {
        super(cause);
    }
}
