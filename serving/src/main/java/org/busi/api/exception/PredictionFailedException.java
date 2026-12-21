package org.busi.api.exception;

/** Сохраняет причину непредвиденного сбоя при обработке запроса на предсказание. */
public final class PredictionFailedException extends RuntimeException {
    public PredictionFailedException(Exception cause) {
        super(cause);
    }
}
