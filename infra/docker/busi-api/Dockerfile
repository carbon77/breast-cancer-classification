FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.11-slim AS base

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
COPY busi/ busi/
COPY busi-messaging/ busi-messaging/
COPY busi-api/ busi-api/

# The standalone HTTP entry point loads the model in-process.
FROM base AS kubernetes
COPY busi-worker/ busi-worker/
RUN uv sync --directory busi-worker --locked --no-dev --no-editable
COPY --from=serving-model . ./artifacts/local-inference/serving/
RUN test -s artifacts/local-inference/serving/config.json
ENV PATH="/app/busi-worker/.venv/bin:$PATH" PYTHONPATH="/app/busi-api/src"
EXPOSE 8000
CMD ["uvicorn", "busi_api.standalone:app", "--host", "0.0.0.0", "--no-access-log"]

FROM base AS gateway
RUN uv sync --directory busi-api --locked --no-dev --no-editable
ENV PATH="/app/busi-api/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "busi_api.app:app", "--host", "0.0.0.0", "--no-access-log"]
