FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.11-slim AS runtime

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev
COPY serving/ serving/
COPY busi/ busi/

EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--no-access-log"]

FROM runtime AS kubernetes
COPY --from=serving-model . ./artifacts/local-inference/serving/
RUN test -s artifacts/local-inference/serving/config.json

# The default build uses the runtime image with a bind-mounted model.
FROM runtime AS compose
