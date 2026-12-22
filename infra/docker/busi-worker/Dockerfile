FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.11-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
COPY busi/ busi/
COPY busi-messaging/ busi-messaging/
COPY busi-worker/ busi-worker/
RUN uv sync --directory busi-worker --locked --no-dev --no-editable
ENV PATH="/app/busi-worker/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "busi_worker.app:app", "--host", "0.0.0.0", "--no-access-log"]
