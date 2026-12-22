FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.11-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock .python-version ./
COPY busi-messaging/ busi-messaging/
RUN uv sync --frozen --only-group frontend
COPY frontend/ frontend/
COPY busi/ busi/

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
