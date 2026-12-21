FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.11-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
COPY frontend/pyproject.toml frontend/uv.lock frontend/.python-version ./
RUN uv sync --locked --only-group frontend --no-install-project
COPY frontend/app.py ./
COPY frontend/busi_ui/ busi_ui/
COPY frontend/busi/ busi/

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
