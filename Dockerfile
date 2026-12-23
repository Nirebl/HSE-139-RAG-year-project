FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/Nirebl/HSE-139-RAG-year-project"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app

COPY requirements-api.txt /app/requirements-api.txt

RUN python -m pip install \
    --no-cache-dir \
    -r /app/requirements-api.txt

COPY --chown=app:app src/incident_copilot \
    /app/src/incident_copilot

USER app

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s \
    --start-period=15s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/live', timeout=3).close()"

CMD ["python", "-m", "uvicorn", "incident_copilot.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
