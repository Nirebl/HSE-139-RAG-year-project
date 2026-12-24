FROM python:3.12-slim-bookworm AS weights

WORKDIR /app
COPY config/dl_retrieval.json config/
COPY scripts/download_cp4_bge.py scripts/
RUN python scripts/download_cp4_bge.py

FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/Nirebl/HSE-139-RAG-year-project"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app \
    && install -d -o app -g app /app/data/cache

COPY requirements-api.txt requirements-retrieval.txt ./
RUN python -m pip download --no-deps --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu \
        -d /tmp/cpu "$(grep '^torch==' requirements-retrieval.txt)" \
    && python -m pip install /tmp/cpu/*.whl -r requirements-api.txt -r requirements-retrieval.txt \
    && python -m pip check \
    && rm -r /tmp/cpu

COPY --from=weights /app/models models/
COPY --from=weights /app/config config/
COPY multimodal-documentation-qa/data/*-corpus.json.gz multimodal-documentation-qa/data/
COPY src/dl_retrieval/data.py src/dl_retrieval/bge.py src/dl_retrieval/
COPY src/incident_copilot/domain/exceptions.py src/incident_copilot/domain/
COPY src/incident_copilot/infrastructure/retrieval/bge.py \
     src/incident_copilot/infrastructure/retrieval/corpus.py \
     src/incident_copilot/infrastructure/retrieval/

USER app
RUN python -m incident_copilot.infrastructure.retrieval.bge

COPY src/incident_copilot/ src/incident_copilot/
COPY alembic.ini ./
COPY migrations/ migrations/

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s \
    --start-period=15s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/live', timeout=3).close()"

CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m uvicorn incident_copilot.main:create_app --factory --host 0.0.0.0 --port 8000"]
