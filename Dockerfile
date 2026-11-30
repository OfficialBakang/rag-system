# Refresh this official multi-architecture digest through a tested dependency update.
ARG PYTHON_BASE=python:3.12-alpine3.24@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89
FROM ${PYTHON_BASE} AS base
RUN apk --no-cache update \
    && apk --no-cache upgrade

FROM base AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv --without-pip /opt/venv

COPY requirements.txt .

RUN python -m pip --python /opt/venv install --only-binary=:all: -r requirements.txt \
    && python -m pip --python /opt/venv check


FROM base AS runtime
ARG PYTHON_BASE
LABEL org.opencontainers.image.base.name="${PYTHON_BASE}"

# Remove the installer and its stdlib bootstrap, which embeds another pip wheel.
RUN /usr/local/bin/python -m pip uninstall -y setuptools pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip

LABEL org.opencontainers.image.title="RAG System" \
      org.opencontainers.image.description="Retrieval-Augmented Generation API" \
      org.opencontainers.image.source="https://github.com/OfficialBakang/rag-system"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TIKTOKEN_CACHE_DIR=/opt/tokenizer-cache \
    QDRANT_PERSIST_DIR=/app/data/qdrant \
    TRACE_LOG_PATH=/app/data/traces.jsonl \
    EVAL_LOG_PATH=/app/data/evals.jsonl \
    OTEL_ENABLED=false

WORKDIR /app

RUN addgroup -g 10001 appuser \
    && adduser -D -u 10001 -G appuser appuser \
    && mkdir -p /app/data/qdrant /opt/tokenizer-cache

COPY --from=builder /opt/venv /opt/venv

RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY --chown=appuser:appuser core/ ./core/
COPY --chown=appuser:appuser api.py rag_config.py api_security.py ./

RUN chown -R appuser:appuser /app/data /opt/tokenizer-cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "32", "--no-access-log", "--no-proxy-headers"]
