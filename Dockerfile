# syntax=docker/dockerfile:1.7
# =============================================================================
# Face Recognition Service - Docker image
# Multi-stage build:
#   1) builder  - install Python deps into a virtual env, pre-download models
#   2) runtime  - copy venv + models into a slim, non-root final image
# =============================================================================

ARG PYTHON_VERSION=3.12

# -----------------------------------------------------------------------------
# Stage 1: builder
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VENV_PATH=/opt/venv \
    MODEL_ROOT=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv "$VENV_PATH"
ENV PATH="$VENV_PATH/bin:$PATH"

WORKDIR /app

COPY requirements.txt ./
# insightface depends on opencv-python. Swap it for the headless build so the
# runtime image does not need a GUI stack. Only detection and recognition are
# initialized later (MODEL_MODULES); the pack zip still contains the other files.
RUN pip install --upgrade pip && pip install -r requirements.txt \
    && (pip uninstall -y opencv-python opencv-contrib-python || true) \
    && pip install --force-reinstall --no-deps "opencv-python-headless>=4.11.0,<5"

COPY scripts/ ./scripts/
RUN MODEL_ROOT="$MODEL_ROOT" python scripts/download_models.py

# -----------------------------------------------------------------------------
# Stage 2: runtime
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VENV_PATH=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_ROOT=/app/models \
    HOST=0.0.0.0 \
    PORT=8088

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home /app --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/models /app/models

COPY app/ ./app/
COPY scripts/ ./scripts/

RUN chown -R appuser:app /app

USER appuser

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host ${HOST:-0.0.0.0} --port ${PORT:-8088} --workers ${WORKERS:-1}"]
