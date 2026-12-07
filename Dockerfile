# syntax=docker/dockerfile:1.7
#
# Multi-stage build for the screener.
#
#   docker build --target runtime -t screener:runtime .   # API + pipeline CLI
#   docker build --target test    -t screener:test .      # runs pytest
#   docker build --target spark   -t screener:spark .     # adds Java + PySpark
#
# PRACTICE: this file works, but it is not a good Dockerfile yet. See
# "Docker" in README.md for the list of things to improve.

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# xgboost needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# ---------------------------------------------------------------------------
FROM base AS builder
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY . .
RUN pip install ".[api]"

# ---------------------------------------------------------------------------
FROM builder AS test
RUN pip install ".[dev]"
CMD ["pytest", "-q"]

# ---------------------------------------------------------------------------
FROM base AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    SCREENER_CONFIG=/app/configs/config.yaml \
    SCREENER_DATA_DIR=/data \
    SCREENER_MODEL_DIR=/models
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app
EXPOSE 8000
CMD ["uvicorn", "screener.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
FROM runtime AS spark
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
RUN pip install ".[spark,dev]"
CMD ["screener", "features", "--spark"]
