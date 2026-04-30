# Dockerfile
# ==========================================================
# Production-Ready Dockerfile for XAI Fraud Detection Engine
# Multi-stage build: builder → runtime
# Base Image: python:3.11-slim (minimal attack surface)
# ==========================================================

# ── Stage 1: Builder ────────────────────────────────────────
FROM python:3.11-slim AS builder

LABEL maintainer="MLOps Capstone <mlops@example.com>"
LABEL description="XAI Fraud Detection Engine — Builder Stage"

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /build

# Install system-level build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies into an isolated directory.
# This layer is cached unless requirements.txt changes.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="MLOps Capstone <mlops@example.com>"
LABEL description="XAI Fraud Detection Engine — Production Runtime"
LABEL version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    ENV=production \
    PYTHONHASHSEED=0

# Install only runtime system dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security (never run as root in production)
RUN groupadd --gid 1001 appgroup && \
    useradd  --uid 1001 --gid 1001 --no-create-home --shell /bin/bash appuser

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application source code (static assets included via app/static/)
COPY app/ ./app/

# Create the models directory — actual .joblib files are mounted at runtime
# as a Docker volume; never baked into image for security & updatability
RUN mkdir -p /app/app/models && \
    chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose the application port
EXPOSE 8000

# Health check — Docker marks container as unhealthy if /readyz fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/readyz || exit 1

# Production server: Uvicorn
# --workers: 2*(CPU cores)+1 is the standard formula; use 4 for t3.medium
CMD ["uvicorn", "app.main:app", \
    "--host", "0.0.0.0", \
    "--port", "8000", \
    "--workers", "4", \
    "--log-level", "info", \
    "--access-log", \
    "--proxy-headers", \
    "--forwarded-allow-ips", "*"]