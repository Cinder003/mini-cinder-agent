# ── Stage 1: builder ────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps needed to compile any C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --prefix=/install -r requirements.txt

# ── Stage 2: runtime ────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/cinder

# Runtime tools needed for an autonomous coding agent container
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    curl \
    git \
    nodejs \
    npm \
    openssh-client \
    procps \
    ripgrep \
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && if ! command -v node >/dev/null 2>&1 && command -v nodejs >/dev/null 2>&1; then ln -s /usr/bin/nodejs /usr/local/bin/node; fi

# Non-root user for security
RUN groupadd --gid 1001 cinder && \
    useradd --uid 1001 --gid cinder --shell /bin/bash --create-home cinder

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY --chown=cinder:cinder . .

# Create writable runtime directories for state, workspace, and config.
RUN mkdir -p /app/state /workspace /home/cinder/.cinder && \
    chown -R cinder:cinder /app /workspace /home/cinder

USER cinder

# Expose FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]

# Default: run with uvicorn (override via CMD in docker-compose)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
