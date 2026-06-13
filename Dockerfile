# =============================================================================
# Dockerfile
# =============================================================================
# Multi-stage Docker build for the Knowledge Distillation Finance API.
# Produces a lean production image with only what's needed to run the API.
#
# WHAT THIS BUILDS:
#   A containerized FastAPI server that:
#     - Loads the student model from best_student_checkpoint.pt
#     - Serves /generate, /compare, /ask, /agent, /metrics endpoints
#     - Exposes port 8000
#
# USAGE:
#   # Build:
#   docker build -t kd-finance-api .
#
#   # Run (with GPU if available):
#   docker run -p 8000:8000 \
#     -e GOOGLE_API_KEY=your_key \
#     -v $(pwd)/best_student_checkpoint.pt:/app/best_student_checkpoint.pt:ro \
#     -v $(pwd)/outputs:/app/outputs \
#     kd-finance-api
#
#   # Run without GPU:
#   docker run -p 8000:8000 \
#     -e GOOGLE_API_KEY=your_key \
#     -v $(pwd)/best_student_checkpoint.pt:/app/best_student_checkpoint.pt:ro \
#     kd-finance-api
#
# NOTES:
#   - The checkpoint (.pt) is volume-mounted, not baked into the image
#     to keep the image lean (otherwise +540MB per build)
#   - Teacher model is downloaded at runtime from HuggingFace Hub
#   - Set GOOGLE_API_KEY via -e flag or use --env-file .env
# =============================================================================

# ── Base image: Python 3.11 slim (smaller than full, has pip) ─────────────────
FROM python:3.11-slim

# Metadata
LABEL maintainer="Knowledge Distillation Finance Project"
LABEL description="FastAPI server for KD Finance — distilled GPT-2 + RAG + LangGraph"

# ── Environment variables ──────────────────────────────────────────────────────
# PYTHONUNBUFFERED=1: print() output appears immediately in container logs
# PYTHONDONTWRITEBYTECODE=1: don't create .pyc files (saves disk space)
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# HuggingFace cache inside container (survives as long as container does)
ENV HF_HOME=/app/.cache/huggingface
# Accept transformers terms automatically
ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1

# ── System dependencies ────────────────────────────────────────────────────────
# build-essential: needed to compile some Python packages (e.g. faiss)
# git: needed by some HuggingFace downloads
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*   # Clean apt cache to reduce image size

# ── Set working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
# Copy requirements first (before source code) to leverage Docker layer caching.
# If requirements.txt hasn't changed, Docker reuses the cached install layer.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy source code ──────────────────────────────────────────────────────────
# Excludes: .env, .pt checkpoints (too large), __pycache__, .ipynb files
# These are handled via volume mounts or runtime downloads.
COPY core/           ./core/
COPY rag/            ./rag/
COPY agents/         ./agents/
COPY api/            ./api/
COPY mcp_server/     ./mcp_server/

# ── Create output directories ──────────────────────────────────────────────────
# These are populated at runtime by Phase 5/6. Mounted as volumes in production.
RUN mkdir -p outputs/plots outputs/logs rag/index

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────────
# Docker will call GET /health every 30s to determine container health.
# 3 retries, 40s start period (time for model loading on startup).
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Startup command ───────────────────────────────────────────────────────────
# --workers 1: single worker (required — multi-worker breaks in-memory model state)
# --timeout-keep-alive 65: prevents load balancer timeout issues
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "65"]
