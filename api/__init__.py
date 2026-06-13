# =============================================================================
# api/__init__.py
# =============================================================================
# PURPOSE:
#   Makes the `api` directory a Python package.
#
# MODULES INSIDE api/:
#   schemas.py          — Pydantic request/response models
#   main.py             — FastAPI application factory
#   routes/
#     inference.py      — POST /generate, POST /compare
#     rag.py            — POST /ask (RAG-powered Q&A)
#     metrics.py        — GET /metrics, GET /health, GET /config
# =============================================================================
