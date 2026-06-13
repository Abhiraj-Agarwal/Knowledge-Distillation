# =============================================================================
# api/main.py
# =============================================================================
# FILE OVERVIEW:
#   FastAPI application factory — the entry point for the REST API server.
#   Creates the FastAPI app, sets up lifecycle management (startup/shutdown),
#   loads all models and services at startup, and registers all route modules.
#
# API OVERVIEW:
#   POST /generate    → Student model text generation
#   POST /compare     → Teacher vs student comparison
#   POST /ask         → RAG-powered Q&A (Gemini + FAISS)
#   POST /agent       → LangGraph multi-step reasoning agent
#   GET  /health      → Server health check
#   GET  /metrics     → Evaluation results
#   GET  /config      → Hyperparameter configuration
#   GET  /docs        → Swagger UI (auto-generated from schemas)
#   GET  /redoc       → ReDoc documentation
#
# STARTUP SEQUENCE:
#   1. Load student model from checkpoint
#   2. Load teacher model (GPT-2 Medium)
#   3. Build/load RAG chain (FAISS + Gemini)
#   4. Build LangGraph agent
#   All loaded into app.state.registry for dependency injection.
#
# HOW TO RUN:
#   # Development:
#   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
#
#   # Production:
#   uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
#
#   # Via pipeline.py:
#   python pipeline.py --serve
# =============================================================================

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure project root is on sys.path when running with uvicorn from any directory
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config import cfg
from core.utils  import get_logger, get_device
from api.routes  import inference, rag, metrics

logger = get_logger("api")


# =============================================================================
# STARTUP / SHUTDOWN (lifespan context manager)
# =============================================================================
# FastAPI lifespan replaces the deprecated @app.on_event("startup") pattern.
# Code before `yield` runs at startup; code after runs at shutdown.

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages resource lifecycle for the FastAPI app.

    STARTUP: Load all models and services into app.state.registry
    SHUTDOWN: Clean up GPU memory and connections
    """
    logger.info("\n" + "=" * 60)
    logger.info("  Knowledge Distillation API — Starting Up")
    logger.info("=" * 60)

    # Registry: shared mutable state for all request handlers
    # Populated at startup, accessed via Depends(get_registry) in routes
    registry: dict = {
        "student":   None,
        "teacher":   None,
        "tokenizer": None,
        "device":    None,
        "rag_chain": None,
        "agent":     None,
    }

    device = get_device()
    registry["device"] = device
    logger.info(f"  Device: {device}")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    try:
        from core.data import get_tokenizer
        registry["tokenizer"] = get_tokenizer(cfg)
        logger.info("  ✅ Tokenizer loaded.")
    except Exception as e:
        logger.warning(f"  ⚠ Tokenizer load failed: {e}")

    # ── Load student model (critical) ─────────────────────────────────────────
    try:
        from core.models import load_student_from_ckpt
        student, meta = load_student_from_ckpt(cfg.STUDENT_CHECKPOINT, device, cfg, verbose=False)
        registry["student"] = student
        logger.info(f"  ✅ Student loaded (epoch={meta['epoch']}, val_loss={meta['val_loss']:.4f})")
    except SystemExit:
        logger.warning(f"  ⚠ Student checkpoint not found: {cfg.STUDENT_CHECKPOINT}")
        logger.warning("     Run phase5_distillation.py to train the student.")
    except Exception as e:
        logger.warning(f"  ⚠ Student load failed: {e}")

    # ── Load teacher model (optional — needed only for /compare) ──────────────
    try:
        from core.models import load_teacher
        registry["teacher"] = load_teacher(device, cfg, verbose=False)
        logger.info("  ✅ Teacher (GPT-2 Medium) loaded.")
    except Exception as e:
        logger.warning(f"  ⚠ Teacher load failed: {e}")
        logger.warning("     /compare endpoint will be unavailable.")

    # ── Build RAG chain ───────────────────────────────────────────────────────
    if cfg.GOOGLE_API_KEY:
        try:
            from rag.rag_pipeline import build_rag_chain
            registry["rag_chain"] = build_rag_chain(cfg)
            logger.info("  ✅ RAG chain (FAISS + Gemini) ready.")
        except Exception as e:
            logger.warning(f"  ⚠ RAG chain build failed: {e}")
    else:
        logger.warning("  ⚠ GOOGLE_API_KEY not set — RAG and agent will be unavailable.")

    # ── Build LangGraph agent ─────────────────────────────────────────────────
    if cfg.GOOGLE_API_KEY:
        try:
            from agents.tools import initialize_tools
            from agents.graph import build_agent
            initialize_tools(
                teacher=registry["teacher"],
                student=registry["student"],
                tokenizer=registry["tokenizer"],
                device=registry["device"],
            )
            registry["agent"] = build_agent(cfg)
            logger.info("  ✅ LangGraph agent compiled.")
        except Exception as e:
            logger.warning(f"  ⚠ Agent build failed: {e}")

    # Make registry available to all routes via app.state
    app.state.registry = registry

    logger.info("\n  ✅ API startup complete.")
    logger.info(f"  📄 Docs: http://localhost:{cfg.API_PORT}/docs")
    logger.info(f"  ❤  Health: http://localhost:{cfg.API_PORT}/health")
    logger.info("=" * 60 + "\n")

    yield   # ← Request handling happens here

    # SHUTDOWN: release GPU memory
    logger.info("\n  Shutting down API server...")
    import gc
    import torch
    for key in ["student", "teacher"]:
        model = registry.get(key)
        if model is not None:
            del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    logger.info("  ✅ Cleanup complete.")


# =============================================================================
# FASTAPI APP FACTORY
# =============================================================================

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Includes:
    - Lifespan context (startup/shutdown model loading)
    - CORS middleware (for Streamlit and browser clients)
    - All route modules (inference, rag, metrics)
    - Rich OpenAPI metadata
    """
    app = FastAPI(
        title=cfg.API_TITLE,
        description=(
            "REST API for the Knowledge Distillation Finance project.\n\n"
            "**What this does:**\n"
            "- Serves a GPT-2 student model distilled from GPT-2 Medium on Finance-Instruct-500k\n"
            "- Provides RAG-powered Q&A using FAISS + Google Gemini\n"
            "- Exposes a LangGraph multi-step reasoning agent\n\n"
            "**Models:**\n"
            "- Teacher: GPT-2 Medium (354M params, frozen)\n"
            "- Student: Custom GPT-2 (~45.2M params, distilled)\n\n"
            "**Tech stack:** PyTorch · HuggingFace · LangChain · LangGraph · FAISS · Gemini"
        ),
        version=cfg.API_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ── CORS middleware ────────────────────────────────────────────────────────
    # Allows the Streamlit frontend (running on :8501) to call the API (:8000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # Restrict to specific domains in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Register route modules ─────────────────────────────────────────────────
    app.include_router(inference.router)
    app.include_router(rag.router)
    app.include_router(metrics.router)

    # ── Root endpoint ──────────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name":    cfg.API_TITLE,
            "version": cfg.API_VERSION,
            "docs":    "/docs",
            "health":  "/health",
            "endpoints": {
                "generate":  "POST /generate",
                "compare":   "POST /compare",
                "ask":       "POST /ask",
                "agent":     "POST /agent",
                "health":    "GET  /health",
                "metrics":   "GET  /metrics",
                "config":    "GET  /config",
            },
        }

    return app


# Module-level app instance — referenced by uvicorn
app = create_app()


# =============================================================================
# STANDALONE RUN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=cfg.API_HOST,
        port=cfg.API_PORT,
        reload=False,   # Disable reload in production; use --reload flag for dev
        log_level="info",
    )
