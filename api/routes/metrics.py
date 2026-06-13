# =============================================================================
# api/routes/metrics.py
# =============================================================================
# FILE OVERVIEW:
#   FastAPI routes for metrics, health checks, and configuration.
#   These are read-only endpoints — no model inference involved.
#
# ENDPOINTS:
#   GET /health
#     → Server health check — status, which models are loaded, RAG availability
#   GET /metrics
#     → Full evaluation results from outputs/results.json
#   GET /config
#     → Current hyperparameter configuration
#
# EXAMPLE REQUESTS:
#   curl http://localhost:8000/health
#   curl http://localhost:8000/metrics
#   curl http://localhost:8000/config
# =============================================================================

from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, HTTPException, Depends, Request

from core.config import cfg
from core.utils  import load_json
from api.schemas import (
    MetricsResponse, ModelInfo, ComparisonInfo, HealthResponse,
)

router = APIRouter(prefix="", tags=["Metrics & Health"])


def get_registry(request: Request) -> dict:
    """FastAPI dependency: extract registry from app state."""
    return request.app.state.registry


# =============================================================================
# GET /health
# =============================================================================

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Server health check",
    description="Returns server status and which components are loaded and available.",
)
async def health_endpoint(registry: dict = Depends(get_registry)) -> HealthResponse:
    """
    Health check endpoint. Returns HTTP 200 if server is running,
    with details about which components are loaded.

    Used by deployment infrastructure (Docker healthcheck, load balancers).
    """
    student_loaded    = registry.get("student")   is not None
    teacher_loaded    = registry.get("teacher")   is not None
    rag_available     = registry.get("rag_chain") is not None
    metrics_available = Path(cfg.METRICS_FILE).exists()

    # "healthy" = at least student is available, "degraded" = nothing loaded
    status = "healthy" if (student_loaded or rag_available) else "degraded"

    return HealthResponse(
        status=status,
        student_loaded=student_loaded,
        teacher_loaded=teacher_loaded,
        rag_available=rag_available,
        metrics_available=metrics_available,
        api_version=cfg.API_VERSION,
    )


# =============================================================================
# GET /metrics
# =============================================================================

@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Evaluation metrics",
    description=(
        "Returns the latest evaluation results comparing teacher vs student: "
        "perplexity, inference latency, parameter counts, and compression ratio. "
        "Run phase6_evaluation.py first to generate these metrics."
    ),
)
async def metrics_endpoint() -> MetricsResponse:
    """
    Return the full evaluation metrics from outputs/results.json.
    """
    data = load_json(cfg.METRICS_FILE)

    if not data:
        raise HTTPException(
            status_code=404,
            detail=(
                "Evaluation metrics not found. "
                "Run phase6_evaluation.py to generate outputs/results.json."
            ),
        )

    try:
        teacher_data = data["teacher"]
        student_data = data["student"]
        compare_data = data["comparison"]

        return MetricsResponse(
            evaluation_timestamp=data.get("evaluation_timestamp", "unknown"),
            teacher=ModelInfo(
                model_name=teacher_data.get("model_name", "gpt2-medium"),
                parameters_M=teacher_data.get("parameters_M", 0.0),
                disk_size_mb=teacher_data.get("disk_size_mb", 0.0),
                perplexity=teacher_data.get("perplexity", 0.0),
                latency_ms=teacher_data.get("latency_ms", 0.0),
                ms_per_token=teacher_data.get("ms_per_token", 0.0),
            ),
            student=ModelInfo(
                model_name="custom-gpt2-distilled",
                parameters_M=student_data.get("parameters_M", 0.0),
                disk_size_mb=student_data.get("disk_size_mb", 0.0),
                perplexity=student_data.get("perplexity", 0.0),
                latency_ms=student_data.get("latency_ms", 0.0),
                ms_per_token=student_data.get("ms_per_token", 0.0),
            ),
            comparison=ComparisonInfo(
                compression_pct=compare_data.get("compression_pct", 0.0),
                speedup_x=compare_data.get("speedup_x", 0.0),
                ppl_ratio=compare_data.get("ppl_ratio"),
                param_ratio=compare_data.get("param_ratio", 0.0),
            ),
            status="ok",
        )
    except KeyError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Metrics file malformed — missing key: {e}",
        )


# =============================================================================
# GET /config
# =============================================================================

@router.get(
    "/config",
    summary="Model and training configuration",
    description="Returns current hyperparameters and model configuration.",
)
async def config_endpoint() -> dict:
    """Return the current project configuration as a plain dict."""
    return {
        "distillation": {
            "temperature": cfg.TEMPERATURE,
            "alpha":       cfg.ALPHA,
            "formula":     f"L = {cfg.ALPHA} × KL_soft + {1-cfg.ALPHA} × CE_hard",
        },
        "training": {
            "learning_rate":  cfg.LEARNING_RATE,
            "warmup_steps":   cfg.WARMUP_STEPS,
            "weight_decay":   cfg.WEIGHT_DECAY,
            "num_epochs":     cfg.NUM_EPOCHS,
            "batch_size":     cfg.BATCH_SIZE,
            "max_seq_length": cfg.MAX_LENGTH,
        },
        "teacher": {
            "model_name": cfg.TEACHER_MODEL_NAME,
            "n_layer": 24, "n_embd": 1024, "n_head": 16,
            "parameters": "354.8M",
        },
        "student": {
            "n_layer":    cfg.STUDENT_N_LAYER,
            "n_embd":     cfg.STUDENT_N_EMBD,
            "n_head":     cfg.STUDENT_N_HEAD,
            "vocab_size": cfg.STUDENT_VOCAB_SIZE,
            "checkpoint": cfg.STUDENT_CHECKPOINT,
        },
        "dataset": {
            "name":        cfg.DATASET_NAME,
            "num_samples": cfg.NUM_SAMPLES,
            "val_split":   cfg.VAL_SPLIT_RATIO,
        },
    }
