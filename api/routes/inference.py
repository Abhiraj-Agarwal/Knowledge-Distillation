# =============================================================================
# api/routes/inference.py
# =============================================================================
# FILE OVERVIEW:
#   FastAPI routes for model inference — text generation and comparison.
#   These endpoints let clients interact with the distilled student model
#   (and optionally the teacher) via REST API calls.
#
# ENDPOINTS:
#   POST /generate
#     → Run student model text generation on a financial prompt
#     → Returns the generated text with token count
#
#   POST /compare
#     → Run the same prompt through BOTH teacher and student
#     → Returns side-by-side output for quality comparison
#
# HOW MODELS ARE ACCESSED:
#   Uses the shared ModelRegistry from api/main.py (dependency injection).
#   Models are loaded once at server startup and reused across requests.
#   This avoids reloading 1.4GB weights on every request.
#
# EXAMPLE REQUESTS:
#   curl -X POST http://localhost:8000/generate \
#     -H "Content-Type: application/json" \
#     -d '{"prompt": "What is a diversified portfolio?", "max_tokens": 150}'
#
#   curl -X POST http://localhost:8000/compare \
#     -H "Content-Type: application/json" \
#     -d '{"prompt": "Explain compound interest.", "max_tokens": 120}'
# =============================================================================

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Depends, Request
from api.schemas import (
    GenerateRequest, GenerateResponse,
    CompareRequest, CompareResponse,
)

router = APIRouter(prefix="", tags=["Inference"])


# =============================================================================
# DEPENDENCY — get registry from app state
# =============================================================================

def get_registry(request: Request) -> dict:
    """FastAPI dependency: extract model registry from app state."""
    return request.app.state.registry


# =============================================================================
# POST /generate
# =============================================================================

@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate financial text",
    description=(
        "Generate financial text using the distilled student GPT-2 model (~45.2M params). "
        "The student was trained on Finance-Instruct-500k via knowledge distillation "
        "from GPT-2 Medium. Supports sampling with temperature control."
    ),
)
async def generate_text_endpoint(
    body: GenerateRequest,
    registry: dict = Depends(get_registry),
) -> GenerateResponse:
    """
    Run autoregressive text generation from the student model.

    The student continues the input prompt up to max_tokens new tokens
    using nucleus sampling (top_p=0.9) with the specified temperature.
    """
    student   = registry.get("student")
    tokenizer = registry.get("tokenizer")
    device    = registry.get("device")

    if student is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Student model not loaded. "
                "Ensure best_student_checkpoint.pt exists and server is configured."
            ),
        )

    try:
        from core.models import generate_text
        generated = generate_text(
            student, tokenizer, body.prompt,
            max_new_tokens=body.max_tokens,
            temperature=body.temperature,
            device=device,
        )
        # Approximate token count (tokenizer encoding without return_tensors)
        approx_tokens = len(tokenizer.encode(generated))

        return GenerateResponse(
            model="student-gpt2-distilled",
            prompt=body.prompt,
            generated=generated,
            num_tokens=approx_tokens,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


# =============================================================================
# POST /compare
# =============================================================================

@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare teacher vs student outputs",
    description=(
        "Run the same financial prompt through BOTH the teacher (GPT-2 Medium, 354M) "
        "and the student (Custom GPT-2, ~45.2M) models. "
        "Returns both outputs side by side to evaluate knowledge transfer quality."
    ),
)
async def compare_models_endpoint(
    body: CompareRequest,
    registry: dict = Depends(get_registry),
) -> CompareResponse:
    """
    Teacher vs Student head-to-head comparison.
    Useful for qualitative evaluation of distillation quality.
    """
    teacher   = registry.get("teacher")
    student   = registry.get("student")
    tokenizer = registry.get("tokenizer")
    device    = registry.get("device")

    if student is None or teacher is None:
        raise HTTPException(
            status_code=503,
            detail="Both teacher and student models must be loaded for comparison.",
        )

    try:
        from core.models import generate_text

        teacher_out = generate_text(
            teacher, tokenizer, body.prompt,
            max_new_tokens=body.max_tokens,
            device=device,
        )
        student_out = generate_text(
            student, tokenizer, body.prompt,
            max_new_tokens=body.max_tokens,
            device=device,
        )

        return CompareResponse(
            prompt=body.prompt,
            teacher_output=teacher_out,
            student_output=student_out,
            teacher_info={
                "model":      "gpt2-medium",
                "parameters": "354M",
                "type":       "pretrained",
            },
            student_info={
                "model":      "custom-gpt2-distilled",
                "parameters": "45.2M",
                "type":       "knowledge-distilled",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")
