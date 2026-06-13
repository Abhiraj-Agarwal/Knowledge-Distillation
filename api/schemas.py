# =============================================================================
# api/schemas.py
# =============================================================================
# FILE OVERVIEW:
#   Pydantic models for all FastAPI request and response bodies.
#   Pydantic provides automatic validation, serialization, and OpenAPI docs
#   generation for every endpoint.
#
# WHY PYDANTIC SCHEMAS?
#   1. Automatic input validation — wrong types or missing fields return
#      HTTP 422 with a clear error message before your code even runs
#   2. Auto-generates the /docs Swagger UI and /redoc OpenAPI documentation
#   3. Type-safe: IDE gives you autocomplete on request/response fields
#
# SCHEMAS DEFINED:
#   REQUEST MODELS:
#     GenerateRequest  — POST /generate
#     CompareRequest   — POST /compare
#     AskRequest       — POST /ask (RAG)
#     AgentRequest     — POST /agent (LangGraph)
#
#   RESPONSE MODELS:
#     GenerateResponse  — POST /generate
#     CompareResponse   — POST /compare
#     AskResponse       — POST /ask
#     AgentResponse     — POST /agent
#     MetricsResponse   — GET /metrics
#     HealthResponse    — GET /health
# =============================================================================

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# =============================================================================
# REQUEST SCHEMAS
# =============================================================================

class GenerateRequest(BaseModel):
    """Request body for POST /generate — student model text generation."""
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Financial text prompt to generate from",
        examples=["What are the key principles of value investing?"],
    )
    max_tokens: int = Field(
        default=150,
        ge=10,
        le=500,
        description="Maximum number of new tokens to generate",
    )
    temperature: float = Field(
        default=0.8,
        ge=0.1,
        le=2.0,
        description="Sampling temperature (higher = more creative)",
    )


class CompareRequest(BaseModel):
    """Request body for POST /compare — teacher vs student comparison."""
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Prompt to run through both teacher and student models",
        examples=["Explain the concept of compound interest in finance."],
    )
    max_tokens: int = Field(
        default=120,
        ge=10,
        le=400,
        description="Maximum new tokens for each model",
    )


class AskRequest(BaseModel):
    """Request body for POST /ask — RAG-powered Q&A."""
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural language question about finance or the KD experiment",
        examples=["What is the perplexity of the distilled student model?"],
    )
    include_sources: bool = Field(
        default=True,
        description="Whether to include retrieved source documents in the response",
    )


class AgentRequest(BaseModel):
    """Request body for POST /agent — LangGraph multi-step agent."""
    query: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Query for the LangGraph agent (auto-routes to best tool)",
        examples=["Compare teacher and student on explaining ETFs."],
    )


# =============================================================================
# RESPONSE SCHEMAS
# =============================================================================

class GenerateResponse(BaseModel):
    """Response from POST /generate."""
    model:        str = Field(description="Model used for generation")
    prompt:       str = Field(description="Input prompt")
    generated:    str = Field(description="Generated text")
    num_tokens:   int = Field(description="Approximate number of generated tokens")


class SourceDocument(BaseModel):
    """A single retrieved source document (used in AskResponse)."""
    source:          str = Field(description="Source category")
    topic:           str = Field(description="Document topic")
    content_preview: str = Field(description="First 150 chars of retrieved content")


class CompareResponse(BaseModel):
    """Response from POST /compare."""
    prompt:         str = Field(description="Input prompt")
    teacher_output: str = Field(description="GPT-2 Medium output")
    student_output: str = Field(description="Distilled student output")
    teacher_info:   dict = Field(description="Teacher model info")
    student_info:   dict = Field(description="Student model info")


class AskResponse(BaseModel):
    """Response from POST /ask (RAG)."""
    question:    str                    = Field(description="Original question")
    answer:      str                    = Field(description="RAG-grounded answer from Gemini")
    sources:     list[SourceDocument]   = Field(description="Retrieved source documents")
    num_sources: int                    = Field(description="Number of retrieved chunks")


class AgentResponse(BaseModel):
    """Response from POST /agent (LangGraph)."""
    query:       str = Field(description="Original query")
    intent:      str = Field(description="Classified intent")
    response:    str = Field(description="Final agent response")


class ModelInfo(BaseModel):
    """Performance metrics for a single model."""
    model_name:    str   = Field(description="Model identifier")
    parameters_M:  float = Field(description="Parameter count in millions")
    disk_size_mb:  float = Field(description="Disk size in megabytes")
    perplexity:    float = Field(description="Language model perplexity (lower is better)")
    latency_ms:    float = Field(description="Average forward pass latency in milliseconds")
    ms_per_token:  float = Field(description="Milliseconds per token")


class ComparisonInfo(BaseModel):
    """Comparison metrics between teacher and student."""
    compression_pct: float = Field(description="Percentage fewer parameters in student")
    speedup_x:       float = Field(description="How many times faster the student is")
    ppl_ratio:       Optional[float] = Field(description="Student/teacher perplexity ratio")
    param_ratio:     float = Field(description="Teacher/student parameter ratio")


class MetricsResponse(BaseModel):
    """Response from GET /metrics — full evaluation results."""
    evaluation_timestamp: str            = Field(description="When evaluation was last run")
    teacher:              ModelInfo      = Field(description="Teacher model metrics")
    student:              ModelInfo      = Field(description="Student model metrics")
    comparison:           ComparisonInfo = Field(description="Comparative analysis")
    status:               str            = Field(default="ok")


class HealthResponse(BaseModel):
    """Response from GET /health — server health check."""
    status:           str  = Field(description="'healthy' or 'degraded'")
    student_loaded:   bool = Field(description="Whether student model is in memory")
    teacher_loaded:   bool = Field(description="Whether teacher model is in memory")
    rag_available:    bool = Field(description="Whether RAG chain is available")
    metrics_available: bool = Field(description="Whether evaluation metrics exist")
    api_version:      str  = Field(description="API version string")
