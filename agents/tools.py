# =============================================================================
# agents/tools.py
# =============================================================================
# FILE OVERVIEW:
#   LangChain tool definitions for the LangGraph agent.
#   Each tool is a function decorated with @tool that the agent can invoke.
#
# TOOLS DEFINED:
#   generate_financial_text()  — Run student model inference on a prompt
#   compare_teacher_student()  — Run same prompt on both models, return both
#   get_model_metrics()        — Fetch evaluation metrics from results.json
#   search_knowledge_base()    — Semantic search over the RAG vector store
#
# WHY TOOLS?
#   LangGraph agents use tools as atomic, typed "actions" that the reasoning
#   graph can invoke. Each tool has:
#     - A name (how the agent refers to it)
#     - A docstring (tells the LLM what it does and when to use it)
#     - Typed inputs/outputs (so the agent knows what to pass)
#
# LAZY LOADING:
#   Models and vector stores are loaded lazily (on first tool call) to avoid
#   loading GPUs/embeddings when the agent is just being initialized.
#   This makes startup fast and only uses resources when actually needed.
#
# USAGE:
#   from agents.tools import get_all_tools
#   tools = get_all_tools(cfg)
# =============================================================================

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from langchain.tools import tool

from core.config import Config, cfg
from core.utils  import load_json


# =============================================================================
# LAZY MODEL + VECTORSTORE REGISTRY
# =============================================================================
# We store loaded models in module-level variables so they're loaded once
# and reused across all tool calls. This avoids reloading 1.4GB models
# every single tool invocation.

_registry: dict = {
    "teacher":     None,
    "student":     None,
    "tokenizer":   None,
    "device":      None,
    "vectorstore": None,
    "rag_chain":   None,
}


def initialize_tools(
    teacher=None,
    student=None,
    tokenizer=None,
    device=None,
    cfg: Config = cfg,
) -> None:
    """
    Pre-load models into the registry so tools can use them immediately.

    Call this once at agent startup. If not called, tools will attempt to
    load models lazily on first use.

    Args:
        teacher:   Loaded teacher model (or None to load lazily)
        student:   Loaded student model (or None to load lazily)
        tokenizer: Loaded tokenizer (or None to load lazily)
        device:    torch.device (or None to auto-detect)
        cfg:       Project configuration
    """
    _registry["teacher"]   = teacher
    _registry["student"]   = student
    _registry["tokenizer"] = tokenizer
    _registry["device"]    = device
    _registry["cfg"]       = cfg


def _ensure_models_loaded():
    """Load models lazily if not already in registry."""
    if _registry["student"] is None:
        import torch
        from core.utils  import get_device
        from core.data   import get_tokenizer
        from core.models import load_teacher, load_student_from_ckpt

        device    = get_device()
        tokenizer = get_tokenizer()

        teacher, _ = None, None
        try:
            teacher = load_teacher(device, verbose=False)
        except Exception:
            pass  # Teacher loading failed — some tools will still work

        try:
            student, _ = load_student_from_ckpt(cfg.STUDENT_CHECKPOINT, device, verbose=False)
        except SystemExit:
            student = None  # No checkpoint yet

        _registry.update({
            "teacher":   teacher,
            "student":   student,
            "tokenizer": tokenizer,
            "device":    device,
        })


def _ensure_rag_loaded():
    """Load RAG chain lazily if not already in registry."""
    if _registry["rag_chain"] is None:
        from rag.rag_pipeline import build_rag_chain
        try:
            _registry["rag_chain"] = build_rag_chain(cfg)
        except ValueError as e:
            _registry["rag_chain"] = None
            print(f"  ⚠ RAG chain not available: {e}")


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

@tool
def generate_financial_text(prompt: str) -> str:
    """
    Generate financial text using the distilled student model (GPT-2, ~45.2M params).

    Use this tool when the user wants to:
      - Generate financial advice or analysis text
      - See what the student model produces given a financial prompt
      - Test the student model's language generation ability

    Args:
        prompt: A financial question, instruction, or text to continue

    Returns:
        Generated text continuation from the student model
    """
    _ensure_models_loaded()
    student   = _registry["student"]
    tokenizer = _registry["tokenizer"]
    device    = _registry["device"]

    if student is None:
        return "Student model not available. Run Phase 5 training first to generate a checkpoint."

    from core.models import generate_text
    generated = generate_text(student, tokenizer, prompt, max_new_tokens=150, device=device)
    return f"[Student Model Output]\n{generated}"


@tool
def compare_teacher_student(prompt: str) -> str:
    """
    Run the same financial prompt through BOTH the teacher (GPT-2 Medium, 354M params)
    and the student (Custom GPT-2, ~45.2M params), returning both outputs side by side.

    Use this tool when the user wants to:
      - Compare the quality difference between teacher and student
      - See how much knowledge was successfully distilled
      - Evaluate the trade-off between model size and output quality

    Args:
        prompt: A financial question or text to generate from

    Returns:
        Formatted comparison showing teacher output and student output
    """
    _ensure_models_loaded()
    teacher   = _registry["teacher"]
    student   = _registry["student"]
    tokenizer = _registry["tokenizer"]
    device    = _registry["device"]

    if student is None:
        return "Student model not available. Run Phase 5 training first."
    if teacher is None:
        return "Teacher model not available. Check internet connection for model download."

    from core.models import generate_text
    teacher_out = generate_text(teacher, tokenizer, prompt, max_new_tokens=120, device=device)
    student_out = generate_text(student, tokenizer, prompt, max_new_tokens=120, device=device)

    return (
        f"PROMPT: {prompt}\n\n"
        f"{'─' * 50}\n"
        f"[Teacher — GPT-2 Medium, 354M params]\n{teacher_out}\n\n"
        f"{'─' * 50}\n"
        f"[Student — Custom GPT-2, ~45.2M params]\n{student_out}\n"
    )


@tool
def get_model_metrics() -> str:
    """
    Retrieve the latest evaluation metrics comparing the teacher and student models.
    Includes: perplexity, inference latency, parameter count, and compression ratio.

    Use this tool when the user asks about:
      - Model performance numbers (perplexity, speed, size)
      - How much faster or smaller the student is vs teacher
      - Whether training was successful

    Returns:
        Formatted metrics summary from the latest evaluation run
    """
    metrics = load_json(cfg.METRICS_FILE)
    if not metrics:
        return (
            "No evaluation metrics found. Run Phase 6 (python phase6_evaluation.py) "
            "to generate results.json."
        )

    teacher = metrics.get("teacher", {})
    student = metrics.get("student", {})
    compare = metrics.get("comparison", {})
    ts      = metrics.get("evaluation_timestamp", "unknown")

    return (
        f"Evaluation Results (as of {ts}):\n\n"
        f"Teacher (GPT-2 Medium):\n"
        f"  Parameters   : {teacher.get('parameters_M', '?')}M\n"
        f"  Perplexity   : {teacher.get('perplexity', '?')}\n"
        f"  Latency      : {teacher.get('latency_ms', '?')} ms/forward\n"
        f"  Disk size    : {teacher.get('disk_size_mb', '?')} MB\n\n"
        f"Student (Custom GPT-2, distilled):\n"
        f"  Parameters   : {student.get('parameters_M', '?')}M\n"
        f"  Perplexity   : {student.get('perplexity', '?')}\n"
        f"  Latency      : {student.get('latency_ms', '?')} ms/forward\n"
        f"  Disk size    : {student.get('disk_size_mb', '?')} MB\n\n"
        f"Comparison:\n"
        f"  Speedup      : {compare.get('speedup_x', '?')}x faster\n"
        f"  Compression  : {compare.get('compression_pct', '?')}% fewer parameters\n"
        f"  PPL ratio    : {compare.get('ppl_ratio', '?')} (student/teacher)\n"
        f"  Param ratio  : {compare.get('param_ratio', '?')}x (teacher/student)"
    )


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the RAG knowledge base for information relevant to the query.
    The knowledge base contains:
      - Financial concepts and Q&A from Finance-Instruct-500k
      - Knowledge distillation theory (KD loss, temperature, dark knowledge)
      - Model architecture details (teacher: GPT-2 Medium, student: Custom GPT-2)
      - Training configuration and results

    Use this tool when the user asks about:
      - Finance concepts (stocks, P/E ratios, portfolio management, etc.)
      - Knowledge distillation methodology
      - Specific experiment configuration or results
      - Model architecture details

    Args:
        query: A natural language search query

    Returns:
        Retrieved relevant text chunks from the knowledge base
    """
    _ensure_rag_loaded()
    if _registry["rag_chain"] is None:
        return "Knowledge base not available. Check GOOGLE_API_KEY in .env file."

    from rag.rag_pipeline import ask_rag
    result = ask_rag(_registry["rag_chain"], query)
    return result["answer"]


# =============================================================================
# TOOL REGISTRY
# =============================================================================

def get_all_tools() -> list:
    """
    Return the list of all available LangChain tools for the agent.
    Call this to pass tools to the LangGraph agent or LangChain agent.
    """
    return [
        generate_financial_text,
        compare_teacher_student,
        get_model_metrics,
        search_knowledge_base,
    ]
