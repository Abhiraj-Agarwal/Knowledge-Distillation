# =============================================================================
# mcp_server/server.py
# =============================================================================
# FILE OVERVIEW:
#   MCP (Model Context Protocol) server that exposes your distilled knowledge
#   distillation models as standardized, queryable tools.
#
#   Once running, this server can be connected to any MCP-compatible client
#   (Claude Desktop, Cursor, custom agents) allowing them to:
#     - Query the student model for financial text generation
#     - Compare teacher vs. student outputs side by side
#     - Read current model metrics and configuration
#
# WHAT IS MCP?
#   The Model Context Protocol is an open standard (by Anthropic) for safely
#   connecting AI assistants to external tools and data sources.
#   It uses JSON-RPC 2.0 over stdio (or HTTP) for communication.
#
# RESOURCES EXPOSED (read-only data):
#   knowledge-distillation://metrics
#     → Returns the latest evaluation results (perplexity, speed, compression)
#   knowledge-distillation://config
#     → Returns current model configuration and hyperparameters
#   knowledge-distillation://student-info
#     → Returns student model architecture details
#
# TOOLS EXPOSED (callable actions):
#   generate_financial_text(prompt, max_tokens?)
#     → Generates financial text using the distilled student model
#   compare_teacher_student(prompt, max_tokens?)
#     → Runs same prompt on both models, returns side-by-side comparison
#
# HOW TO RUN:
#   python mcp_server/server.py
#
# HOW TO CONNECT TO CLAUDE DESKTOP:
#   Add to ~/Library/Application Support/Claude/claude_desktop_config.json:
#   {
#     "mcpServers": {
#       "knowledge-distillation": {
#         "command": "python",
#         "args": ["/absolute/path/to/mcp_server/server.py"]
#       }
#     }
#   }
# =============================================================================

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to path so imports work when server.py is run directly
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP

from core.config import cfg
from core.utils  import load_json, get_logger

logger = get_logger("mcp_server")


# =============================================================================
# FASTMCP SERVER INSTANCE
# =============================================================================

mcp = FastMCP(
    name=cfg.MCP_SERVER_NAME,
    instructions=(
        "This MCP server exposes a knowledge-distilled GPT-2 model trained on "
        "financial data. The student model (~45.2M params) was distilled from "
        "GPT-2 Medium (354M params) and is ~7.7x faster. "
        "Available tools: generate financial text, compare teacher vs student. "
        "Available resources: evaluation metrics, configuration."
    ),
)


# =============================================================================
# LAZY MODEL REGISTRY (loads once on first use)
# =============================================================================

_models: dict = {"teacher": None, "student": None, "tokenizer": None, "device": None}

def _load_models_if_needed():
    """Load models lazily to keep server startup instant."""
    if _models["student"] is not None:
        return  # Already loaded

    import torch
    from core.utils  import get_device
    from core.data   import get_tokenizer
    from core.models import load_teacher, load_student_from_ckpt

    device    = get_device()
    tokenizer = get_tokenizer(cfg)

    # Load teacher
    try:
        teacher = load_teacher(device, cfg, verbose=False)
        _models["teacher"] = teacher
    except Exception as e:
        logger.warning(f"Teacher load failed: {e}")

    # Load student from checkpoint
    try:
        student, _ = load_student_from_ckpt(cfg.STUDENT_CHECKPOINT, device, cfg, verbose=False)
        _models["student"]   = student
        _models["tokenizer"] = tokenizer
        _models["device"]    = device
    except SystemExit:
        logger.warning("Student checkpoint not found. Run Phase 5 first.")

    logger.info("Models loaded for MCP server.")


# =============================================================================
# RESOURCES (read-only data)
# =============================================================================

@mcp.resource("knowledge-distillation://metrics")
def get_metrics_resource() -> str:
    """
    Latest evaluation metrics from Phase 6.
    Returns perplexity, inference speed, parameter counts, and compression ratio
    for both the teacher (GPT-2 Medium) and student (distilled) models.
    """
    metrics = load_json(cfg.METRICS_FILE)
    if not metrics:
        return json.dumps({
            "status": "unavailable",
            "message": "Run phase6_evaluation.py to generate metrics.",
        }, indent=2)
    return json.dumps(metrics, indent=2)


@mcp.resource("knowledge-distillation://config")
def get_config_resource() -> str:
    """
    Current training and model configuration.
    Returns all hyperparameters used for knowledge distillation training.
    """
    config_data = {
        "distillation": {
            "temperature": cfg.TEMPERATURE,
            "alpha":       cfg.ALPHA,
            "formula":     f"L = {cfg.ALPHA} × KL(soft) + {1 - cfg.ALPHA} × CE(hard)",
        },
        "training": {
            "learning_rate": cfg.LEARNING_RATE,
            "warmup_steps":  cfg.WARMUP_STEPS,
            "weight_decay":  cfg.WEIGHT_DECAY,
            "num_epochs":    cfg.NUM_EPOCHS,
            "batch_size":    cfg.BATCH_SIZE,
            "max_length":    cfg.MAX_LENGTH,
        },
        "teacher": {
            "model_name":  cfg.TEACHER_MODEL_NAME,
            "n_layer":     24,
            "n_embd":      1024,
            "n_head":      16,
            "parameters":  "354.8M",
        },
        "student": {
            "n_layer":    cfg.STUDENT_N_LAYER,
            "n_embd":     cfg.STUDENT_N_EMBD,
            "n_head":     cfg.STUDENT_N_HEAD,
            "vocab_size": cfg.STUDENT_VOCAB_SIZE,
        },
        "dataset": {
            "name":         cfg.DATASET_NAME,
            "num_samples":  cfg.NUM_SAMPLES,
            "val_split":    cfg.VAL_SPLIT_RATIO,
        },
    }
    return json.dumps(config_data, indent=2)


@mcp.resource("knowledge-distillation://student-info")
def get_student_info_resource() -> str:
    """
    Student model architecture and training summary.
    Describes the distilled model: architecture, training data, and key results.
    """
    info = {
        "model_type": "Custom GPT-2 (Knowledge Distilled)",
        "architecture": {
            "transformer_layers":  cfg.STUDENT_N_LAYER,
            "hidden_dimensions":   cfg.STUDENT_N_EMBD,
            "attention_heads":     cfg.STUDENT_N_HEAD,
            "max_sequence_length": cfg.STUDENT_N_POSITIONS,
            "vocabulary_size":     cfg.STUDENT_VOCAB_SIZE,
            "approximate_params":  "45.2M",
        },
        "training": {
            "teacher_model":     cfg.TEACHER_MODEL_NAME,
            "dataset":           cfg.DATASET_NAME,
            "training_samples":  int(cfg.NUM_SAMPLES * (1 - cfg.VAL_SPLIT_RATIO)),
            "kd_temperature":    cfg.TEMPERATURE,
            "kd_alpha":          cfg.ALPHA,
            "checkpoint_file":   cfg.STUDENT_CHECKPOINT,
        },
        "vs_teacher": {
            "parameter_reduction": "~87%",
            "approximate_speedup": "~7.7x",
            "description": (
                "The student model is ~87% smaller than the teacher (GPT-2 Medium). "
                "It was trained using knowledge distillation — learning to mimic the "
                "teacher's probability distributions over financial text. "
                "The result is a model that retains much of the teacher's knowledge "
                "at a fraction of the size and compute cost."
            ),
        },
    }
    return json.dumps(info, indent=2)


# =============================================================================
# TOOLS (callable actions)
# =============================================================================

@mcp.tool()
def generate_financial_text(
    prompt: str,
    max_tokens: int = 150,
) -> str:
    """
    Generate financial text using the distilled student GPT-2 model (~45.2M params).

    The student model was trained on the Finance-Instruct-500k dataset via
    knowledge distillation from GPT-2 Medium. It generates finance-domain text
    such as investment analysis, financial explanations, and market commentary.

    Args:
        prompt:     The input text to generate from. Can be a question, instruction,
                    or partial sentence for the model to continue.
        max_tokens: Maximum number of new tokens to generate (default: 150, max: 500)

    Returns:
        Generated text continuation from the student model.
        Prefixed with model information for transparency.

    Example:
        generate_financial_text("What are the key factors to consider when evaluating a stock?")
    """
    _load_models_if_needed()

    if _models["student"] is None:
        return (
            "⚠ Student model not available.\n"
            "The checkpoint file was not found. Please run Phase 5 training first:\n"
            "  python phase5_distillation.py\n"
            f"Expected checkpoint: {cfg.STUDENT_CHECKPOINT}"
        )

    max_tokens = min(max_tokens, cfg.MCP_MAX_TOKENS)

    from core.models import generate_text
    generated = generate_text(
        _models["student"],
        _models["tokenizer"],
        prompt,
        max_new_tokens=max_tokens,
        device=_models["device"],
    )

    return (
        f"[Student Model — Custom GPT-2, ~45.2M params, Finance-Distilled]\n"
        f"{'─' * 55}\n"
        f"Prompt: {prompt}\n\n"
        f"Generated:\n{generated}"
    )


@mcp.tool()
def compare_teacher_student(
    prompt: str,
    max_tokens: int = 120,
) -> str:
    """
    Run the same financial prompt through BOTH the teacher (GPT-2 Medium, 354M params)
    and the student (Custom GPT-2, ~45.2M params) models, returning both outputs.

    This is useful for evaluating how much knowledge was successfully transferred
    from teacher to student during distillation training. The student should produce
    similar (though not identical) output to the teacher at ~7.7x less compute.

    Args:
        prompt:     Financial text prompt to generate from
        max_tokens: Maximum new tokens for each model (default: 120)

    Returns:
        Side-by-side formatted comparison of teacher and student outputs,
        including model size information for context.

    Example:
        compare_teacher_student("Explain the concept of compound interest.")
    """
    _load_models_if_needed()

    if _models["student"] is None:
        return "⚠ Student model unavailable. Run Phase 5 training first."

    if _models["teacher"] is None:
        return "⚠ Teacher model unavailable. Check internet connection for model download."

    max_tokens = min(max_tokens, cfg.MCP_MAX_TOKENS)

    from core.models import generate_text
    teacher_out = generate_text(
        _models["teacher"], _models["tokenizer"], prompt,
        max_new_tokens=max_tokens, device=_models["device"]
    )
    student_out = generate_text(
        _models["student"], _models["tokenizer"], prompt,
        max_new_tokens=max_tokens, device=_models["device"]
    )

    return (
        f"Prompt: {prompt}\n\n"
        f"{'═' * 55}\n"
        f"TEACHER — GPT-2 Medium (354M params, pretrained):\n"
        f"{'─' * 55}\n"
        f"{teacher_out}\n\n"
        f"{'═' * 55}\n"
        f"STUDENT — Custom GPT-2 (~45.2M params, distilled):\n"
        f"{'─' * 55}\n"
        f"{student_out}\n\n"
        f"{'═' * 55}\n"
        f"ℹ  Student is ~87% smaller and ~7.7x faster than teacher.\n"
        f"   Similarity in outputs indicates successful knowledge transfer."
    )


# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print(f"  Starting MCP Server: {cfg.MCP_SERVER_NAME}")
    print("=" * 60)
    print("  Resources available:")
    print("    knowledge-distillation://metrics")
    print("    knowledge-distillation://config")
    print("    knowledge-distillation://student-info")
    print("  Tools available:")
    print("    generate_financial_text(prompt, max_tokens?)")
    print("    compare_teacher_student(prompt, max_tokens?)")
    print("=" * 60)
    print("  Waiting for MCP client connection...")
    print("  (Connect via Claude Desktop or any MCP-compatible client)")
    print()

    # Run in stdio mode (default for MCP servers)
    mcp.run(transport="stdio")
