# =============================================================================
# core/models.py
# =============================================================================
# PURPOSE:
#   Defines, loads, and manages the Teacher and Student models.
#   The Teacher is GPT-2 Medium (354M params, pretrained, frozen).
#   The Student is a custom smaller GPT-2 (~45.2M params, randomly initialized,
#   trained via knowledge distillation in Phase 5).
#
# KEY FUNCTIONS:
#   - load_teacher()         : Load GPT-2 Medium, freeze, put in eval mode
#   - build_student()        : Create student from config (random weights)
#   - load_student_from_ckpt(): Resume student from saved checkpoint
#   - generate_text()        : Autoregressive text generation from either model
#
# USAGE:
#   from core.models import load_teacher, build_student, load_student_from_ckpt
#   teacher = load_teacher(device)
#   student = build_student(device)
#   student, meta = load_student_from_ckpt("best_student_checkpoint.pt", device)
# =============================================================================

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

from core.config import Config, cfg
from core.utils import count_parameters, print_model_summary


# =============================================================================
# TEACHER MODEL
# =============================================================================

def load_teacher(
    device: torch.device,
    cfg: Config = cfg,
    verbose: bool = True,
) -> GPT2LMHeadModel:
    """
    Load GPT-2 Medium as the frozen teacher model.

    The teacher is pretrained by OpenAI on 40GB of internet text.
    We NEVER update its weights — it only runs forward passes to provide
    "soft targets" (logit distributions) that guide the student.

    Steps:
      1. Download/load from HuggingFace cache (~1.4 GB first run)
      2. Freeze ALL parameters (requires_grad = False)
      3. Move to device (GPU/CPU)
      4. Set to eval() mode (disables dropout for deterministic outputs)

    Args:
        device:  Compute device (cuda or cpu)
        cfg:     Project config
        verbose: Print summary info

    Returns:
        GPT2LMHeadModel: Frozen teacher model in eval mode
    """
    if verbose:
        print(f"\n  Loading teacher: {cfg.TEACHER_MODEL_NAME}")
        print("  (First run: ~1.4 GB download. Future runs: instant from cache.)")

    teacher = GPT2LMHeadModel.from_pretrained(cfg.TEACHER_MODEL_NAME)

    # Freeze ALL parameters — teacher never learns, only guides
    for param in teacher.parameters():
        param.requires_grad = False

    # Move to target device BEFORE eval() for efficiency
    teacher = teacher.to(device)

    # eval() disables dropout → deterministic, stable soft targets
    teacher.eval()

    if verbose:
        total, trainable = count_parameters(teacher)
        print(f"  ✅ Teacher loaded.")
        print(f"     Parameters : {total:,}  ({total/1e6:.1f}M)  ← all frozen")
        print(f"     Device     : {next(teacher.parameters()).device}")
        print(f"     Mode       : eval()  (dropout disabled)")

    return teacher


# =============================================================================
# STUDENT MODEL — from scratch (random weights)
# =============================================================================

def build_student(
    device: torch.device,
    cfg: Config = cfg,
    verbose: bool = True,
) -> GPT2LMHeadModel:
    """
    Build the student model from scratch with random weights.

    Uses a custom GPT2Config with fewer layers and narrower hidden dimensions
    than the teacher. The student starts knowing nothing — knowledge distillation
    in Phase 5 will train it to mimic the teacher's output distributions.

    Student architecture vs Teacher (GPT-2 Medium):
      n_layer:  6   vs  24    (1/4 the depth)
      n_head:   8   vs  16    (1/2 the heads)
      n_embd:  512  vs 1024   (1/2 the width)
      vocab:  50257 = 50257   (SAME — must match for logit comparison!)

    Args:
        device:  Compute device
        cfg:     Project config
        verbose: Print summary

    Returns:
        GPT2LMHeadModel: Student in train() mode with random weights
    """
    if verbose:
        print("\n  Building student model (random weights — no download needed)...")

    student_config = GPT2Config(**cfg.student_config_dict)
    # GPT2LMHeadModel(config) instantiates the model with random weights
    # (small Gaussian ~0.02 std). No internet download — all local.
    student = GPT2LMHeadModel(student_config)

    # Move to device BEFORE setting mode
    student = student.to(device)

    # train() enables dropout → acts as regularisation during distillation
    student.train()

    if verbose:
        total, trainable = count_parameters(student)
        teacher_params = 354_823_168   # GPT-2 Medium reference
        compression = (1 - total / teacher_params) * 100
        print(f"  ✅ Student built.")
        print(f"     Parameters : {total:,}  ({total/1e6:.1f}M)  ← all trainable")
        print(f"     Compression: {compression:.1f}% fewer params than teacher")
        print(f"     Device     : {next(student.parameters()).device}")
        print(f"     Mode       : train()  (dropout active)")

    return student


# =============================================================================
# STUDENT MODEL — resume from checkpoint
# =============================================================================

def load_student_from_ckpt(
    checkpoint_path: str,
    device: torch.device,
    cfg: Config = cfg,
    verbose: bool = True,
) -> tuple[GPT2LMHeadModel, dict]:
    """
    Load a student model from a saved checkpoint (.pt file).

    The checkpoint contains:
      - model_state_dict    : Trained weights
      - student_config      : Architecture dict (so we don't hardcode it here)
      - optimizer_state_dict: For resuming training
      - epoch, global_step  : Training progress
      - val_loss, val_perplexity: Best validation metrics

    Args:
        checkpoint_path: Path to the .pt checkpoint file
        device:          Target compute device
        cfg:             Project config
        verbose:         Print checkpoint metadata

    Returns:
        tuple: (student_model in eval mode, checkpoint_metadata dict)

    Raises:
        SystemExit: If checkpoint file is not found
    """
    if not Path(checkpoint_path).exists():
        print(f"\n  ✗  Checkpoint not found: {checkpoint_path}")
        print("     Run Phase 5 (distillation training) first.")
        sys.exit(1)

    # weights_only=False is required because we saved non-tensor data (dicts)
    # This is safe since we control the checkpoint files ourselves
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct student architecture from saved config
    student_config = GPT2Config(**checkpoint["student_config"])
    student = GPT2LMHeadModel(student_config)
    student.load_state_dict(checkpoint["model_state_dict"])
    student = student.to(device)
    student.eval()   # Evaluation mode for inference

    metadata = {
        "epoch":          checkpoint.get("epoch", "?"),
        "global_step":    checkpoint.get("global_step", "?"),
        "val_loss":       checkpoint.get("val_loss", float("nan")),
        "val_perplexity": checkpoint.get("val_perplexity", float("nan")),
    }

    if verbose:
        total, _ = count_parameters(student)
        ckpt_size = Path(checkpoint_path).stat().st_size / (1024 ** 2)
        print(f"\n  ✅ Student loaded from checkpoint: {checkpoint_path}")
        print(f"     Trained epoch  : {metadata['epoch']}")
        print(f"     Val loss       : {metadata['val_loss']:.4f}")
        print(f"     Val perplexity : {metadata['val_perplexity']:.2f}")
        print(f"     Parameters     : {total:,}  ({total/1e6:.1f}M)")
        print(f"     Checkpoint size: {ckpt_size:.1f} MB")
        print(f"     Device         : {next(student.parameters()).device}")

    return student, metadata


# =============================================================================
# TEXT GENERATION (for inference endpoints + MCP tools)
# =============================================================================

def generate_text(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.8,
    top_p: float = 0.9,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generate text autoregressively from a given prompt.

    Uses nucleus sampling (top_p) for diverse but coherent output.
    This function is used by:
      - MCP tools (expose student/teacher inference)
      - FastAPI /generate endpoint
      - LangGraph agent inference node

    Args:
        model:          GPT2LMHeadModel (teacher or student, in eval mode)
        tokenizer:      GPT2Tokenizer
        prompt:         Text prompt to condition generation on
        max_new_tokens: Maximum number of tokens to generate
        temperature:    Sampling temperature (higher = more random)
        top_p:          Nucleus sampling probability threshold
        device:         Compute device (inferred from model if None)

    Returns:
        str: Generated text (prompt + continuation)
    """
    if device is None:
        device = next(model.parameters()).device

    # Tokenize the prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    model.eval()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,           # Enable sampling (vs. greedy decoding)
            temperature=temperature,  # Controls randomness
            top_p=top_p,              # Nucleus sampling
            pad_token_id=tokenizer.eos_token_id,   # Suppress "pad_token_id unset" warning
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (not the prompt)
    generated_ids = output_ids[0][input_ids.shape[-1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return generated_text.strip()


def compare_models(
    teacher: GPT2LMHeadModel,
    student: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    device: Optional[torch.device] = None,
) -> dict[str, str]:
    """
    Run the same prompt through both teacher and student, returning both outputs.

    Used by:
      - MCP compare_teacher_student tool
      - FastAPI /compare endpoint
      - Streamlit comparison panel

    Args:
        teacher: Frozen teacher model
        student: Trained student model
        tokenizer: Shared tokenizer
        prompt: Input prompt
        max_new_tokens: Max new tokens to generate
        device: Compute device

    Returns:
        dict: {"prompt": ..., "teacher_output": ..., "student_output": ...}
    """
    if device is None:
        device = next(teacher.parameters()).device

    teacher_out = generate_text(teacher, tokenizer, prompt, max_new_tokens, device=device)
    student_out = generate_text(student, tokenizer, prompt, max_new_tokens, device=device)

    return {
        "prompt":         prompt,
        "teacher_output": teacher_out,
        "student_output": student_out,
    }
