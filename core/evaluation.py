# =============================================================================
# core/evaluation.py
# =============================================================================
# PURPOSE:
#   Comprehensive evaluation of teacher vs. student model performance.
#   Measures language quality (perplexity), inference speed (latency),
#   and model size (parameters, disk size). Generates publication-quality
#   dark-themed charts and exports all metrics to JSON for RAG indexing.
#
# KEY FUNCTIONS:
#   compute_perplexity()    : Measure per-token CE loss → perplexity
#   measure_latency()       : Benchmark forward-pass inference time
#   run_full_evaluation()   : Run all benchmarks, save charts + metrics JSON
#
# CHART MANAGEMENT:
#   Old PNG files are DELETED before new ones are saved (save_plot() in utils.py).
#   This ensures evaluation_accuracy.png and evaluation_speed.png are always
#   the latest results.
#
# USAGE:
#   from core.evaluation import run_full_evaluation
#   results = run_full_evaluation(teacher, student, val_loader, tokenizer, cfg)
#
# OUTPUT FILES:
#   outputs/plots/evaluation_accuracy.png  ← perplexity comparison chart
#   outputs/plots/evaluation_speed.png     ← latency + model size chart
#   outputs/results.json                   ← all metrics in structured format
# =============================================================================

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from core.config import Config, cfg
from core.utils import (
    apply_dark_theme,
    CHART_COLORS,
    count_parameters,
    get_logger,
    save_json,
    save_plot,
)


# =============================================================================
# STEP 1: Compute Perplexity
# =============================================================================

def compute_perplexity(
    model:      GPT2LMHeadModel,
    val_loader: DataLoader,
    tokenizer:  GPT2Tokenizer,
    device:     torch.device,
    n_batches:  int,
    label:      str = "model",
) -> tuple[float, float]:
    """
    Compute perplexity of a language model on the validation set.

    Perplexity = exp(mean cross-entropy loss per token).
    A perfect model has PPL=1; a random model has PPL≈vocab_size (50257).
    Lower is better.

    We compute token-level CE loss (not batch-level) for accuracy:
      - Sum CE loss × n_real_tokens across batches
      - Divide by total real (non-padding) tokens
      - Exponentiate → perplexity

    Args:
        model:      Model to evaluate (teacher or student)
        val_loader: Validation DataLoader
        tokenizer:  Tokenizer (for pad_token_id)
        device:     Compute device
        n_batches:  How many batches to evaluate on
        label:      Display label for progress bar

    Returns:
        tuple: (perplexity, avg_ce_loss)
    """
    model.eval()
    total_ce_sum = 0.0
    total_tokens = 0

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break

            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)

            outputs = model(input_ids)
            logits  = outputs.logits

            # Shift for causal LM: predict token[i+1] from token[i]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            # Token-level CE loss (reduction="sum" → total loss, not averaged)
            # This lets us compute the correct per-token average across variable
            # numbers of real tokens (non-padding) per batch
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=tokenizer.pad_token_id,
                reduction="sum",
            )

            # Count non-padding tokens only
            n_real_tokens = (shift_labels != tokenizer.pad_token_id).sum().item()

            total_ce_sum += loss_sum.item()
            total_tokens += n_real_tokens

            # Progress update (overwrite same line)
            sys.stdout.write(f"\r    [{label}] batch {i+1}/{n_batches}  ")
            sys.stdout.flush()

    print()  # Newline after progress bar

    avg_ce     = total_ce_sum / max(total_tokens, 1)
    perplexity = math.exp(min(avg_ce, 20.0))   # Cap at e^20 ≈ 485M to prevent overflow
    return perplexity, avg_ce


# =============================================================================
# STEP 2: Measure Inference Latency
# =============================================================================

def measure_latency(
    model:        GPT2LMHeadModel,
    dummy_input:  torch.Tensor,
    max_length:   int,
    n_runs:       int = 50,
    warmup_runs:  int = 5,
) -> tuple[float, float]:
    """
    Measure average forward-pass latency of a model.

    Runs the model n_runs times on a dummy input, discarding the first
    warmup_runs results (which include JIT compilation and cache warmup).

    GPU synchronisation (torch.cuda.synchronize()) is called before and
    after each timing measurement to ensure accurate GPU timing.

    Args:
        model:       Model to benchmark
        dummy_input: Tensor of shape (1, max_length) with random token IDs
        max_length:  Sequence length (for per-token ms calculation)
        n_runs:      Number of timed forward passes
        warmup_runs: Number of initial passes to discard (warmup)

    Returns:
        tuple: (avg_ms_per_forward_pass, avg_ms_per_token)
    """
    device = dummy_input.device
    times  = []

    model.eval()
    with torch.no_grad():
        for i in range(n_runs + warmup_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()   # Wait for GPU ops to complete

            t0 = time.perf_counter()
            _  = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()

            t1 = time.perf_counter()

            if i >= warmup_runs:   # Only record after warmup
                times.append((t1 - t0) * 1000)   # ms

    avg_ms       = float(np.mean(times))
    ms_per_token = avg_ms / max_length
    return avg_ms, ms_per_token


# =============================================================================
# STEP 3: Chart 1 — Perplexity Comparison
# =============================================================================

def plot_accuracy_chart(
    teacher_ppl:    float,
    student_ppl:    float,
    teacher_params: int,
    student_params: int,
    cfg:            Config = cfg,
) -> plt.Figure:
    """
    Generate a bar chart comparing teacher vs student perplexity.

    Lower perplexity = better language quality.
    Uses log scale since teacher and student perplexities may differ by orders
    of magnitude (especially after limited training).

    Args:
        teacher_ppl:    Teacher perplexity
        student_ppl:    Student perplexity
        teacher_params: Teacher parameter count
        student_params: Student parameter count
        cfg:            Project config

    Returns:
        matplotlib.Figure
    """
    c = CHART_COLORS
    apply_dark_theme()

    fig, ax = plt.subplots(figsize=(9, 6), facecolor=c["bg"])
    fig.patch.set_facecolor(c["bg"])

    models     = ["Teacher\n(GPT-2 Medium)", "Student\n(Custom GPT-2)"]
    ppl_values = [teacher_ppl, student_ppl]
    colors     = [c["teacher"], c["student"]]
    bar_width  = 0.45
    x_pos      = [0.3, 1.1]

    bars = ax.bar(
        x_pos, ppl_values,
        width=bar_width, color=colors,
        edgecolor="none", zorder=3,
    )

    # Perplexity labels on top of each bar
    for bar, val in zip(bars, ppl_values):
        label = f"{val:,.1f}" if val < 1_000 else f"{val:,.0f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.05,
            label,
            ha="center", va="bottom",
            fontsize=13, fontweight="bold", color=c["text"],
        )

    # Parameter count inside each bar
    param_labels = [
        f"{teacher_params/1e6:.1f}M params",
        f"{student_params/1e6:.1f}M params",
    ]
    for bar, plabel in zip(bars, param_labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 0.05,
            plabel,
            ha="center", va="bottom",
            fontsize=9, color=c["bg"], fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_ylabel("Perplexity  (log scale, lower = better)", fontsize=11, labelpad=10)
    ax.set_title(
        "Language Quality: Teacher vs Student\n"
        "Knowledge Distillation — Finance Domain",
        fontsize=14, fontweight="bold", pad=18, color=c["text"],
    )
    ax.set_xlim(-0.1, 1.5)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    # Annotation note
    training_note = (
        "⚠ Student trained on 5 batches only (LOCAL_TEST)\n"
        "  Run full Phase 5 on GPU for realistic student PPL."
        if student_ppl > 1_000
        else f"Student is {student_ppl/teacher_ppl:.1f}x teacher perplexity after full training."
    )
    ax.text(
        0.98, 0.97, training_note,
        transform=ax.transAxes,
        ha="right", va="top", fontsize=8,
        color="#AAAAAA",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=c["bg"], edgecolor=c["edge"], alpha=0.8),
    )

    # Legend
    legend_patches = [
        mpatches.Patch(color=c["teacher"], label=f"Teacher — PPL {teacher_ppl:.1f}"),
        mpatches.Patch(color=c["student"], label=f"Student — PPL {student_ppl:.1f}"),
    ]
    ax.legend(handles=legend_patches, loc="upper left", framealpha=0.3, fontsize=10)

    plt.tight_layout(pad=1.5)
    return fig


# =============================================================================
# STEP 4: Chart 2 — Speed + Model Size
# =============================================================================

def plot_speed_chart(
    teacher_ms:     float,
    student_ms:     float,
    teacher_ms_tok: float,
    student_ms_tok: float,
    teacher_params: int,
    student_params: int,
    teacher_disk_mb: float,
    student_disk_mb: float,
    cfg: Config = cfg,
) -> plt.Figure:
    """
    Generate a 2-panel chart: (1) forward-pass latency, (2) per-token latency.
    Also shows compression stats as a text annotation.

    Args:
        teacher_ms:      Teacher avg ms per forward pass
        student_ms:      Student avg ms per forward pass
        teacher_ms_tok:  Teacher avg ms per token
        student_ms_tok:  Student avg ms per token
        teacher_params:  Teacher parameter count
        student_params:  Student parameter count
        teacher_disk_mb: Teacher disk size in MB
        student_disk_mb: Student checkpoint size in MB
        cfg:             Project config

    Returns:
        matplotlib.Figure
    """
    c = CHART_COLORS
    apply_dark_theme()

    speedup     = teacher_ms / student_ms if student_ms > 0 else 0
    compression = (1 - student_params / teacher_params) * 100

    models    = ["Teacher\n(GPT-2 Medium)", "Student\n(Custom GPT-2)"]
    colors    = [c["teacher"], c["student"]]
    bar_width = 0.45
    x_pos     = [0.3, 1.1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor=c["bg"])
    fig.patch.set_facecolor(c["bg"])
    fig.suptitle(
        "Inference Speed: Teacher vs Student\n"
        "Knowledge Distillation — Finance Domain",
        fontsize=14, fontweight="bold", color=c["text"], y=1.01,
    )

    # ── Panel 1: Total latency ─────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(c["panel"])
    b1 = ax1.bar(x_pos, [teacher_ms, student_ms], width=bar_width, color=colors, edgecolor="none", zorder=3)

    for bar, val in zip(b1, [teacher_ms, student_ms]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(teacher_ms, student_ms) * 0.015,
            f"{val:.1f} ms",
            ha="center", va="bottom", fontsize=12, fontweight="bold", color=c["text"],
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models, fontsize=11)
    ax1.set_ylabel("Milliseconds per forward pass  (lower = faster)", fontsize=10, labelpad=10)
    ax1.set_title("Total Forward Pass Time", fontsize=12, pad=10, color=c["text"])
    ax1.set_xlim(-0.1, 1.5)
    ax1.yaxis.grid(True, zorder=0); ax1.set_axisbelow(True)

    # Speedup badge
    ax1.text(
        0.5, 0.92, f"Student is {speedup:.2f}x faster",
        transform=ax1.transAxes, ha="center", fontsize=11,
        color=c["accent"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=c["bg"], edgecolor=c["accent"], alpha=0.7),
    )

    # ── Panel 2: Per-token latency ─────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(c["panel"])
    b2 = ax2.bar(x_pos, [teacher_ms_tok, student_ms_tok], width=bar_width, color=colors, edgecolor="none", zorder=3)

    for bar, val in zip(b2, [teacher_ms_tok, student_ms_tok]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(teacher_ms_tok, student_ms_tok) * 0.015,
            f"{val:.3f} ms",
            ha="center", va="bottom", fontsize=12, fontweight="bold", color=c["text"],
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models, fontsize=11)
    ax2.set_ylabel("Milliseconds per token  (lower = faster)", fontsize=10, labelpad=10)
    ax2.set_title("Per-Token Latency", fontsize=12, pad=10, color=c["text"])
    ax2.set_xlim(-0.1, 1.5)
    ax2.yaxis.grid(True, zorder=0); ax2.set_axisbelow(True)

    # Stats annotation
    stats_text = (
        f"Teacher: {teacher_params/1e6:.1f}M params  |  {teacher_disk_mb:.0f} MB\n"
        f"Student: {student_params/1e6:.1f}M params  |  {student_disk_mb:.0f} MB\n"
        f"Compression: {compression:.1f}% fewer parameters"
    )
    ax2.text(
        0.5, -0.20, stats_text,
        transform=ax2.transAxes, ha="center", va="top",
        fontsize=9, color="#AAAAAA",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=c["bg"], edgecolor=c["edge"], alpha=0.8),
    )

    # Shared legend
    legend_patches = [
        mpatches.Patch(color=c["teacher"], label="Teacher (GPT-2 Medium)"),
        mpatches.Patch(color=c["student"], label="Student (Custom GPT-2)"),
    ]
    fig.legend(
        handles=legend_patches, loc="lower center",
        ncol=2, fontsize=10, framealpha=0.3,
        bbox_to_anchor=(0.5, -0.08),
    )

    plt.tight_layout(pad=2.0)
    return fig


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def run_full_evaluation(
    teacher:    GPT2LMHeadModel,
    student:    GPT2LMHeadModel,
    val_loader: DataLoader,
    tokenizer:  GPT2Tokenizer,
    student_checkpoint_path: str,
    cfg:        Config = cfg,
) -> dict:
    """
    Run the complete evaluation pipeline.

    Steps:
      1. Count parameters and disk sizes
      2. Compute perplexity for both models
      3. Measure inference latency for both models
      4. Print comparison table
      5. Generate and SAVE both charts (old files deleted first)
      6. Export all metrics to results.json

    Args:
        teacher:                  Frozen teacher model
        student:                  Trained student model (from checkpoint)
        val_loader:               Validation DataLoader
        tokenizer:                GPT-2 tokenizer
        student_checkpoint_path:  Path to .pt checkpoint (for disk size)
        cfg:                      Project config

    Returns:
        dict: All evaluation metrics (also saved to outputs/results.json)
    """
    logger = get_logger("evaluation", cfg.LOGS_DIR)
    device = next(teacher.parameters()).device

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION — Teacher vs Student")
    logger.info("=" * 60)

    # ── Step 1: Parameter counts ──────────────────────────────────────────────
    teacher_params   = sum(p.numel() for p in teacher.parameters())
    student_params   = sum(p.numel() for p in student.parameters())
    teacher_disk_mb  = sum(p.numel() * p.element_size() for p in teacher.parameters()) / (1024 ** 2)
    student_disk_mb  = float(Path(student_checkpoint_path).stat().st_size / (1024 ** 2)) if Path(student_checkpoint_path).exists() else 0.0
    compression      = (1 - student_params / teacher_params) * 100

    # ── Step 2: Perplexity ────────────────────────────────────────────────────
    logger.info("\n  Computing perplexity...")
    teacher_ppl, teacher_ce = compute_perplexity(
        teacher, val_loader, tokenizer, device, cfg.NUM_VAL_BATCHES, "Teacher"
    )
    student_ppl, student_ce = compute_perplexity(
        student, val_loader, tokenizer, device, cfg.NUM_VAL_BATCHES, "Student"
    )
    logger.info(f"  Teacher PPL: {teacher_ppl:.2f}  (CE={teacher_ce:.4f})")
    logger.info(f"  Student PPL: {student_ppl:.2f}  (CE={student_ce:.4f})")

    # ── Step 3: Latency ───────────────────────────────────────────────────────
    logger.info("\n  Measuring inference latency...")
    dummy_input = torch.randint(0, 50257, (1, cfg.MAX_LENGTH)).to(device)

    teacher_ms, teacher_ms_tok = measure_latency(teacher, dummy_input, cfg.MAX_LENGTH, cfg.NUM_LATENCY_RUNS, cfg.LATENCY_WARMUP)
    student_ms, student_ms_tok = measure_latency(student, dummy_input, cfg.MAX_LENGTH, cfg.NUM_LATENCY_RUNS, cfg.LATENCY_WARMUP)
    speedup = teacher_ms / student_ms if student_ms > 0 else 0.0

    logger.info(f"  Teacher: {teacher_ms:.1f} ms/fwd  |  {teacher_ms_tok:.3f} ms/token")
    logger.info(f"  Student: {student_ms:.1f} ms/fwd  |  {student_ms_tok:.3f} ms/token")
    logger.info(f"  Speedup: {speedup:.2f}x")

    # ── Step 4: Comparison table ──────────────────────────────────────────────
    logger.info("\n  ── Comparison Table ──")
    rows = [
        ("Metric",           "Teacher (GPT-2 M)",          "Student (Custom)",       "Delta"),
        ("─" * 22,           "─" * 24,                     "─" * 22,                 "─" * 14),
        ("Parameters",       f"{teacher_params/1e6:.1f}M", f"{student_params/1e6:.1f}M", f"−{compression:.1f}%"),
        ("Disk size (MB)",   f"{teacher_disk_mb:.1f}",     f"{student_disk_mb:.1f}", f"−{(1-student_disk_mb/teacher_disk_mb)*100:.1f}%" if teacher_disk_mb > 0 else "N/A"),
        ("Perplexity (↓)",   f"{teacher_ppl:.2f}",         f"{student_ppl:.2f}",     f"+{student_ppl-teacher_ppl:.2f}" if student_ppl > teacher_ppl else f"−{teacher_ppl-student_ppl:.2f}"),
        ("Latency (ms/fwd)", f"{teacher_ms:.1f}",          f"{student_ms:.1f}",      f"{speedup:.2f}x faster"),
    ]
    col_w = [24, 24, 22, 16]
    for row in rows:
        logger.info("  " + "".join(f"{cell:<{w}}" for cell, w in zip(row, col_w)))

    # ── Step 5: Generate and save charts ──────────────────────────────────────
    logger.info("\n  Generating charts...")

    acc_fig = plot_accuracy_chart(teacher_ppl, student_ppl, teacher_params, student_params, cfg)
    save_plot(acc_fig, cfg.ACCURACY_CHART)

    spd_fig = plot_speed_chart(
        teacher_ms, student_ms, teacher_ms_tok, student_ms_tok,
        teacher_params, student_params, teacher_disk_mb, student_disk_mb, cfg
    )
    save_plot(spd_fig, cfg.SPEED_CHART)

    # ── Step 6: Export metrics JSON (for RAG knowledge base) ──────────────────
    results = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "teacher": {
            "model_name":     cfg.TEACHER_MODEL_NAME,
            "parameters":     teacher_params,
            "parameters_M":   round(teacher_params / 1e6, 1),
            "disk_size_mb":   round(teacher_disk_mb, 1),
            "perplexity":     round(teacher_ppl, 3),
            "ce_loss":        round(teacher_ce, 5),
            "latency_ms":     round(teacher_ms, 2),
            "ms_per_token":   round(teacher_ms_tok, 4),
        },
        "student": {
            "checkpoint":     student_checkpoint_path,
            "parameters":     student_params,
            "parameters_M":   round(student_params / 1e6, 1),
            "disk_size_mb":   round(student_disk_mb, 1),
            "perplexity":     round(student_ppl, 3),
            "ce_loss":        round(student_ce, 5),
            "latency_ms":     round(student_ms, 2),
            "ms_per_token":   round(student_ms_tok, 4),
        },
        "comparison": {
            "compression_pct":    round(compression, 1),
            "speedup_x":          round(speedup, 2),
            "ppl_ratio":          round(student_ppl / teacher_ppl, 2) if teacher_ppl > 0 else None,
            "param_ratio":        round(teacher_params / student_params, 1),
        },
        "config": {
            "temperature":    cfg.TEMPERATURE,
            "alpha":          cfg.ALPHA,
            "num_epochs":     cfg.NUM_EPOCHS,
            "batch_size":     cfg.BATCH_SIZE,
            "max_length":     cfg.MAX_LENGTH,
        },
    }
    save_json(results, cfg.METRICS_FILE)

    logger.info("\n" + "=" * 60)
    logger.info("  ✅ Evaluation complete.")
    logger.info(f"     Charts   : {cfg.ACCURACY_CHART}, {cfg.SPEED_CHART}")
    logger.info(f"     Metrics  : {cfg.METRICS_FILE}")
    logger.info("=" * 60)

    return results
