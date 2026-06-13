# =============================================================================
# core/utils.py
# =============================================================================
# PURPOSE:
#   Shared utility functions used across all phases of the KD pipeline.
#   Centralising these here eliminates code duplication across phase files
#   and ensures consistent behaviour project-wide.
#
# KEY RESPONSIBILITIES:
#   1. set_seed()    — Lock all randomness sources for reproducibility
#   2. get_device()  — Auto-detect GPU/CPU
#   3. get_logger()  — Structured logging to both console and file
#   4. save_plot()   — PNG management: DELETE old file, SAVE new one
#                      (ensures charts are always fresh, never stale)
#   5. load_json() / save_json() — Read/write metrics results
#
# USAGE:
#   from core.utils import set_seed, get_device, get_logger, save_plot
#   logger = get_logger("phase5")
#   set_seed(42)
#   device = get_device()
#   save_plot(fig, "outputs/plots/training_curves.png")
# =============================================================================

from __future__ import annotations

import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — safe for servers and scripts
import matplotlib.pyplot as plt

# Windows consoles often default to a legacy codepage (e.g. cp1252) that can't
# encode the box-drawing / emoji characters used in this project's log output.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Fix all sources of randomness for reproducible experiments.

    Four separate PRNGs must each be seeded independently:
      - Python's built-in `random` module
      - NumPy's PRNG
      - PyTorch CPU PRNG
      - PyTorch CUDA PRNG (all GPUs)

    Args:
        seed: Integer seed value. 42 is conventional; the specific value
              doesn't matter — only consistency across runs does.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Seeds ALL GPUs (safe on single-GPU)


# =============================================================================
# DEVICE DETECTION
# =============================================================================

def get_device() -> torch.device:
    """
    Detect the best available compute device.

    Returns torch.device("cuda") if an NVIDIA GPU + CUDA toolkit is available,
    otherwise returns torch.device("cpu").

    Returns:
        torch.device: The device to use for all tensor operations.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_device_info(device: torch.device, logger: Optional[logging.Logger] = None) -> None:
    """Print human-readable device information."""
    lines = [f"  Device : {device}"]
    if device.type == "cuda":
        lines.append(f"  GPU    : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        lines.append(f"  VRAM   : {vram:.1f} GB")
    else:
        lines.append("  ⚠  CPU mode — GPU not detected.")

    for line in lines:
        if logger:
            logger.info(line)
        else:
            print(line)


# =============================================================================
# LOGGING
# =============================================================================

def get_logger(name: str, log_dir: str = "outputs/logs") -> logging.Logger:
    """
    Create a logger that writes to both console (stdout) and a timestamped log file.

    The log file is named: <name>_YYYYMMDD_HHMMSS.log
    This ensures each run has its own log file and old logs are never overwritten.

    Args:
        name:    Logger name (typically the phase name, e.g. "phase5")
        log_dir: Directory where log files will be written

    Returns:
        logging.Logger: Configured logger instance
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = Path(log_dir) / f"{name}_{timestamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    # ── File handler: write DEBUG and above to file ──────────────────────────
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    # ── Console handler: write INFO and above to stdout ──────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f"Logging to: {log_file}")
    return logger


# =============================================================================
# PNG MANAGEMENT — Fresh chart on every run
# =============================================================================

def save_plot(fig: plt.Figure, output_path: str) -> None:
    """
    Save a matplotlib figure as a PNG file.

    CRITICAL BEHAVIOUR:
      If a file already exists at `output_path`, it is DELETED before the
      new file is saved. This ensures charts are always the latest version
      and stale/outdated PNGs never accumulate.

    Args:
        fig:         The matplotlib Figure to save.
        output_path: Full path where the PNG will be written
                     (e.g. "outputs/plots/evaluation_accuracy.png").
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Create dir if needed

    # Delete old file if it exists
    if output_path.exists():
        output_path.unlink()
        print(f"  🗑  Removed old chart: {output_path.name}")

    # Save new file
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)   # Release memory — important in long-running scripts
    print(f"  ✅ Saved new chart  : {output_path}")


def clear_old_plots(plot_dir: str = "outputs/plots") -> None:
    """
    Delete ALL .png files in the given directory.
    Useful to call at the start of an evaluation run for a clean slate.

    Args:
        plot_dir: Directory containing PNG chart files.
    """
    plot_dir = Path(plot_dir)
    if not plot_dir.exists():
        return
    removed = 0
    for png in plot_dir.glob("*.png"):
        png.unlink()
        removed += 1
    if removed:
        print(f"  🗑  Cleared {removed} old plot(s) from {plot_dir}")


# =============================================================================
# JSON METRICS — Persist results for RAG indexing
# =============================================================================

def save_json(data: dict[str, Any], path: str) -> None:
    """
    Save a dictionary to a JSON file (pretty-printed).
    Creates parent directories if they don't exist.
    Overwrites any existing file at the path.

    Args:
        data: Dictionary to serialise
        path: Output file path (e.g. "outputs/results.json")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  💾 Metrics saved → {path}")


def load_json(path: str) -> dict[str, Any]:
    """
    Load a JSON file and return as a dictionary.
    Returns an empty dict if the file doesn't exist.

    Args:
        path: Path to the JSON file

    Returns:
        dict: Loaded data, or {} if file not found
    """
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# MATPLOTLIB STYLE — Consistent dark theme across all charts
# =============================================================================

# Colour palette used by all chart-generating functions
CHART_COLORS = {
    "bg":      "#1A1A2E",   # Figure background (dark navy)
    "panel":   "#16213E",   # Axes background
    "edge":    "#2A2A4A",   # Grid lines and axis edges
    "text":    "#E0E0E0",   # Labels and titles
    "teacher": "#4ECDC4",   # Teal — teacher model bars
    "student": "#FF6B6B",   # Coral — student model bars
    "accent":  "#FFD700",   # Gold — highlight annotations
}


def apply_dark_theme() -> None:
    """
    Apply a consistent dark-mode matplotlib style to all subsequent plots.
    Call once at the top of any script that generates charts.
    """
    c = CHART_COLORS
    plt.rcParams.update({
        "figure.facecolor":  c["bg"],
        "axes.facecolor":    c["panel"],
        "axes.edgecolor":    c["edge"],
        "axes.labelcolor":   c["text"],
        "xtick.color":       c["text"],
        "ytick.color":       c["text"],
        "text.color":        c["text"],
        "grid.color":        c["edge"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.4,
        "font.family":       "DejaVu Sans",
        "legend.facecolor":  c["bg"],
        "legend.edgecolor":  c["edge"],
    })


# =============================================================================
# PARAMETER COUNTING
# =============================================================================

def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """
    Count total and trainable parameters in a PyTorch model.

    Args:
        model: Any nn.Module

    Returns:
        tuple: (total_params, trainable_params)
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model: torch.nn.Module, name: str = "Model") -> None:
    """Print a compact parameter summary for a model."""
    total, trainable = count_parameters(model)
    frozen = total - trainable
    print(f"  {name}:")
    print(f"    Total params     : {total:>15,}  ({total/1e6:.1f}M)")
    print(f"    Trainable params : {trainable:>15,}  ({trainable/1e6:.1f}M)")
    print(f"    Frozen params    : {frozen:>15,}  ({frozen/1e6:.1f}M)")
