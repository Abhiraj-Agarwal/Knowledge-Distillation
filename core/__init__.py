# =============================================================================
# core/__init__.py
# =============================================================================
# PURPOSE:
#   Makes the `core` directory a Python package, enabling imports like:
#       from core.config import Config
#       from core.utils import get_logger, save_plot
#   This package contains all shared, reusable modules for the KD pipeline.
#
# MODULES INSIDE core/:
#   config.py      — Central configuration (hyperparams, paths, flags)
#   utils.py       — Shared utilities (logging, seeding, PNG management)
#   data.py        — Dataset loading, tokenization, DataLoaders
#   models.py      — Teacher + Student model definitions
#   distillation.py — KD loss function and training loop
#   evaluation.py  — Perplexity, latency, chart generation
# =============================================================================
