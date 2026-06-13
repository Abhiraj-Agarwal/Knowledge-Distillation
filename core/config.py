# =============================================================================
# core/config.py
# =============================================================================
# PURPOSE:
#   Single source of truth for ALL configuration in the KD project.
#   Every hyperparameter, file path, model name, and feature flag lives here.
#   No more duplicated constants scattered across phase files.
#
# USAGE:
#   from core.config import Config
#   cfg = Config()
#   print(cfg.TEMPERATURE)         # 3.0
#   print(cfg.STUDENT_CHECKPOINT)  # "best_student_checkpoint.pt"
#
# DESIGN:
#   Uses a dataclass for type safety and IDE autocompletion.
#   Environment variables (API keys) are loaded via python-dotenv.
# =============================================================================

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env file if it exists (for GOOGLE_API_KEY, WANDB_API_KEY, etc.)
load_dotenv()


@dataclass
class Config:
    """
    Central configuration for the Knowledge Distillation pipeline.

    All hyperparameters, paths, and feature flags are defined here.
    Instantiate once and pass around: cfg = Config()
    """

    # -----------------------------------------------------------------------
    # PROJECT PATHS
    # -----------------------------------------------------------------------
    # Base directory of the project (one level up from core/)
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)

    # Model checkpoint files
    STUDENT_CHECKPOINT: str = "best_student_checkpoint.pt"
    TEACHER_TMP_FILE:   str = "_tmp_teacher_size.pt"

    # Output directories
    OUTPUTS_DIR:  str = "outputs"       # charts, logs, metrics go here
    PLOTS_DIR:    str = "outputs/plots" # PNG charts
    LOGS_DIR:     str = "outputs/logs"  # training logs
    METRICS_FILE: str = "outputs/results.json"  # evaluation results (used by RAG)

    # RAG knowledge base directory
    RAG_INDEX_DIR: str = "rag/index"    # FAISS index files stored here

    # -----------------------------------------------------------------------
    # TOKENIZER & DATASET
    # -----------------------------------------------------------------------
    TOKENIZER_NAME:  str = "gpt2"
    DATASET_NAME:    str = "Josephgflowers/Finance-Instruct-500k"
    DATASET_SPLIT:   str = "train"
    NUM_SAMPLES:     int = 50_000       # Subset of the full dataset to use
    VAL_SPLIT_RATIO: float = 0.1        # 10% of NUM_SAMPLES for validation
    MAX_LENGTH:      int = 128          # Max tokens per sequence

    # -----------------------------------------------------------------------
    # TEACHER MODEL (GPT-2 Medium, frozen)
    # -----------------------------------------------------------------------
    TEACHER_MODEL_NAME: str = "gpt2-medium"  # 354M parameters

    # -----------------------------------------------------------------------
    # STUDENT MODEL (Custom smaller GPT-2)
    # -----------------------------------------------------------------------
    # Architecture — significantly smaller than teacher
    STUDENT_VOCAB_SIZE:  int = 50257   # Must match teacher vocab exactly
    STUDENT_N_POSITIONS: int = 1024    # Max sequence length capacity
    STUDENT_N_EMBD:      int = 512     # Hidden dim (teacher: 1024)
    STUDENT_N_LAYER:     int = 6       # Transformer blocks (teacher: 24)
    STUDENT_N_HEAD:      int = 8       # Attention heads (teacher: 16)
    STUDENT_RESID_DROP:  float = 0.1
    STUDENT_EMBD_DROP:   float = 0.1
    STUDENT_ATTN_DROP:   float = 0.1

    # -----------------------------------------------------------------------
    # DISTILLATION HYPERPARAMETERS (Phase 5)
    # -----------------------------------------------------------------------
    TEMPERATURE:    float = 3.0    # Softens teacher/student distributions
    ALPHA:          float = 0.7    # Weight for KL loss; (1-ALPHA) for CE loss
    LEARNING_RATE:  float = 2e-4   # AdamW learning rate
    WARMUP_STEPS:   int   = 500    # LR warmup before linear decay
    WEIGHT_DECAY:   float = 0.01   # L2 regularisation
    NUM_EPOCHS:     int   = 3      # Full training epochs
    BATCH_SIZE:     int   = 8      # Training batch size
    LOG_EVERY:      int   = 100    # Print/log loss every N steps
    GRAD_CLIP:      float = 1.0    # Max gradient norm for clipping
    # Adam betas — 0.95 beta2 is common for LLM training
    ADAM_BETA1:     float = 0.9
    ADAM_BETA2:     float = 0.95
    ADAM_EPS:       float = 1e-8

    # LOCAL_TEST mode: runs only 5 batches (fast, CPU-safe, for code verification)
    LOCAL_TEST:     bool = False

    # -----------------------------------------------------------------------
    # EVALUATION (Phase 6)
    # -----------------------------------------------------------------------
    EVAL_BATCH_SIZE:    int = 4    # Smaller batch for evaluation
    NUM_VAL_BATCHES:    int = 20   # Number of validation batches to evaluate
    NUM_LATENCY_RUNS:   int = 50   # Forward passes for latency measurement
    LATENCY_WARMUP:     int = 5    # Warmup runs before timing

    # Chart filenames (old versions will be deleted before new ones are saved)
    ACCURACY_CHART: str = "outputs/plots/evaluation_accuracy.png"
    SPEED_CHART:    str = "outputs/plots/evaluation_speed.png"
    TRAINING_CHART: str = "outputs/plots/training_curves.png"

    # -----------------------------------------------------------------------
    # WEIGHTS & BIASES (W&B) EXPERIMENT TRACKING
    # -----------------------------------------------------------------------
    WANDB_PROJECT:  str = "knowledge-distillation-finance"
    WANDB_ENTITY:   Optional[str] = None   # Set to your W&B username
    WANDB_ENABLED:  bool = True

    # -----------------------------------------------------------------------
    # GOOGLE GEMINI (LLM for RAG + LangGraph)
    # -----------------------------------------------------------------------
    GOOGLE_API_KEY:  str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    GEMINI_MODEL:    str = "gemini-2.5-flash-lite"  # gemini-2.0-flash-lite has 0 free-tier quota on this project
    GEMINI_TEMP:     float = 0.3                 # Lower = more factual for RAG

    # -----------------------------------------------------------------------
    # RAG CONFIGURATION
    # -----------------------------------------------------------------------
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_CHUNK_SIZE:      int = 512    # Characters per text chunk
    RAG_CHUNK_OVERLAP:   int = 64     # Overlap between chunks
    RAG_TOP_K:           int = 6      # Number of documents to retrieve
    RAG_NUM_FINANCE_DOCS: int = 500   # Finance dataset samples to index

    # -----------------------------------------------------------------------
    # API CONFIGURATION
    # -----------------------------------------------------------------------
    API_HOST:  str = "0.0.0.0"
    API_PORT:  int = 8000
    API_TITLE: str = "Knowledge Distillation Finance API"
    API_VERSION: str = "1.0.0"

    # Streamlit
    STREAMLIT_PORT: int = 8501

    # -----------------------------------------------------------------------
    # MCP SERVER
    # -----------------------------------------------------------------------
    MCP_SERVER_NAME: str = "knowledge-distillation"
    MCP_MAX_TOKENS:  int = 200   # Max tokens to generate via MCP tool calls

    # -----------------------------------------------------------------------
    # RANDOM SEED
    # -----------------------------------------------------------------------
    SEED: int = 42

    def __post_init__(self):
        """Create required output directories on instantiation."""
        for dir_path in [self.OUTPUTS_DIR, self.PLOTS_DIR, self.LOGS_DIR, self.RAG_INDEX_DIR]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        # Warn if critical API key is missing
        if not self.GOOGLE_API_KEY:
            import warnings
            warnings.warn(
                "GOOGLE_API_KEY not set. RAG and LangGraph agent will not work.\n"
                "Set it in your .env file: GOOGLE_API_KEY=your_key_here",
                UserWarning,
                stacklevel=2,
            )

    @property
    def student_config_dict(self) -> dict:
        """Return student model config as a dict (for GPT2Config(**cfg.student_config_dict))."""
        return {
            "vocab_size":   self.STUDENT_VOCAB_SIZE,
            "n_positions":  self.STUDENT_N_POSITIONS,
            "n_embd":       self.STUDENT_N_EMBD,
            "n_layer":      self.STUDENT_N_LAYER,
            "n_head":       self.STUDENT_N_HEAD,
            "resid_pdrop":  self.STUDENT_RESID_DROP,
            "embd_pdrop":   self.STUDENT_EMBD_DROP,
            "attn_pdrop":   self.STUDENT_ATTN_DROP,
        }


# Module-level default instance — import and use directly if no customisation needed
# Example:
#   from core.config import cfg
#   print(cfg.TEMPERATURE)
cfg = Config()
