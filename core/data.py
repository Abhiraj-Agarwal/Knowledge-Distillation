# =============================================================================
# core/data.py
# =============================================================================
# PURPOSE:
#   Handles ALL data loading, preprocessing, and batching for the KD pipeline.
#   Loads the Finance-Instruct-500k dataset from Hugging Face, tokenizes it
#   using the GPT-2 tokenizer, and wraps everything in PyTorch DataLoaders
#   ready for training and evaluation.
#
# KEY COMPONENTS:
#   - tokenize_sample()   : Converts one dataset row → dict of tensors
#   - FinanceDataset      : PyTorch Dataset wrapper (on-the-fly tokenization)
#   - build_dataloaders() : Main entry point — returns (train_loader, val_loader)
#   - get_tokenizer()     : Loads and configures the GPT-2 tokenizer
#
# USAGE:
#   from core.data import build_dataloaders, get_tokenizer
#   tokenizer = get_tokenizer()
#   train_loader, val_loader = build_dataloaders(tokenizer)
#
# DATA FORMAT (per sample):
#   ### System:\n<system_context>\n\n     ← optional
#   ### Instruction:\n<user_question>\n\n
#   ### Response:\n<assistant_answer>
# =============================================================================

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset

from core.config import Config, cfg

logger = logging.getLogger(__name__)


# =============================================================================
# TOKENIZER
# =============================================================================

def get_tokenizer(cfg: Config = cfg) -> GPT2Tokenizer:
    """
    Load and configure the GPT-2 tokenizer.

    GPT-2 was trained without a dedicated padding token. We assign the
    end-of-sequence token (EOS, ID=50256) as the padding token — this is
    the standard workaround for batching GPT-2 sequences.

    Args:
        cfg: Project configuration instance

    Returns:
        GPT2Tokenizer: Configured tokenizer with pad_token set
    """
    tokenizer = GPT2Tokenizer.from_pretrained(cfg.TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    # pad_token_id is now 50256 (same as eos_token_id)
    # We use ignore_index=50256 in cross-entropy to skip padding positions
    return tokenizer


# =============================================================================
# TOKENIZATION FUNCTION
# =============================================================================

def tokenize_sample(
    row: dict,
    tokenizer: GPT2Tokenizer,
    max_length: int,
) -> dict[str, torch.Tensor]:
    """
    Convert one Finance-Instruct-500k dataset row into model-ready tensors.

    Combines the three text fields into a single structured string, then
    tokenizes it to a fixed length (truncate if too long, pad if too short).

    Args:
        row:        One dataset row with keys 'system', 'user', 'assistant'
        tokenizer:  Configured GPT2Tokenizer
        max_length: Fixed sequence length (truncate/pad to this)

    Returns:
        dict with keys:
          - input_ids      (torch.Tensor, shape [max_length])   token IDs
          - attention_mask (torch.Tensor, shape [max_length])   1=real, 0=pad
          - labels         (torch.Tensor, shape [max_length])   same as input_ids
    """
    # Build the formatted text string
    # Include system prompt only when non-empty (many rows have empty 'system')
    system_part = f"### System:\n{row['system']}\n\n" if row.get("system") else ""

    text = (
        f"{system_part}"
        f"### Instruction:\n{row['user']}\n\n"
        f"### Response:\n{row['assistant']}"
    )

    # Tokenize: always output exactly max_length tokens
    encoded = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",   # Pad short sequences with pad_token_id
        truncation=True,        # Truncate long sequences to max_length
        return_tensors="pt",    # Return PyTorch tensors
    )

    # encoded["input_ids"] has shape (1, max_length) — the leading 1 is the
    # batch dimension that tokenizer adds automatically. squeeze(0) removes it.
    input_ids      = encoded["input_ids"].squeeze(0)       # shape: (max_length,)
    attention_mask = encoded["attention_mask"].squeeze(0)  # shape: (max_length,)

    # For causal LM, labels = input_ids (shifted internally by the model)
    # .clone() creates an independent copy — modifying labels won't affect input_ids
    labels = input_ids.clone()

    return {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "labels":         labels,
    }


# =============================================================================
# PYTORCH DATASET WRAPPER
# =============================================================================

class FinanceDataset(Dataset):
    """
    PyTorch Dataset wrapping a HuggingFace Finance dataset.

    Performs tokenization on-the-fly when __getitem__ is called.
    This avoids pre-tokenizing the full 50K samples upfront (saves RAM),
    at the cost of slightly more CPU work per batch.

    Inherits from torch.utils.data.Dataset — must implement:
      __len__()      → total number of samples
      __getitem__(i) → one tokenized sample as a dict of tensors
    """

    def __init__(
        self,
        hf_dataset,             # HuggingFace Dataset object (train or val split)
        tokenizer: GPT2Tokenizer,
        max_length: int,
    ):
        """
        Args:
            hf_dataset:  HuggingFace Dataset (split["train"] or split["test"])
            tokenizer:   Configured GPT2Tokenizer
            max_length:  Token sequence length
        """
        self.data       = hf_dataset
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        """Return total number of samples. Called by DataLoader."""
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Return one tokenized sample.

        Called automatically by DataLoader for each index in a batch.
        Args:
            idx: Integer sample index
        Returns:
            dict with input_ids, attention_mask, labels tensors
        """
        row = self.data[idx]
        return tokenize_sample(row, self.tokenizer, self.max_length)


# =============================================================================
# MAIN ENTRY POINT: build_dataloaders()
# =============================================================================

def build_dataloaders(
    tokenizer: GPT2Tokenizer,
    cfg: Config = cfg,
    verbose: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """
    Load the Finance dataset, create a 90/10 train/val split, and return
    both DataLoaders ready for training and evaluation.

    Steps:
      1. Load Finance-Instruct-500k from Hugging Face Hub
      2. Shuffle and select cfg.NUM_SAMPLES rows (50K default)
      3. Split: 90% train / 10% val
      4. Wrap in FinanceDataset + DataLoader

    Args:
        tokenizer: Configured GPT2Tokenizer (from get_tokenizer())
        cfg:       Project config
        verbose:   If True, print progress and summary

    Returns:
        tuple: (train_loader, val_loader) as PyTorch DataLoaders
    """
    if verbose:
        print(f"\n  Loading dataset: {cfg.DATASET_NAME}")
        print(f"  (First run: downloads to HuggingFace cache. Future runs: instant.)")

    # ── Step 1: Load raw dataset ──────────────────────────────────────────────
    raw_dataset = load_dataset(cfg.DATASET_NAME, split=cfg.DATASET_SPLIT)

    if verbose:
        print(f"  ✅ Full dataset: {len(raw_dataset):,} rows")

    # ── Step 2: Shuffle + select subset ──────────────────────────────────────
    # Shuffle with fixed seed for reproducibility across runs
    subset = raw_dataset.shuffle(seed=cfg.SEED).select(range(cfg.NUM_SAMPLES))

    if verbose:
        print(f"  Subset: {len(subset):,} rows (seed={cfg.SEED})")

    # ── Step 3: 90/10 train/val split ────────────────────────────────────────
    split      = subset.train_test_split(test_size=cfg.VAL_SPLIT_RATIO, seed=cfg.SEED)
    train_data = split["train"]   # ~45,000 samples
    val_data   = split["test"]    # ~5,000 samples

    if verbose:
        print(f"  Train: {len(train_data):,} samples | Val: {len(val_data):,} samples")

    # ── Step 4: Create Dataset wrappers ──────────────────────────────────────
    train_dataset = FinanceDataset(train_data, tokenizer, cfg.MAX_LENGTH)
    val_dataset   = FinanceDataset(val_data,   tokenizer, cfg.MAX_LENGTH)

    # ── Step 5: Create DataLoaders ────────────────────────────────────────────
    # num_workers=0: load data in main process (avoids Windows multiprocessing issues)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,        # Shuffle each epoch — prevents ordering bias
        num_workers=0,
        pin_memory=True,     # Speeds up CPU→GPU transfer when GPU is available
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,       # No shuffle for validation — consistent order
        num_workers=0,
        pin_memory=True,
    )

    if verbose:
        print(f"\n  DataLoaders ready:")
        print(f"    Train: {len(train_loader):,} batches × batch_size={cfg.BATCH_SIZE}")
        print(f"    Val:   {len(val_loader):,} batches × batch_size={cfg.EVAL_BATCH_SIZE}")
        print(f"    Sequence length: {cfg.MAX_LENGTH} tokens")

    return train_loader, val_loader


def build_val_loader_only(
    tokenizer: GPT2Tokenizer,
    cfg: Config = cfg,
    verbose: bool = True,
) -> DataLoader:
    """
    Load only the validation DataLoader (used by phase6_evaluation.py).
    Avoids loading the full training set when we only need to evaluate.
    """
    if verbose:
        print(f"  Loading validation split from: {cfg.DATASET_NAME}")

    raw_dataset = load_dataset(cfg.DATASET_NAME, split=cfg.DATASET_SPLIT)
    subset      = raw_dataset.shuffle(seed=cfg.SEED).select(range(cfg.NUM_SAMPLES))
    split       = subset.train_test_split(test_size=cfg.VAL_SPLIT_RATIO, seed=cfg.SEED)
    val_data    = split["test"]

    val_dataset = FinanceDataset(val_data, tokenizer, cfg.MAX_LENGTH)
    val_loader  = DataLoader(
        val_dataset,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    if verbose:
        print(f"  Val loader: {len(val_loader):,} batches ({len(val_data):,} samples)")

    return val_loader
