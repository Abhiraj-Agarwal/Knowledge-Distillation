# =============================================================================
# phase2_data.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 2 of the Knowledge Distillation pipeline — Dataset & Tokenization.
#   Loads the Finance-Instruct-500k dataset from Hugging Face, tokenizes it
#   using the GPT-2 tokenizer, creates a 90/10 train/val split, and builds
#   PyTorch DataLoaders ready for training in Phase 5.
#
# WHAT THIS FILE DOES:
#   Step 1: Load Finance-Instruct-500k (177k total rows)
#   Step 2: Load and configure the GPT-2 tokenizer (50,257 vocab)
#   Step 3: Test tokenization on a single sample to verify shapes
#   Step 4: Select 50,000 samples (subset) and split 90/10
#   Step 5: Create PyTorch Dataset wrappers
#   Step 6: Build train + val DataLoaders
#
# DATASET FORMAT:
#   Each row has 3 fields:
#     'system'    → optional context (often empty)
#     'user'      → the finance question/instruction
#     'assistant' → the expected answer
#   Combined into: "### Instruction:\n{user}\n\n### Response:\n{assistant}"
#
# FIXES FROM NOTEBOOK VERSION:
#   - Removed sys.stdout.reconfigure() crash (safe try/except)
#   - All logic now in core/data.py — this file is a clean driver script
#
# HOW TO RUN:
#   python phase2_data.py
#
# EXPECTED OUTPUT:
#   Dataset loaded   : 177k rows
#   After subset     : 50,000 rows
#   After split      : 45,000 train / 5,000 val
#   Train batches    : 5,625
#   Val   batches    : 1,250
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from core.config import cfg
from core.utils  import set_seed, get_logger
from core.data   import build_dataloaders, get_tokenizer

# =============================================================================
# SETUP
# =============================================================================

set_seed(cfg.SEED)
logger = get_logger("phase2")

logger.info("\n" + "=" * 60)
logger.info("PHASE 2 — Dataset & Tokenization")
logger.info("=" * 60)


# =============================================================================
# STEP 1: Load Tokenizer
# =============================================================================
# GPT-2 uses Byte-Pair Encoding (BPE): common subword patterns like "ing",
# "tion", "##ly" get their own integer IDs, which is more efficient than
# character-by-character encoding.
#
# Why pad_token = eos_token?
#   GPT-2 was trained without a padding token — it always saw fixed-length text.
#   But batching requires all sequences to be the same length.
#   We use the end-of-sequence token (ID 50256) as a padding token.
# =============================================================================

logger.info("\nSTEP 1 — Loading tokenizer")
logger.info("=" * 60)

tokenizer = get_tokenizer(cfg)

logger.info(f"  ✅ Tokenizer loaded.")
logger.info(f"     Vocab size : {tokenizer.vocab_size:,} tokens")
logger.info(f"     EOS token  : '{tokenizer.eos_token}'  (ID: {tokenizer.eos_token_id})")
logger.info(f"     PAD token  : '{tokenizer.pad_token}'  (ID: {tokenizer.pad_token_id})")


# =============================================================================
# STEP 2: Build DataLoaders
# =============================================================================
# build_dataloaders() handles:
#   - Downloading Finance-Instruct-500k from HuggingFace Hub
#   - Shuffling + selecting 50,000 samples
#   - 90/10 train/val split
#   - Wrapping in FinanceDataset + DataLoader

logger.info("\nSTEP 2 — Loading dataset and building DataLoaders")
logger.info("=" * 60)

train_loader, val_loader = build_dataloaders(tokenizer, cfg, verbose=True)


# =============================================================================
# STEP 3: Sanity Check — inspect one batch
# =============================================================================
# Fetch exactly ONE batch from the train_loader and verify tensor shapes.
# Expected shapes for BATCH_SIZE=8, MAX_LENGTH=128:
#   input_ids      : torch.Size([8, 128])   — 8 samples × 128 tokens each
#   attention_mask : torch.Size([8, 128])
#   labels         : torch.Size([8, 128])

logger.info("\nSTEP 3 — Batch shape verification")
logger.info("=" * 60)
logger.info("  Fetching one batch to verify tensor shapes...")

batch = next(iter(train_loader))
for key, tensor in batch.items():
    logger.info(f"    {key:<18}: {tensor.shape}  dtype={tensor.dtype}")

# Verify a sample to check tokenization looks correct
import torch
sample_ids = batch["input_ids"][0]
sample_text = tokenizer.decode(sample_ids[:20].tolist())
logger.info(f"\n  First 20 tokens decoded: '{sample_text}'")

n_real  = batch["attention_mask"][0].sum().item()
n_pad   = cfg.MAX_LENGTH - n_real
logger.info(f"  Real tokens: {int(n_real)}, Padded: {int(n_pad)}")


# =============================================================================
# SUMMARY
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("  ✅ Phase 2 complete.")
logger.info("     Objects ready:")
logger.info("       tokenizer     — GPT-2 BPE tokenizer")
logger.info("       train_loader  — iterates training batches")
logger.info("       val_loader    — iterates validation batches")
logger.info(f"       MAX_LENGTH    — {cfg.MAX_LENGTH} tokens per sequence")
logger.info("=" * 60)
