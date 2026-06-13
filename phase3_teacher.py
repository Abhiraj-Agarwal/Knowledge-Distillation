# =============================================================================
# phase3_teacher.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 3 of the Knowledge Distillation pipeline — Teacher Model Setup.
#   Loads GPT-2 Medium as the "teacher" model — the large, high-quality model
#   whose knowledge we want to compress into a smaller student model.
#
# WHAT THIS FILE DOES:
#   Step 1: Select compute device (GPU preferred, CPU fallback)
#   Step 2: Load GPT-2 Medium from HuggingFace (354M parameters, pretrained)
#   Step 3: Count parameters (both total and trainable)
#   Step 4: Freeze ALL weights (requires_grad = False everywhere)
#   Step 5: Move to device and set eval() mode
#   Step 6: Sanity forward pass with dummy input to verify shapes
#
# KEY CONCEPT — Why freeze the teacher?
#   The teacher is already trained on vast internet text (40 GB). Its weights
#   encode rich language knowledge we want to transfer. By freezing it:
#     1. Saves GPU memory (no gradient buffers needed for teacher)
#     2. Makes forward passes faster (no autograd graph built)
#     3. Prevents accidentally training the wrong model
#
# FIXES FROM NOTEBOOK VERSION:
#   - Removed sys.stdout.reconfigure() crash in Jupyter
#   - Now uses core/models.py for cleaner separation of concerns
#
# HOW TO RUN:
#   python phase3_teacher.py
#
# EXPECTED OUTPUT:
#   Teacher: GPT-2 Medium, 354,823,168 params (354.8M), all frozen
#   Device : cuda  (or cpu)
#   Mode   : eval()
#   Shape assertion passed ✅
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import torch

from core.config import cfg
from core.utils  import set_seed, get_device, print_device_info, get_logger
from core.models import load_teacher

# =============================================================================
# SETUP
# =============================================================================

set_seed(cfg.SEED)
logger = get_logger("phase3")

logger.info("\n" + "=" * 60)
logger.info("PHASE 3 — Teacher Model Setup")
logger.info("=" * 60)


# =============================================================================
# STEP 1: Select compute device
# =============================================================================
# torch.device("cuda") if NVIDIA GPU + CUDA available, else torch.device("cpu")
# All tensors and models must be on the SAME device for operations to work.

logger.info("\nSTEP 1 — Selecting compute device")
logger.info("=" * 60)

device = get_device()
print_device_info(device, logger)


# =============================================================================
# STEP 2–5: Load, freeze, and configure teacher
# =============================================================================
# load_teacher() (from core/models.py) handles:
#   1. GPT2LMHeadModel.from_pretrained("gpt2-medium") — 354M pretrained weights
#   2. Freeze all parameters (requires_grad = False)
#   3. Move to device
#   4. Set eval() mode

logger.info("\nSTEP 2–5 — Load, freeze, and configure teacher")
logger.info("=" * 60)

teacher = load_teacher(device, cfg, verbose=True)


# =============================================================================
# STEP 6: Sanity forward pass
# =============================================================================
# Before trusting this model in the training loop, run ONE forward pass
# with a dummy input to confirm:
#   1. The model is loaded correctly
#   2. Output shape is exactly (batch=1, seq_len=10, vocab=50257)
#   3. No runtime errors on the current device
#
# What are logits?
#   Raw, unnormalized scores the model assigns to each of 50,257 vocab tokens
#   at each position. Higher score = model thinks that token is more likely next.

logger.info("\nSTEP 6 — Sanity forward pass (dummy input)")
logger.info("=" * 60)

DUMMY_BATCH  = 1
DUMMY_LENGTH = 10

dummy_input = torch.randint(0, 50257, (DUMMY_BATCH, DUMMY_LENGTH)).to(device)

with torch.no_grad():
    outputs = teacher(dummy_input)

logits = outputs.logits

logger.info(f"  Input shape  : {dummy_input.shape}    (batch=1, seq_len=10)")
logger.info(f"  Logits shape : {logits.shape}  (batch=1, seq_len=10, vocab=50257)")

# Hard assertion — if this fails, something is seriously wrong
assert logits.shape == (DUMMY_BATCH, DUMMY_LENGTH, 50257), \
    f"Unexpected logits shape: {logits.shape}"
logger.info("  Shape assertion passed ✅")


# =============================================================================
# SUMMARY
# =============================================================================
total_params = sum(p.numel() for p in teacher.parameters())

logger.info("\n" + "=" * 60)
logger.info("  ✅ Phase 3 complete.")
logger.info(f"     Teacher model  : {cfg.TEACHER_MODEL_NAME}")
logger.info(f"     Parameters     : {total_params:,}  ({total_params/1e6:.1f}M)")
logger.info(f"     Trainable      : 0  (fully frozen)")
logger.info(f"     Device         : {device}")
logger.info(f"     Mode           : eval()")
logger.info("")
logger.info("     'teacher' object ready for Phase 5.")
logger.info("     In Phase 5: teacher(input_ids) → soft logit targets.")
logger.info("=" * 60)
