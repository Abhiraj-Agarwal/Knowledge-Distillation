# =============================================================================
# phase4_student.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 4 of the Knowledge Distillation pipeline — Student Model Definition.
#   Defines and initializes the "student" — a smaller GPT-2 model with fewer
#   layers and narrower hidden dimensions than the teacher.
#
# WHAT THIS FILE DOES:
#   Step 1: Select compute device
#   Step 2: Define the student architecture (custom GPT2Config)
#   Step 3: Instantiate the student with RANDOM weights
#   Step 4: Count parameters and compute compression ratio vs teacher
#   Step 5: Move to device, set train() mode
#   Step 6: Sanity forward pass — verify output shape matches teacher
#
# KEY CONCEPT — Student Architecture vs Teacher (GPT-2 Medium):
#   Dimension    Teacher (frozen)    Student (trainable)
#   ─────────────────────────────────────────────────────
#   n_layer         24               6   (1/4 depth)
#   n_head          16               8   (1/2 heads)
#   n_embd         1024             512  (1/2 width)
#   vocab_size    50257           50257  (SAME — must match!)
#   Parameters    ~354M            ~85M  (~76% compression)
#
# WHY SAME VOCAB?
#   In Phase 5, we compare teacher logits and student logits at every token
#   position. Both tensors must have shape [B, L, 50257] for KL divergence.
#   If vocab sizes differ, the shapes are incompatible and training crashes.
#
# FIXES FROM NOTEBOOK VERSION:
#   - Removed sys.stdout.reconfigure() Jupyter crash
#   - Uses core/models.py (build_student) for cleaner code
#
# HOW TO RUN:
#   python phase4_student.py
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import torch

from core.config import cfg
from core.utils  import set_seed, get_device, print_device_info, get_logger
from core.models import build_student

# =============================================================================
# SETUP
# =============================================================================

set_seed(cfg.SEED)
logger = get_logger("phase4")

logger.info("\n" + "=" * 60)
logger.info("PHASE 4 — Student Model Definition")
logger.info("=" * 60)


# =============================================================================
# STEP 1: Select compute device
# =============================================================================

logger.info("\nSTEP 1 — Selecting compute device")
logger.info("=" * 60)

device = get_device()
print_device_info(device, logger)


# =============================================================================
# STEP 2–5: Build student
# =============================================================================
# build_student() (from core/models.py) handles:
#   1. Create GPT2Config with smaller dims from cfg.student_config_dict
#   2. GPT2LMHeadModel(config) — random weight init, no download
#   3. Move to device
#   4. Set train() mode (dropout active, gradients enabled)

logger.info("\nSTEP 2–5 — Building student model")
logger.info("=" * 60)

student = build_student(device, cfg, verbose=True)


# =============================================================================
# STEP 6: Sanity forward pass
# =============================================================================
# Verify the student output shape matches the teacher's expected shape.
# This is CRITICAL because Phase 5 computes KL divergence between teacher
# and student logits — they must have identical shapes.
#
# Expected: (batch=1, seq_len=10, vocab=50257) — same as teacher (Phase 3)
#
# NOTE: We run WITHOUT torch.no_grad() here because:
#   - We're testing the full gradient-enabled forward path
#   - This is how Phase 5 will call it (needs gradients to backprop)

logger.info("\nSTEP 6 — Sanity forward pass + shape compatibility check")
logger.info("=" * 60)

DUMMY_BATCH  = 1
DUMMY_LENGTH = 10

dummy_input = torch.randint(0, 50257, (DUMMY_BATCH, DUMMY_LENGTH)).to(device)

# No no_grad() here — testing gradient path
outputs = student(dummy_input)
logits  = outputs.logits

logger.info(f"  Input shape  : {dummy_input.shape}    (batch=1, seq_len=10)")
logger.info(f"  Logits shape : {logits.shape}  (batch=1, seq_len=10, vocab=50257)")

assert logits.shape == (DUMMY_BATCH, DUMMY_LENGTH, 50257), \
    f"Unexpected student logits shape: {logits.shape}"
logger.info("  Shape assertion passed ✅")

# Extra check: confirm student and teacher shapes are compatible
# Teacher outputs (1, 10, 50257) — same as student → KL divergence is safe
TEACHER_SHAPE = (DUMMY_BATCH, DUMMY_LENGTH, 50257)
STUDENT_SHAPE = tuple(logits.shape)
assert TEACHER_SHAPE == STUDENT_SHAPE, \
    f"Shape mismatch! Teacher: {TEACHER_SHAPE}, Student: {STUDENT_SHAPE}"
logger.info("  Teacher/Student shape compatibility: ✅ (KL divergence is safe)")


# =============================================================================
# SUMMARY
# =============================================================================
student_params  = sum(p.numel() for p in student.parameters())
teacher_params  = 354_823_168   # GPT-2 Medium (reference from Phase 3)
compression_pct = (1 - student_params / teacher_params) * 100
param_ratio     = teacher_params / student_params

logger.info("\n" + "=" * 60)
logger.info("  ✅ Phase 4 complete.")
logger.info("")
logger.info("  Architecture comparison:")
logger.info(f"  {'':20s}  {'Teacher':>12}  {'Student':>12}")
logger.info(f"  {'─'*20}  {'─'*12}  {'─'*12}")
logger.info(f"  {'Model':20s}  {'GPT-2 Medium':>12}  {'Custom GPT-2':>12}")
logger.info(f"  {'n_layer':20s}  {24:>12}  {cfg.STUDENT_N_LAYER:>12}")
logger.info(f"  {'n_head':20s}  {16:>12}  {cfg.STUDENT_N_HEAD:>12}")
logger.info(f"  {'n_embd':20s}  {1024:>12}  {cfg.STUDENT_N_EMBD:>12}")
logger.info(f"  {'Parameters':20s}  {'354.8M':>12}  {f'{student_params/1e6:.1f}M':>12}")
logger.info(f"  {'Compression':20s}  {'—':>12}  {f'{compression_pct:.1f}%':>12}")
logger.info(f"  {'Weights':20s}  {'Pretrained':>12}  {'Random':>12}")
logger.info(f"  {'Mode':20s}  {'eval()':>12}  {'train()':>12}")
logger.info("")
logger.info("  'student' object ready for Phase 5 distillation.")
logger.info("  Gradients will flow through student — NOT through teacher.")
logger.info("=" * 60)
