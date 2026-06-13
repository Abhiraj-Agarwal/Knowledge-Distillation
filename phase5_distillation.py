# =============================================================================
# phase5_distillation.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 5 of the Knowledge Distillation pipeline — The core training script.
#   This is where the actual knowledge transfer happens: the student model
#   learns to mimic the teacher's output distributions over the Finance dataset.
#
# WHAT THIS FILE DOES:
#   Step 1: Device + AMP (mixed precision) setup
#   Step 2: Load tokenizer + build DataLoaders
#   Step 3: Load teacher (GPT-2 Medium, frozen) and build student (random init)
#   Step 4: Run the full distillation training loop (all epochs)
#             — KD loss = 0.7 × KL(soft) + 0.3 × CE(hard)
#             — AdamW optimizer with linear warmup + decay
#             — AMP gradient scaling for GPU efficiency
#             — Checkpoint saved on every val loss improvement
#             — W&B experiment tracking (loss curves, perplexity, LR)
#
# TRAINING MODE FLAG:
#   LOCAL_TEST = True  → 5 batches only (fast, CPU-safe, code verification)
#   LOCAL_TEST = False → full 3-epoch training (requires GPU for speed)
#   Set via config: cfg.LOCAL_TEST = False  before running
#
# W&B TRACKING:
#   Training curves are logged to Weights & Biases for real-time monitoring.
#   Set WANDB_API_KEY in .env file or run: wandb login
#   Disable W&B by setting cfg.WANDB_ENABLED = False
#
# IMPROVEMENTS OVER ORIGINAL:
#   - Bug fix: AMP GradScaler now uses correct device string ("cuda")
#   - Bug fix: autocast device type is now conditional on device availability
#   - Added W&B integration for experiment tracking
#   - Added structured logging (to file + console)
#   - Training log exported to JSON (for RAG knowledge base)
#   - Clean imports from core/ — no duplicated code
#   - Training can be resumed from existing checkpoint
#
# HOW TO RUN:
#   python phase5_distillation.py                    # uses cfg.LOCAL_TEST flag
#   python phase5_distillation.py --full             # override: full training
#   python phase5_distillation.py --test             # override: LOCAL_TEST mode
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import argparse

from core.config       import cfg
from core.utils        import set_seed, get_device, print_device_info, get_logger
from core.data         import build_dataloaders, get_tokenizer
from core.models       import load_teacher, build_student
from core.distillation import run_distillation


# =============================================================================
# CLI ARGUMENT PARSING
# =============================================================================
# Allows overriding the LOCAL_TEST flag from the command line without
# editing config.py — useful for quick one-off runs.

parser = argparse.ArgumentParser(description="Phase 5 — Knowledge Distillation Training")
group  = parser.add_mutually_exclusive_group()
group.add_argument("--full", action="store_true", help="Run full training (3 epochs)")
group.add_argument("--test", action="store_true", help="Run LOCAL_TEST (5 batches only)")
args = parser.parse_args()

if args.full:
    cfg.LOCAL_TEST = False
elif args.test:
    cfg.LOCAL_TEST = True
# Otherwise use whatever is set in config.py


# =============================================================================
# SETUP
# =============================================================================

set_seed(cfg.SEED)
logger = get_logger("phase5")

logger.info("\n" + "=" * 60)
logger.info("PHASE 5 — Knowledge Distillation Training")
logger.info("=" * 60)
logger.info(f"  Mode       : {'LOCAL_TEST (5 batches)' if cfg.LOCAL_TEST else 'FULL TRAINING'}")
logger.info(f"  Temperature: {cfg.TEMPERATURE}  |  Alpha: {cfg.ALPHA}")
logger.info(f"  Epochs     : {cfg.NUM_EPOCHS}")
logger.info(f"  LR         : {cfg.LEARNING_RATE}")
logger.info(f"  W&B        : {'enabled' if cfg.WANDB_ENABLED else 'disabled'}")


# =============================================================================
# STEP 1: Device setup
# =============================================================================

logger.info("\nSTEP 1 — Device setup")
logger.info("=" * 60)

device = get_device()
print_device_info(device, logger)

use_amp = (device.type == "cuda")
logger.info(f"  Mixed precision: {'enabled (fp16)' if use_amp else 'disabled (fp32 only)'}")


# =============================================================================
# STEP 2: Load data
# =============================================================================

logger.info("\nSTEP 2 — Loading data")
logger.info("=" * 60)

tokenizer                = get_tokenizer(cfg)
train_loader, val_loader = build_dataloaders(tokenizer, cfg, verbose=True)

logger.info(f"  Train batches: {len(train_loader):,}")
logger.info(f"  Val   batches: {len(val_loader):,}")


# =============================================================================
# STEP 3: Load models
# =============================================================================

logger.info("\nSTEP 3 — Loading models")
logger.info("=" * 60)

teacher = load_teacher(device, cfg, verbose=True)
student = build_student(device, cfg, verbose=True)


# =============================================================================
# STEP 4: Run distillation
# =============================================================================
# run_distillation() from core/distillation.py handles:
#   - Optimizer (AdamW) + LR scheduler (warmup + decay)
#   - AMP gradient scaling
#   - Per-step loss logging (to file + W&B)
#   - Per-epoch validation + checkpoint saving
#   - Training log export to JSON

logger.info("\nSTEP 4 — Starting distillation training loop")
logger.info("=" * 60)

summary = run_distillation(
    teacher=teacher,
    student=student,
    train_loader=train_loader,
    val_loader=val_loader,
    tokenizer=tokenizer,
    cfg=cfg,
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

logger.info("\n" + "=" * 60)
if cfg.LOCAL_TEST:
    logger.info("  ✅ Phase 5 LOCAL_TEST complete.")
    logger.info("     Set cfg.LOCAL_TEST = False for full training.")
else:
    logger.info("  ✅ Phase 5 FULL TRAINING complete.")
    logger.info(f"     Best val loss  : {summary['best_val_loss']:.4f}")
    logger.info(f"     Total steps    : {summary['total_steps']:,}")
    logger.info(f"     Checkpoint     : {summary['checkpoint_path']}")
    logger.info("     Ready for Phase 6 evaluation.")
logger.info("=" * 60)
