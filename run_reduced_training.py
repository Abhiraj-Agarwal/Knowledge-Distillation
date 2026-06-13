# =============================================================================
# run_reduced_training.py
# =============================================================================
# One-off script: trains the student model for ~500-600 steps on a smaller
# subset of the dataset (instead of the full ~16,875-step / multi-hour run).
#
# The existing best_student_checkpoint.pt was saved after only 5 LOCAL_TEST
# steps (essentially random init, perplexity ~ ln(vocab_size)). This script
# overwrites it with a checkpoint trained on a real (smaller) run, which
# should move the student from "word salad" to roughly coherent text.
#
# Backup of the old checkpoint: best_student_checkpoint_5step.bak.pt
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from core.config       import cfg
from core.utils        import set_seed, get_device, print_device_info, get_logger
from core.data         import build_dataloaders, get_tokenizer
from core.models       import load_teacher, build_student
from core.distillation import run_distillation

# ── Reduced-run overrides ───────────────────────────────────────────────────
cfg.LOCAL_TEST    = False        # full training loop (not the 5-batch debug mode)
cfg.NUM_SAMPLES   = 5_000        # vs. 50,000 in the full run
cfg.NUM_EPOCHS    = 1            # vs. 3 in the full run
cfg.WARMUP_STEPS  = 50           # vs. 500 in the full run
cfg.LOG_EVERY     = 25           # vs. 100 in the full run
cfg.WANDB_ENABLED = False        # skip experiment tracking for this one-off run

set_seed(cfg.SEED)
logger = get_logger("reduced_training")

logger.info("\n" + "=" * 60)
logger.info("REDUCED TRAINING RUN — student checkpoint refresh")
logger.info("=" * 60)
logger.info(f"  NUM_SAMPLES  : {cfg.NUM_SAMPLES}")
logger.info(f"  NUM_EPOCHS   : {cfg.NUM_EPOCHS}")
logger.info(f"  WARMUP_STEPS : {cfg.WARMUP_STEPS}")
logger.info(f"  LR           : {cfg.LEARNING_RATE}")

device = get_device()
print_device_info(device, logger)

tokenizer                = get_tokenizer(cfg)
train_loader, val_loader = build_dataloaders(tokenizer, cfg, verbose=True)

logger.info(f"  Train batches: {len(train_loader):,}")
logger.info(f"  Val   batches: {len(val_loader):,}")

teacher = load_teacher(device, cfg, verbose=True)
student = build_student(device, cfg, verbose=True)

summary = run_distillation(
    teacher=teacher,
    student=student,
    train_loader=train_loader,
    val_loader=val_loader,
    tokenizer=tokenizer,
    cfg=cfg,
)

logger.info("\n" + "=" * 60)
logger.info("  ✅ Reduced training run complete.")
logger.info(f"     Best val loss : {summary['best_val_loss']:.4f}")
logger.info(f"     Total steps   : {summary['total_steps']:,}")
logger.info(f"     Checkpoint    : {summary['checkpoint_path']}")
logger.info("=" * 60)
