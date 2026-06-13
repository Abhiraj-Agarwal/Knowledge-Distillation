# =============================================================================
# phase6_evaluation.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 6 of the Knowledge Distillation pipeline — Model Evaluation.
#   Loads both teacher and student models and benchmarks them side-by-side
#   on language quality (perplexity), inference speed (latency), and model
#   size (parameters, disk footprint).
#
# WHAT THIS FILE DOES:
#   Step 1: Load tokenizer and validation DataLoader
#   Step 2: Load teacher (GPT-2 Medium, pretrained)
#   Step 3: Load student from saved checkpoint (best_student_checkpoint.pt)
#   Step 4: Compute perplexity for both models on 20 validation batches
#   Step 5: Measure inference latency (50 forward passes each)
#   Step 6: Print comparison table
#   Step 7: Generate quality comparison chart → evaluation_accuracy.png
#   Step 8: Generate speed comparison chart   → evaluation_speed.png
#   Step 9: Export all metrics to outputs/results.json
#
# PNG MANAGEMENT:
#   OLD chart files are DELETED before new ones are written.
#   This ensures evaluation_accuracy.png and evaluation_speed.png
#   always reflect the LATEST evaluation run — never stale results.
#
# CHART LOCATIONS:
#   outputs/plots/evaluation_accuracy.png  ← perplexity comparison
#   outputs/plots/evaluation_speed.png     ← latency + model size
#
# METRICS FILE:
#   outputs/results.json  ← structured JSON used by the RAG knowledge base
#
# HOW TO RUN:
#   python phase6_evaluation.py
#
# REQUIREMENTS:
#   Requires best_student_checkpoint.pt (from Phase 5).
#   If not found, the script will tell you to run Phase 5 first.
# =============================================================================

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from core.config     import cfg
from core.utils      import set_seed, get_device, print_device_info, get_logger
from core.data       import build_val_loader_only, get_tokenizer
from core.models     import load_teacher, load_student_from_ckpt
from core.evaluation import run_full_evaluation


# =============================================================================
# SETUP
# =============================================================================

set_seed(cfg.SEED)
logger = get_logger("phase6")

logger.info("\n" + "=" * 60)
logger.info("PHASE 6 — Teacher vs Student Evaluation")
logger.info("=" * 60)


# =============================================================================
# STEP 1: Device
# =============================================================================

logger.info("\nSTEP 1 — Device")
logger.info("=" * 60)

device = get_device()
print_device_info(device, logger)


# =============================================================================
# STEP 2: Load tokenizer + validation data
# =============================================================================
# Using build_val_loader_only() — skips loading the full train set.
# Only the validation split is needed for evaluation.

logger.info("\nSTEP 2 — Loading tokenizer and validation data")
logger.info("=" * 60)

tokenizer  = get_tokenizer(cfg)
val_loader = build_val_loader_only(tokenizer, cfg, verbose=True)


# =============================================================================
# STEP 3: Load teacher
# =============================================================================

logger.info("\nSTEP 3 — Loading teacher (GPT-2 Medium, pretrained)")
logger.info("=" * 60)

teacher = load_teacher(device, cfg, verbose=True)


# =============================================================================
# STEP 4: Load student from checkpoint
# =============================================================================
# load_student_from_ckpt() will exit cleanly with a message if the
# checkpoint doesn't exist (rather than crashing with a confusing error).

logger.info("\nSTEP 4 — Loading student from checkpoint")
logger.info("=" * 60)

student, ckpt_meta = load_student_from_ckpt(
    cfg.STUDENT_CHECKPOINT, device, cfg, verbose=True
)

logger.info(f"  Checkpoint epoch    : {ckpt_meta['epoch']}")
logger.info(f"  Best val loss       : {ckpt_meta['val_loss']:.4f}")
logger.info(f"  Best val perplexity : {ckpt_meta['val_perplexity']:.2f}")


# =============================================================================
# STEP 5–9: Run full evaluation
# =============================================================================
# run_full_evaluation() from core/evaluation.py handles:
#   - Perplexity computation (token-level CE loss)
#   - Latency benchmarking (50 forward passes, 5 warmup)
#   - Comparison table printing
#   - Chart generation (OLD PNGs deleted, NEW ones saved)
#   - JSON metrics export

logger.info("\nSTEP 5–9 — Running full evaluation pipeline")
logger.info("=" * 60)

results = run_full_evaluation(
    teacher=teacher,
    student=student,
    val_loader=val_loader,
    tokenizer=tokenizer,
    student_checkpoint_path=cfg.STUDENT_CHECKPOINT,
    cfg=cfg,
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

logger.info("\n" + "=" * 60)
logger.info("  ✅ Phase 6 complete — Knowledge Distillation Evaluation")
logger.info("")
logger.info("  Key results:")
logger.info(f"    Teacher PPL  : {results['teacher']['perplexity']}")
logger.info(f"    Student PPL  : {results['student']['perplexity']}")
logger.info(f"    Speedup      : {results['comparison']['speedup_x']}x")
logger.info(f"    Compression  : {results['comparison']['compression_pct']}%")
logger.info("")
logger.info(f"  Charts saved to : {cfg.PLOTS_DIR}/")
logger.info(f"  Metrics saved to: {cfg.METRICS_FILE}")
logger.info("=" * 60)
