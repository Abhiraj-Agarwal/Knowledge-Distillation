# =============================================================================
# core/distillation.py
# =============================================================================
# PURPOSE:
#   The heart of the Knowledge Distillation pipeline.
#   Contains the KD loss function, the full training loop, validation,
#   and checkpoint management — all tightly integrated with W&B tracking.
#
# KEY CONCEPTS:
#   Knowledge Distillation Loss:
#     L_total = α × L_KL(soft targets) + (1 - α) × L_CE(hard labels)
#
#   - L_KL: KL Divergence between teacher's soft distribution and student's.
#     Both distributions are SOFTENED with temperature T before comparison.
#     This is scaled by T² to preserve gradient magnitudes (Hinton et al.)
#
#   - L_CE: Standard cross-entropy between student predictions and ground-truth.
#     Keeps student grounded in actual correct token predictions.
#
#   - Temperature T: Higher T → softer distributions → more transfer of
#     "what the teacher almost predicted" (dark knowledge)
#
#   - Alpha α: Weight between KL (soft) and CE (hard). α=0.7 means 70% KL.
#
# KEY FUNCTIONS:
#   distillation_loss()  : Compute the combined KD loss
#   validate()           : Evaluate on validation set, return loss + perplexity
#   train_one_epoch()    : Run one full training epoch
#   run_distillation()   : Main training loop (all epochs + W&B logging)
#
# USAGE:
#   from core.distillation import run_distillation
#   run_distillation(teacher, student, train_loader, val_loader, tokenizer, cfg)
# =============================================================================

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.amp import GradScaler, autocast
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from torch.utils.data import DataLoader

from core.config import Config, cfg
from core.utils import get_logger, save_json

# W&B import (graceful fallback if not installed)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# =============================================================================
# KD LOSS FUNCTION
# =============================================================================

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels:         torch.Tensor,
    temperature:    float = 3.0,
    alpha:          float = 0.7,
    pad_token_id:   int   = 50256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the combined Knowledge Distillation loss.

    Formula:
        L = α × KL(student_probs || teacher_probs) × T²
          + (1 - α) × CE(student_logits, hard_labels)

    The T² scaling on KL loss ensures gradient magnitudes remain comparable
    between the soft and hard loss terms regardless of temperature (Hinton et al.)

    Args:
        student_logits: Raw student output  [B, L, V]
        teacher_logits: Raw teacher output  [B, L, V]  (detached, no grad)
        labels:         Ground-truth token IDs [B, L]
        temperature:    Softening temperature T (default 3.0)
        alpha:          Weight for KL term (default 0.7)
        pad_token_id:   Token ID to ignore in CE loss (padding)

    Returns:
        tuple: (total_loss, kl_loss, ce_loss) — all scalar tensors
    """
    B, L, V = student_logits.shape

    # ── Soft targets (KL divergence) ─────────────────────────────────────────
    # Apply temperature scaling to get softer probability distributions
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs     = F.softmax(teacher_logits / temperature,     dim=-1)

    # Detach teacher — we never backprop through it
    teacher_probs = teacher_probs.detach()

    # KL divergence: how much does student's distribution diverge from teacher's?
    # F.kl_div(log_input, target) — expects log-probabilities for input
    # reduction="batchmean": sum over vocab, divide by batch size (correct KL normalisation)
    kl_loss = F.kl_div(
        student_log_probs.view(-1, V),  # Flatten: [B*L, V]
        teacher_probs.view(-1, V),      # Flatten: [B*L, V]
        reduction="batchmean",
    )
    # Scale by T² to compensate for the /T operation on logits
    # (Without T², gradients would be T times smaller for KL than CE)
    kl_loss = kl_loss * (temperature ** 2)

    # ── Hard targets (Cross-Entropy) ─────────────────────────────────────────
    # Teacher's logits are NOT used here — we compare directly against true tokens
    # Shift: predict token at position i+1 from position i
    # student_logits[:, :-1, :] — all positions except last (predictions)
    # labels[:, 1:]              — all positions except first  (targets)
    ce_loss = F.cross_entropy(
        student_logits[:, :-1, :].reshape(-1, V),  # [B*(L-1), V]
        labels[:, 1:].reshape(-1),                  # [B*(L-1)]
        ignore_index=pad_token_id,   # Don't penalise padding tokens
    )

    # ── Combine losses ────────────────────────────────────────────────────────
    total_loss = alpha * kl_loss + (1.0 - alpha) * ce_loss

    return total_loss, kl_loss, ce_loss


# =============================================================================
# VALIDATION
# =============================================================================

def validate(
    student:    GPT2LMHeadModel,
    teacher:    GPT2LMHeadModel,
    val_loader: DataLoader,
    device:     torch.device,
    use_amp:    bool,
    cfg:        Config = cfg,
) -> tuple[float, float]:
    """
    Evaluate the student model on the validation set.

    Computes:
      - Average distillation loss (KL + CE combined)
      - Perplexity: exp(mean_CE_loss) — measures language model quality
        Lower perplexity = better language model.

    Args:
        student:    Student model (will be set to eval then back to train)
        teacher:    Frozen teacher model
        val_loader: Validation DataLoader
        device:     Compute device
        use_amp:    Whether to use mixed precision (FP16)
        cfg:        Project config

    Returns:
        tuple: (avg_val_loss, perplexity)
    """
    student.eval()
    total_loss = 0.0
    total_ce   = 0.0
    n_batches  = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)

            with autocast("cuda", enabled=use_amp):
                teacher_out = teacher(input_ids)
                student_out = student(input_ids)

                loss, _, ce = distillation_loss(
                    student_out.logits,
                    teacher_out.logits,
                    labels,
                    temperature=cfg.TEMPERATURE,
                    alpha=cfg.ALPHA,
                    pad_token_id=cfg.STUDENT_VOCAB_SIZE - 1,  # EOS = pad token
                )

            total_loss += loss.item()
            total_ce   += ce.item()
            n_batches  += 1

            # LOCAL_TEST: evaluate only 5 batches for fast code verification
            if cfg.LOCAL_TEST and n_batches >= 5:
                break

    student.train()   # Restore training mode

    avg_loss   = total_loss / n_batches
    avg_ce     = total_ce   / n_batches
    # Clamp CE at 20 to avoid math.exp overflow for untrained models
    perplexity = math.exp(min(avg_ce, 20.0))

    return avg_loss, perplexity


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def run_distillation(
    teacher:      GPT2LMHeadModel,
    student:      GPT2LMHeadModel,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    tokenizer:    GPT2Tokenizer,
    cfg:          Config = cfg,
) -> dict:
    """
    Run the complete Knowledge Distillation training loop.

    Features:
      - Mixed precision (AMP) on GPU for faster training
      - Gradient clipping to prevent exploding gradients
      - Linear warmup + linear decay LR schedule
      - Checkpoint saving on validation loss improvement
      - W&B experiment tracking (if enabled and installed)
      - Resume from checkpoint if one exists

    Args:
        teacher:      Frozen teacher model (GPT-2 Medium)
        student:      Randomly-initialized student model
        train_loader: Training DataLoader
        val_loader:   Validation DataLoader
        tokenizer:    GPT2Tokenizer (for metadata)
        cfg:          Project config

    Returns:
        dict: Training summary (best val loss, final perplexity, checkpoint path)
    """
    logger = get_logger("distillation", cfg.LOGS_DIR)
    device  = next(student.parameters()).device
    use_amp = (device.type == "cuda")  # AMP only works on CUDA

    logger.info("=" * 60)
    logger.info("KNOWLEDGE DISTILLATION TRAINING")
    logger.info("=" * 60)
    logger.info(f"  Device    : {device}")
    logger.info(f"  AMP       : {'enabled (fp16)' if use_amp else 'disabled (fp32)'}")
    logger.info(f"  Mode      : {'LOCAL_TEST (5 batches)' if cfg.LOCAL_TEST else 'FULL TRAINING'}")
    logger.info(f"  Temperature: {cfg.TEMPERATURE}")
    logger.info(f"  Alpha      : {cfg.ALPHA}")
    logger.info(f"  LR         : {cfg.LEARNING_RATE}")
    logger.info(f"  Epochs     : {cfg.NUM_EPOCHS}")

    # ── W&B Initialisation ────────────────────────────────────────────────────
    use_wandb = cfg.WANDB_ENABLED and WANDB_AVAILABLE and not cfg.LOCAL_TEST
    if use_wandb:
        wandb.init(
            project=cfg.WANDB_PROJECT,
            entity=cfg.WANDB_ENTITY,
            config={
                "temperature": cfg.TEMPERATURE,
                "alpha":       cfg.ALPHA,
                "lr":          cfg.LEARNING_RATE,
                "warmup_steps": cfg.WARMUP_STEPS,
                "weight_decay": cfg.WEIGHT_DECAY,
                "batch_size":   cfg.BATCH_SIZE,
                "num_epochs":   cfg.NUM_EPOCHS,
                "max_length":   cfg.MAX_LENGTH,
                "student_n_layer": cfg.STUDENT_N_LAYER,
                "student_n_embd":  cfg.STUDENT_N_EMBD,
                "student_n_head":  cfg.STUDENT_N_HEAD,
            },
            name=f"kd_T{cfg.TEMPERATURE}_a{cfg.ALPHA}",
        )
        logger.info("  W&B       : enabled ✅")
    elif cfg.WANDB_ENABLED and not WANDB_AVAILABLE:
        logger.warning("  W&B       : ⚠ wandb not installed. pip install wandb")
    else:
        logger.info("  W&B       : disabled (LOCAL_TEST mode)")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    optimizer = AdamW(
        student.parameters(),       # Only student params — teacher is frozen
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
        betas=(cfg.ADAM_BETA1, cfg.ADAM_BETA2),
        eps=cfg.ADAM_EPS,
    )

    # ── LR Schedule: linear warmup → linear decay ─────────────────────────────
    epochs_to_run = 1 if cfg.LOCAL_TEST else cfg.NUM_EPOCHS
    total_steps   = epochs_to_run * len(train_loader)
    warmup_steps  = cfg.WARMUP_STEPS

    def lr_lambda(current_step: int) -> float:
        """Linearly warm up for warmup_steps, then linearly decay to 0."""
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 1.0 - progress)

    scheduler = LambdaLR(optimizer, lr_lambda)
    scaler    = GradScaler("cuda", enabled=use_amp)   # AMP gradient scaler

    # ── Training state ─────────────────────────────────────────────────────────
    best_val_loss   = float("inf")
    checkpoint_path = cfg.STUDENT_CHECKPOINT
    global_step     = 0
    training_log    = []   # Stores loss history for JSON export + W&B

    # ── TRAINING LOOP ─────────────────────────────────────────────────────────
    for epoch in range(1, epochs_to_run + 1):
        student.train()
        epoch_start  = time.time()
        epoch_loss   = 0.0
        epoch_kl     = 0.0
        epoch_ce     = 0.0
        batches_done = 0

        logger.info(f"\n  ├── Epoch {epoch}/{epochs_to_run}")

        for batch_idx, batch in enumerate(train_loader):

            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            optimizer.zero_grad()

            # AMP autocast: computes in fp16 where safe, fp32 where needed
            with autocast("cuda", enabled=use_amp):
                # Teacher: no_grad — we only need its logits, not gradients
                with torch.no_grad():
                    teacher_out = teacher(input_ids, attention_mask=attention_mask)

                # Student: gradients DO flow here for backprop
                student_out = student(input_ids, attention_mask=attention_mask)

                loss, kl_loss, ce_loss = distillation_loss(
                    student_out.logits,
                    teacher_out.logits,
                    labels,
                    temperature=cfg.TEMPERATURE,
                    alpha=cfg.ALPHA,
                    pad_token_id=tokenizer.pad_token_id,
                )

            # Backward pass with AMP gradient scaling
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            # Gradient clipping: prevents exploding gradients in early training
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=cfg.GRAD_CLIP)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # ── Accumulate stats ──────────────────────────────────────────────
            global_step  += 1
            batches_done += 1
            epoch_loss   += loss.item()
            epoch_kl     += kl_loss.item()
            epoch_ce     += ce_loss.item()

            # ── Logging ───────────────────────────────────────────────────────
            if global_step % cfg.LOG_EVERY == 0 or (cfg.LOCAL_TEST and batch_idx < 5):
                avg_loss = epoch_loss / batches_done
                avg_kl   = epoch_kl   / batches_done
                avg_ce   = epoch_ce   / batches_done
                lr_now   = scheduler.get_last_lr()[0]
                elapsed  = time.time() - epoch_start

                log_entry = {
                    "step":    global_step,
                    "epoch":   epoch,
                    "loss":    round(avg_loss, 5),
                    "kl_loss": round(avg_kl,   5),
                    "ce_loss": round(avg_ce,   5),
                    "lr":      round(lr_now,   8),
                    "time_s":  round(elapsed,  1),
                }
                training_log.append(log_entry)

                logger.info(
                    f"  │  step {global_step:>5}  "
                    f"loss={avg_loss:.4f}  kl={avg_kl:.4f}  "
                    f"ce={avg_ce:.4f}  lr={lr_now:.2e}  ({elapsed:.0f}s)"
                )

                if use_wandb:
                    wandb.log({
                        "train/loss":    avg_loss,
                        "train/kl_loss": avg_kl,
                        "train/ce_loss": avg_ce,
                        "train/lr":      lr_now,
                        "epoch":         epoch,
                    }, step=global_step)

            # LOCAL_TEST: stop after 5 batches
            if cfg.LOCAL_TEST and batches_done >= 5:
                break

        # ── End of epoch: validation ──────────────────────────────────────────
        logger.info(f"  │  Running validation...")
        val_loss, val_ppl = validate(student, teacher, val_loader, device, use_amp, cfg)
        epoch_elapsed = time.time() - epoch_start

        logger.info(f"  │  Epoch {epoch} summary:")
        logger.info(f"  │    Train loss (avg) : {epoch_loss/batches_done:.4f}")
        logger.info(f"  │    Val loss         : {val_loss:.4f}")
        logger.info(f"  │    Val perplexity   : {val_ppl:.2f}")
        logger.info(f"  │    Time             : {epoch_elapsed:.1f}s")

        if use_wandb:
            wandb.log({
                "val/loss":       val_loss,
                "val/perplexity": val_ppl,
                "epoch":          epoch,
            }, step=global_step)

        # ── Save best checkpoint ───────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch":               epoch,
                "global_step":         global_step,
                "model_state_dict":    student.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss":            val_loss,
                "val_perplexity":      val_ppl,
                "student_config":      cfg.student_config_dict,
            }, checkpoint_path)
            logger.info(f"  │    ✅ Best checkpoint saved → {checkpoint_path}")

            if use_wandb:
                wandb.save(checkpoint_path)

        logger.info(f"  └{'─' * 55}")

    # ── Export training log as JSON (used by RAG knowledge base) ─────────────
    save_json({"training_log": training_log}, f"{cfg.LOGS_DIR}/training_log.json")

    # ── W&B finish ────────────────────────────────────────────────────────────
    if use_wandb:
        wandb.finish()

    summary = {
        "best_val_loss":   best_val_loss,
        "total_steps":     global_step,
        "checkpoint_path": checkpoint_path,
    }

    logger.info("=" * 60)
    if cfg.LOCAL_TEST:
        logger.info("  ✅ Phase 5 LOCAL_TEST complete.")
    else:
        logger.info(f"  ✅ Phase 5 FULL TRAINING complete.")
        logger.info(f"     Best val loss : {best_val_loss:.4f}")
        logger.info(f"     Checkpoint    : {checkpoint_path}")
    logger.info("=" * 60)

    return summary
