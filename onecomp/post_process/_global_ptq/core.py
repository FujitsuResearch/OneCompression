"""Core KL-distillation training loop for global PTQ.

Includes the main distillation loop, evaluation helpers, and LR schedule.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii, Keiji Kimura, Yuma Ichikawa

"""

import contextlib
import gc
import math
from logging import getLogger
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..quantization_training_state import (
    QuantizationTrainingState,
    QuantizationTrainingStateFactory,
    decorate_quantization_training_state,
)
from ..training_extension import TrainingExtension, TrainingOutcome
from .extension_runtime import (
    TrainingExtensionTransaction,
    build_training_context,
    manage_extension_transactions,
)
from .helpers import (
    detect_quantization_method,
    disable_gradient_checkpointing,
    enable_gradient_checkpointing,
    get_logits,
    remove_input_require_grads,
)
from .losses import compute_kl_loss
from .training_state import _QuantizationTrainingState

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


def cosine_warmup_lr_lambda(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> float:
    """Warmup-then-cosine-decay multiplier for ``LambdaLR``."""
    if step < warmup_steps:
        return max(step / max(warmup_steps, 1), 1e-6)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_kl(
    model: nn.Module,
    teacher_model: nn.Module,
    dataloader: List[torch.Tensor],
    dev: torch.device,
    temperature: float = 1.0,
    teacher_dev: Optional[torch.device] = None,
) -> float:
    """Mean KL divergence, optionally running teacher on another device."""
    teacher_dev = teacher_dev or dev
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for input_ids in dataloader:
        input_ids = input_ids.to(dev)
        logits_s = get_logits(model(input_ids))
        logits_t = _get_teacher_logits(teacher_model, input_ids, teacher_dev, dev)
        total += compute_kl_loss(logits_t, logits_s, temperature).item()
        n += 1
    if was_training:
        model.train()
    return total / max(n, 1)


def clip_and_step(
    optimizer: torch.optim.Optimizer,
    param_groups: list,
    grad_clip: float,
) -> None:
    """Gradient clipping followed by an optimizer step."""
    if grad_clip > 0:
        all_params = [p for pg in param_groups for p in pg["params"]]
        nn.utils.clip_grad_norm_(all_params, grad_clip)
    optimizer.step()


# ---------------------------------------------------------------------------
# Calibration data → simple batch list
# ---------------------------------------------------------------------------


def _prepare_dataloader(
    model_config,
    model: nn.Module,
    calibration_config,
) -> List[torch.Tensor]:
    """Build a list of ``input_ids`` tensors from onecomp calibration utils.

    Each element is a ``(1, seq_len)`` tensor on CPU.
    """
    from ...calibration import CalibrationConfig, prepare_calibration_dataset

    tokenizer = model_config.load_tokenizer()
    cal = prepare_calibration_dataset(
        tokenizer=tokenizer,
        device="cpu",
        calibration_config=calibration_config,
        model=model,
        logger=logger,
    )
    input_ids = cal["input_ids"]
    return [input_ids[i : i + 1] for i in range(input_ids.size(0))]


# ---------------------------------------------------------------------------
# NaN / Inf guard
# ---------------------------------------------------------------------------


def _has_nan_grad(param_groups: list) -> bool:
    """Return True if any trainable parameter has NaN or Inf gradients."""
    for pg in param_groups:
        for p in pg["params"]:
            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                return True
    return False


@torch.no_grad()
def _get_teacher_logits(
    teacher_model: nn.Module,
    input_ids: torch.Tensor,
    teacher_dev: torch.device,
    student_dev: torch.device,
) -> torch.Tensor:
    """Run the teacher on its device and return logits on the student device."""
    logits = get_logits(teacher_model(input_ids.to(teacher_dev)))
    return logits if teacher_dev == student_dev else logits.to(student_dev)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@manage_extension_transactions
def run_kl_distillation(
    quantized_model: nn.Module,
    model_config,
    *,
    epochs: int = 5,
    gptq_lr: float = 1e-5,
    dbf_lr: float = 5e-5,
    optimize_binary: bool = False,
    mdbf_ste_k: float = 2.0,
    student_device: Optional[str] = None,
    teacher_device: Optional[str] = None,
    temperature: float = 1.0,
    grad_clip: float = 1.0,
    calibration_config=None,
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.01,
    eval_interval: int = 1,
    use_gradient_checkpointing: bool = True,
    early_stopping_patience: int = 0,
    use_mixed_precision: bool = False,
    grad_accum_steps: int = 1,
    training_extensions: tuple[TrainingExtension, ...] = (),
    training_state_factory: Optional[QuantizationTrainingStateFactory] = None,
    _extension_transactions: Optional[list[TrainingExtensionTransaction]] = None,
    _quantization_state: Optional[QuantizationTrainingState] = None,
) -> Dict:
    """Run KL-distillation global PTQ on a GPTQ, DBF, or MDBF model.

    The model is modified **in-place**.  Returns a results dict.
    """
    dev = torch.device(student_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    teacher_dev = torch.device(teacher_device) if teacher_device else dev

    # ------------------------------------------------------------------
    # 1. Detect method
    # ------------------------------------------------------------------
    method, detected_modules = detect_quantization_method(quantized_model)
    if method is None:
        logger.warning("No quantized layers detected — skipping global PTQ.")
        return {"global_executed": False, "reason": "not_quantized"}

    if method not in ("gptq", "dbf", "mdbf"):
        logger.info("Method '%s' detected — not supported.", method)
        return {"global_executed": False, "reason": f"unsupported_method_{method}"}

    logger.info("[Global PTQ] method=%s, modules=%d", method, len(detected_modules))

    # ------------------------------------------------------------------
    # 2. Calibration data
    # ------------------------------------------------------------------
    from ...calibration import CalibrationConfig

    if calibration_config is None:
        calibration_config = CalibrationConfig(num_calibration_samples=128)

    logger.info(
        "Loading calibration data (n=%d, len=%d)...",
        calibration_config.num_calibration_samples,
        calibration_config.max_length,
    )
    dataloader = _prepare_dataloader(
        model_config,
        quantized_model,
        calibration_config,
    )

    # ------------------------------------------------------------------
    # 3. Teacher model (FP16)
    # ------------------------------------------------------------------
    logger.info("Loading FP16 teacher model...")
    teacher_model = model_config.load_model(device_map="cpu")
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    if teacher_dev.type != "cpu":
        logger.info("Moving FP16 teacher model from CPU to %s.", teacher_dev)
        teacher_model.to(teacher_dev)

    # ------------------------------------------------------------------
    # 4. Move student to GPU and set up differentiable parameters
    # ------------------------------------------------------------------
    quantized_model.to(dev)
    _, detected_modules = detect_quantization_method(quantized_model)

    quantization_state = _quantization_state
    if quantization_state is None:
        quantization_state = _QuantizationTrainingState(
            method,
            detected_modules,
            {},
            optimize_binary=optimize_binary,
        )
        quantization_state = decorate_quantization_training_state(
            quantization_state,
            training_state_factory,
        )
    scaling_params, binary_params = quantization_state.setup(dev, ste_k=mdbf_ste_k)

    if method == "gptq":
        param_groups = [{"params": scaling_params, "lr": gptq_lr}]

        logger.info("Trainable: %d scales/zeros", len(scaling_params))

    elif method == "dbf":
        param_groups = [{"params": list(scaling_params), "lr": dbf_lr}]

        logger.info("Trainable: %d scaling", len(scaling_params))

    elif method == "mdbf":
        all_mdbf_params = list(scaling_params) + list(binary_params)
        param_groups = [{"params": all_mdbf_params, "lr": dbf_lr}]
        logger.info(
            "Trainable: %d amplitudes%s across %d MDBF modules",
            len(scaling_params),
            f", {len(binary_params)} binary" if binary_params else "",
            len(detected_modules),
        )

    param_groups = quantization_state.update_parameter_groups(param_groups)

    training_context = build_training_context(
        quantized_model,
        method,
        dev,
        sample_batches=tuple({"input_ids": input_ids} for input_ids in dataloader),
    )
    extension_transaction = TrainingExtensionTransaction(
        training_extensions,
        training_context,
    )
    if _extension_transactions is not None:
        _extension_transactions.append(extension_transaction)
    try:
        param_groups = extension_transaction.setup(param_groups)
    except Exception:
        extension_transaction.close()
        raise
    if (
        any(extension.controls_optimizer_step() for extension in training_extensions)
        and grad_accum_steps != 1
    ):
        raise ValueError("Optimizer step controllers require grad_accum_steps=1.")

    total_trainable = sum(len(pg["params"]) for pg in param_groups)
    if total_trainable == 0:
        logger.warning("No trainable parameters — skipping.")
        extension_transaction.finish(TrainingOutcome.SKIPPED)
        extension_error = extension_transaction.close()
        quantization_state.cleanup()
        quantized_model.cpu()
        del teacher_model
        gc.collect()
        torch.cuda.empty_cache()
        if extension_error is not None:
            raise extension_error
        return {"global_executed": False, "reason": "no_params"}

    extension_transaction.bind_reference_model(teacher_model)

    # ------------------------------------------------------------------
    # 5. Optimizer and LR scheduler
    # ------------------------------------------------------------------
    use_adamw = method == "gptq"
    for pg in param_groups:
        if use_adamw:
            pg.setdefault("weight_decay", 0.01)
        else:
            pg.setdefault("weight_decay", 0.0)
    optimizer = (torch.optim.AdamW if use_adamw else torch.optim.Adam)(param_groups)

    grad_accum_steps = max(1, grad_accum_steps)

    total_batches_all = epochs * len(dataloader)
    effective_total_steps = max(1, total_batches_all // grad_accum_steps)
    warmup_steps = int(effective_total_steps * warmup_ratio)
    use_lr_schedule = method == "gptq"
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None
    if use_lr_schedule:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: cosine_warmup_lr_lambda(
                step, effective_total_steps, warmup_steps, min_lr_ratio
            ),
        )

    # Gradient checkpointing
    grad_ckpt_enabled = False
    original_use_cache = getattr(getattr(quantized_model, "config", None), "use_cache", None)
    if use_gradient_checkpointing:
        if original_use_cache is not None:
            quantized_model.config.use_cache = False
        grad_ckpt_enabled = enable_gradient_checkpointing(quantized_model)
        if grad_ckpt_enabled:
            logger.info("Gradient checkpointing enabled")
            if hasattr(quantized_model, "enable_input_require_grads"):
                quantized_model.enable_input_require_grads()

    # Mixed precision context
    amp_ctx: contextlib.AbstractContextManager = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_mixed_precision and dev.type == "cuda"
        else contextlib.nullcontext()
    )
    if use_mixed_precision and dev.type == "cuda":
        logger.info("Mixed precision enabled (BF16 autocast)")

    # ------------------------------------------------------------------
    # 6. Initial state (for rollback)
    # ------------------------------------------------------------------
    initial_state = quantization_state.snapshot()
    prepared_extensions = extension_transaction.prepare_evaluation()
    quantization_state.prepare_evaluation(materialize_dbf=True)

    try:
        initial_kl = eval_kl(
            quantized_model,
            teacher_model,
            dataloader,
            dev,
            temperature,
            teacher_dev,
        )
        logger.info("Initial KL = %.6f", initial_kl)
    finally:
        quantization_state.resume_training()
        extension_transaction.resume_training(prepared_extensions)

    # ------------------------------------------------------------------
    # 7. Training loop
    # ------------------------------------------------------------------
    best_kl = initial_kl
    best_state = None
    best_extension_state = []
    has_best_state = False
    eval_interval = max(1, eval_interval)
    patience_counter = 0
    stopped_early = False
    total_batches = len(dataloader)

    try:
        for epoch in range(epochs):
            extension_transaction.on_epoch_start(epoch, epochs)
            quantized_model.train()
            epoch_kl, epoch_loss = 0.0, 0.0
            n_batches = 0

            for batch_idx, input_ids in enumerate(dataloader):
                input_ids = input_ids.to(dev)
                is_accum_boundary = (
                    batch_idx + 1
                ) % grad_accum_steps == 0 or batch_idx == total_batches - 1

                if batch_idx % grad_accum_steps == 0:
                    optimizer.zero_grad()

                def forward_loss() -> torch.Tensor:
                    with amp_ctx:
                        logits_s = get_logits(quantized_model(input_ids))
                        with torch.no_grad():
                            logits_t = _get_teacher_logits(
                                teacher_model,
                                input_ids,
                                teacher_dev,
                                dev,
                            )

                    current_loss = compute_kl_loss(logits_t, logits_s, temperature)
                    additional_loss = extension_transaction.additional_loss(
                        {"input_ids": input_ids},
                        logits_s,
                    )
                    if additional_loss is not None:
                        current_loss = current_loss + additional_loss
                    return current_loss

                loss = forward_loss()

                if torch.isnan(loss) or torch.isinf(loss):
                    optimizer.zero_grad()
                    continue

                (loss / grad_accum_steps).backward()

                if is_accum_boundary:
                    if _has_nan_grad(param_groups):
                        optimizer.zero_grad()
                        continue

                    def optimizer_closure() -> torch.Tensor:
                        second_loss = forward_loss()
                        if not (torch.isnan(second_loss) or torch.isinf(second_loss)):
                            second_loss.backward()
                        return second_loss

                    handled, step_completed = extension_transaction.optimizer_step(
                        optimizer,
                        optimizer_closure,
                        param_groups,
                        grad_clip,
                    )
                    if not handled:
                        clip_and_step(optimizer, param_groups, grad_clip)
                        step_completed = True
                    if step_completed:
                        extension_transaction.after_optimizer_step(optimizer)

                    if scheduler is not None and step_completed:
                        scheduler.step()

                epoch_kl += loss.item()
                epoch_loss += loss.item()
                n_batches += 1

            avg_kl = epoch_kl / max(n_batches, 1)

            # Periodic evaluation
            do_eval = ((epoch + 1) % eval_interval == 0) or (epoch == epochs - 1)
            if do_eval:
                prepared_extensions = extension_transaction.prepare_evaluation()
                quantization_state.prepare_evaluation(materialize_dbf=True)

                try:
                    current_kl = eval_kl(
                        quantized_model, teacher_model, dataloader, dev, temperature, teacher_dev
                    )
                    if current_kl < best_kl:
                        best_state = quantization_state.snapshot()
                        best_extension_state = extension_transaction.snapshot_evaluation_state()
                        has_best_state = True
                finally:
                    quantization_state.resume_training()
                    extension_transaction.resume_training(prepared_extensions)

                if current_kl < best_kl:
                    best_kl = current_kl
                    patience_counter = 0
                else:
                    patience_counter += 1

                logger.info(
                    "Epoch %d/%d: train_KL=%.6f | eval_KL=%.6f (best=%.6f)",
                    epoch + 1,
                    epochs,
                    avg_kl,
                    current_kl,
                    best_kl,
                )

                # Early stopping
                if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                    logger.info("Early stopping (patience=%d)", early_stopping_patience)
                    stopped_early = True
                    break
            else:
                logger.info("Epoch %d/%d: train_KL=%.6f", epoch + 1, epochs, avg_kl)

    finally:
        if grad_ckpt_enabled:
            disable_gradient_checkpointing(quantized_model)
            remove_input_require_grads(quantized_model)
        if original_use_cache is not None:
            quantized_model.config.use_cache = original_use_cache

    # ------------------------------------------------------------------
    # 8. Finalize
    # ------------------------------------------------------------------
    if has_best_state and best_kl < initial_kl:
        quantization_state.restore_snapshot(best_state)
        extension_transaction.restore_evaluation_state(best_extension_state)
        extension_transaction.commit_evaluation()
        logger.info("Loaded best state (KL=%.6f)", best_kl)
        training_outcome = TrainingOutcome.COMMITTED
    elif best_kl >= initial_kl:
        logger.info("No improvement — rolling back to initial state.")
        quantization_state.rollback(initial_state)
        best_kl = initial_kl
        training_outcome = TrainingOutcome.ROLLED_BACK
    else:
        quantization_state.commit()
        training_outcome = TrainingOutcome.COMMITTED

    quantization_state.cleanup()

    extension_transaction.finish(training_outcome)
    extension_error = extension_transaction.close()
    if extension_error is not None:
        raise extension_error

    # Final evaluation
    quantized_model.eval()
    final_kl = eval_kl(quantized_model, teacher_model, dataloader, dev, temperature, teacher_dev)

    # Cleanup
    del teacher_model
    gc.collect()
    torch.cuda.empty_cache()

    # Move model back to CPU (PostQuantizationProcess contract)
    quantized_model.cpu()
    for param in quantized_model.parameters():
        param.requires_grad = False
    improvement = ((initial_kl - final_kl) / max(initial_kl, 1e-10)) * 100.0
    logger.info("KL: %.6f -> %.6f (%.2f%%)", initial_kl, final_kl, improvement)

    return {
        "global_executed": True,
        "method": method,
        "initial_kl": initial_kl,
        "final_kl": final_kl,
        "best_kl": best_kl,
        "improvement_pct": improvement,
        "epochs": epoch + 1 if stopped_early else epochs,
        "stopped_early": stopped_early,
        "gradient_checkpointing": grad_ckpt_enabled,
        "mixed_precision": use_mixed_precision,
        "grad_accum_steps": grad_accum_steps,
    }
