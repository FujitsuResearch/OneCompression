"""Trainer-based Global Post-Training Quantization process.

Provides ``GlobalPTQDistributed``, a Trainer-based alternative to
``GlobalPTQ`` that supports multi-GPU training via DeepSpeed.

Compared to ``GlobalPTQ``:
- Uses ``transformers.Trainer`` for the training loop
- Supports DeepSpeed ZeRO-2 via ``deepspeed_config``
- Supports combined KL + NTP loss

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

import gc
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn

from ..calibration import CalibrationConfig
from ..model_config import ModelConfig
from ._base import PostQuantizationProcess
from .quantization_training_state import (
    QuantizationTrainingStateFactory,
    decorate_quantization_training_state,
)
from .training_extension import TrainingContext, TrainingExtension, TrainingOutcome

logger = getLogger(__name__)


def _should_rollback(baseline_loss: float, final_loss: float) -> bool:
    """Return whether training failed to improve on the initial model."""
    return math.isnan(final_loss) or final_loss >= baseline_loss


def _build_training_context(
    model: nn.Module,
    method: str,
    device: torch.device,
    sample_batches: tuple[dict[str, torch.Tensor], ...] = (),
) -> TrainingContext:
    """Create training context from the current distributed environment."""
    return TrainingContext(
        model=model,
        method=method,
        device=device,
        global_rank=int(os.environ.get("RANK", 0)),
        local_rank=int(os.environ.get("LOCAL_RANK", 0)),
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        sample_batches=sample_batches,
    )


def _restore_training_extensions(
    context: TrainingContext,
    extension_states: list[tuple[TrainingExtension, object]],
    outcome: TrainingOutcome,
) -> Exception | None:
    """Restore extension snapshots in reverse initialization order."""
    first_error = None
    for extension, state in reversed(extension_states):
        try:
            extension.restore_state(context, state)
        except Exception as error:
            logger.exception("Training extension state restoration failed.")
            if outcome is not TrainingOutcome.FAILED and first_error is None:
                first_error = error
    return first_error


def _cleanup_training_extensions(
    extensions: tuple[TrainingExtension, ...],
    context: TrainingContext,
    outcome: TrainingOutcome,
) -> Exception | None:
    """Clean up initialized extensions without interrupting mandatory cleanup."""
    first_error = None
    for extension in reversed(extensions):
        try:
            extension.cleanup(context, outcome)
        except Exception as error:
            if outcome is TrainingOutcome.FAILED:
                logger.exception("Training extension cleanup failed after training failure.")
            else:
                logger.exception("Training extension cleanup failed.")
                if first_error is None:
                    first_error = error
    return first_error


def _cleanup_training_extension(
    extension: TrainingExtension,
    context: TrainingContext,
    outcome: TrainingOutcome,
) -> Exception | None:
    """Backward-compatible single-extension cleanup helper for local callers."""
    return _cleanup_training_extensions((extension,), context, outcome)


def _remove_deepspeed_hooks(model: nn.Module) -> None:
    """Remove DeepSpeed-injected forward (pre/post) hooks from every submodule.

    DeepSpeed registers hooks whose callables are local closures defined inside
    ``DeepSpeedEngine`` (e.g. ``_module_forward_post_hook``). They are not
    picklable, so they must be removed before ``torch.save(model)``.
    """
    hook_dict_names = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_pre_hooks_with_kwargs",
    )
    for module in model.modules():
        forward_hooks = getattr(module, "_forward_hooks", None)
        pre_hooks = getattr(module, "_forward_pre_hooks", None)
        stale_ids = set()
        for hook_dict in (forward_hooks, pre_hooks):
            if not hook_dict:
                continue
            for handle_id, hook in list(hook_dict.items()):
                if "DeepSpeedEngine" in getattr(hook, "__qualname__", ""):
                    stale_ids.add(handle_id)
        if not stale_ids:
            continue
        for hook_dict_name in hook_dict_names:
            hook_dict = getattr(module, hook_dict_name, None)
            if not hook_dict:
                continue
            for handle_id in stale_ids:
                hook_dict.pop(handle_id, None)


@dataclass
class GlobalPTQDistributed(PostQuantizationProcess):
    """Global PTQ via Trainer-based KL distillation.

    Trainer-based implementation of global post-training quantization
    that supports single-GPU and multi-GPU (DeepSpeed) execution.

    Args:
        temperature (float):
            Softmax temperature for KL divergence.  Default is 1.0.
        w_distill (float):
            Weight for KL distillation loss.  Default is 1.0.
        w_ntp (float):
            Weight for next-token prediction loss.  Default is 0.0.
            Setting ``w_distill=0, w_ntp=1`` enables an NTP-only objective;
            the teacher model is **not** loaded in this case.
        gptq_lr (float):
            Learning rate for GPTQ scales / zeros.  Default is 1e-5.
        dbf_lr (float):
            Learning rate for DBF scaling parameters.
            Default is 5e-5.
        optimize_binary (bool):
            Whether to optimise MDBF binary factors via sign STE.
            Default is False.
        mdbf_ste_k (float):
            Sharpness for MDBF binary sign STE. Default is 2.0.
        teacher_device (str or None):
            Optional device for the FP16 teacher model. Defaults to the
            student device for single-process execution and CPU when using
            DeepSpeed or multiple processes.
        calibration_config (CalibrationConfig or None):
            Calibration data configuration.  When ``None`` (default),
            a :class:`CalibrationConfig` is created with
            ``num_calibration_samples=128``.
            See :class:`~onecomp.calibration.CalibrationConfig`.
        epochs (int):
            Number of distillation epochs.  Default is 5.
        per_device_train_batch_size (int):
            Batch size per device.  Default is 1.
        gradient_accumulation_steps (int):
            Gradient accumulation steps.  Default is 1.
        warmup_ratio (float):
            Fraction of total steps for LR warm-up.  Default is 0.1.
        max_grad_norm (float):
            Gradient clipping norm.  Default is 1.0.
        lr_scheduler_type (str):
            Learning-rate scheduler type (any value accepted by
            ``transformers.TrainingArguments``).  Default is
            ``"cosine"``.
        use_gradient_checkpointing (bool):
            Enable gradient checkpointing.  Default is True.
        bf16 (bool):
            Enable BF16 mixed-precision.  Default is True.
        deepspeed_config (str or None):
            Path to a DeepSpeed JSON config file.  ``None`` disables
            DeepSpeed (single-GPU Trainer mode).  Default is None.
        output_dir (str or None):
            Directory for Trainer outputs (logs, checkpoints).
            ``None`` (default) creates a temporary directory.
        logging_steps (int):
            Log training metrics every N steps.  Default is 1.
        report_to (str or list or None):
            Logging integrations (e.g. ``"wandb"``, ``"tensorboard"``).
            Default is ``"none"`` (no external logging).
        save_strategy (str):
            Checkpoint saving strategy passed to
            ``TrainingArguments``.  One of ``"no"``, ``"epoch"``,
            ``"steps"``.  Default is ``"no"``.
        save_steps (int or None):
            Save checkpoint every N steps (when
            ``save_strategy="steps"``).  Default is None.
        eval_interval (int):
            Evaluate every N epochs.  Default is 1.
        training_extension (TrainingExtension or None):
            Optional training customisation. Default is None.

    Examples:
        Single GPU:

        >>> from onecomp import Runner, ModelConfig, GPTQ, GlobalPTQDistributed
        >>> runner = Runner(
        ...     model_config=ModelConfig(model_id="Qwen/Qwen3-0.6B"),
        ...     quantizer=GPTQ(wbits=4, groupsize=128),
        ...     post_processes=[GlobalPTQDistributed(epochs=5, gptq_lr=1e-5)],
        ... )
        >>> runner.run()

        With DeepSpeed ZeRO-2:

        >>> GlobalPTQDistributed(
        ...     epochs=5,
        ...     deepspeed_config="configs/ds_zero2.json",
        ...     per_device_train_batch_size=2,
        ... )

        NTP-only objective (no teacher model):

        >>> GlobalPTQDistributed(
        ...     w_distill=0.0, w_ntp=1.0,
        ...     epochs=3,
        ... )

        Custom calibration config:

        >>> from onecomp import CalibrationConfig
        >>> GlobalPTQDistributed(
        ...     calibration_config=CalibrationConfig(
        ...         calibration_dataset="wikitext2",
        ...         num_calibration_samples=64,
        ...     ),
        ... )

    """

    # --- Loss ---
    temperature: float = 1.0
    w_distill: float = 1.0
    w_ntp: float = 0.0

    # --- GPTQ ---
    gptq_lr: float = 1e-5

    # --- DBF ---
    dbf_lr: float = 5e-5
    optimize_binary: bool = False
    mdbf_ste_k: float = 2.0
    teacher_device: Optional[str] = None

    # --- Calibration ---
    calibration_config: Optional[CalibrationConfig] = None

    # --- Training ---
    epochs: int = 5
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    use_gradient_checkpointing: bool = True
    bf16: bool = True

    # --- Distributed ---
    deepspeed_config: Optional[str] = None

    # --- Output / Logging ---
    output_dir: Optional[str] = None
    logging_steps: int = 1
    report_to: Optional[str] = "none"
    save_strategy: str = "no"
    save_steps: Optional[int] = None

    # --- Evaluation ---
    eval_interval: int = 1

    # --- Optional training customisation ---
    training_extension: Optional[TrainingExtension] = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"persist": False},
    )
    training_extensions: tuple[TrainingExtension, ...] = field(
        default_factory=tuple,
        repr=False,
        compare=False,
        metadata={"persist": False},
    )
    training_state_factory: Optional[QuantizationTrainingStateFactory] = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"persist": False},
    )

    # --- Post-run diagnostics (set by run(), not user-configurable) ---
    _last_train_loss: Optional[float] = field(
        default=None,
        init=False,
        repr=False,
    )
    _last_log_history: list = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    def __post_init__(self):
        super().__post_init__()
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.w_distill == 0 and self.w_ntp == 0:
            raise ValueError(
                "Both w_distill and w_ntp are 0. At least one loss weight " "must be positive."
            )
        if self.calibration_config is None:
            self.calibration_config = CalibrationConfig(
                num_calibration_samples=128,
            )
        if self.save_steps is not None and self.save_strategy != "steps":
            logger.warning(
                "save_steps=%d is ignored because save_strategy=%r "
                "(only effective with save_strategy='steps').",
                self.save_steps,
                self.save_strategy,
            )

    def _resolved_training_extensions(self) -> tuple[TrainingExtension, ...]:
        """Return configured extensions in deterministic declaration order."""
        if self.training_extension is None:
            return self.training_extensions
        return (self.training_extension, *self.training_extensions)

    def _run(
        self,
        quantized_model: nn.Module,
        model_config: ModelConfig,
    ) -> dict:
        """Execute global PTQ via Trainer.

        Modifies *quantized_model* in-place.  The model is returned on
        CPU in eval mode per the ``PostQuantizationProcess`` contract.
        Returns a results dict whose ``global_executed`` / ``reason`` fields
        are recorded in post-process audit metadata.

        Args:
            quantized_model (nn.Module):
                Quantized model on CPU (GPTQLinear / DoubleBinaryLinear).
            model_config (ModelConfig):
                Model configuration (provides tokenizer, model path, etc.).
        """
        from transformers import TrainingArguments, default_data_collator

        from ..calibration import prepare_calibration_dataset
        from ._global_ptq.helpers import detect_quantization_method
        from ._global_ptq.trainer import (
            _commit_prepared_evaluation_state,
            _GlobalPTQTrainer,
            _KDDataset,
        )
        from ._global_ptq.training_state import _QuantizationTrainingState

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
        else:
            dev = torch.device("cpu")

        # ------------------------------------------------------------------
        # 1. Detect method (cf. core.py section 1)
        # ------------------------------------------------------------------
        method, detected_modules = detect_quantization_method(quantized_model)
        if method is None:
            logger.warning("No quantized layers detected — skipping.")
            return {"global_executed": False, "reason": "not_quantized"}
        if method not in ("gptq", "dbf", "mdbf"):
            logger.info("Method '%s' not supported — skipping.", method)
            return {"global_executed": False, "reason": f"unsupported_method_{method}"}

        resolved_extensions = self._resolved_training_extensions()
        if any(extension.controls_optimizer_step() for extension in resolved_extensions):
            raise ValueError(
                "Optimizer step controllers are not supported by the Trainer-based engine."
            )

        logger.info(
            "[GlobalPTQDistributed] method=%s, modules=%d",
            method,
            len(detected_modules),
        )

        # ------------------------------------------------------------------
        # 2. Calibration data (cf. core.py section 2)
        # ------------------------------------------------------------------
        logger.info(
            "Loading calibration data (n=%d, len=%d)...",
            self.calibration_config.num_calibration_samples,
            self.calibration_config.max_length,
        )
        tokenizer = model_config.load_tokenizer()
        cal = prepare_calibration_dataset(
            tokenizer=tokenizer,
            device="cpu",
            calibration_config=self.calibration_config,
            model=quantized_model,
            logger=logger,
        )
        train_dataset = _KDDataset(cal["input_ids"])

        # ------------------------------------------------------------------
        # 3. Move student to GPU + differentiable setup (cf. core.py section 4)
        # ------------------------------------------------------------------
        training_context = _build_training_context(
            quantized_model,
            method,
            dev,
            sample_batches=tuple(
                {"input_ids": cal["input_ids"][index : index + 1]}
                for index in range(cal["input_ids"].size(0))
            ),
        )

        quantization_state = None
        initial_state = None
        snapshot_acquired = False
        setup_attempted = False
        teacher_model = None
        outcome = TrainingOutcome.FAILED
        initialized_extensions = []
        extension_states = []
        original_use_cache = getattr(quantized_model.config, "use_cache", None)
        try:
            quantized_model.to(dev)
            _, detected_modules = detect_quantization_method(quantized_model)
            quantization_state = _QuantizationTrainingState(
                method,
                detected_modules,
                {},
                optimize_binary=self.optimize_binary,
            )
            quantization_state = decorate_quantization_training_state(
                quantization_state,
                self.training_state_factory,
            )
            initial_state = quantization_state.snapshot()
            snapshot_acquired = True
            setup_attempted = True
            scaling_params, binary_params = quantization_state.setup(
                dev,
                ste_k=self.mdbf_ste_k,
            )

            if method == "gptq":
                param_groups = [{"params": scaling_params, "lr": self.gptq_lr}]
                logger.info("Trainable: %d scales/zeros", len(scaling_params))
            elif method == "dbf":
                param_groups = [
                    {
                        "params": list(scaling_params),
                        "lr": self.dbf_lr,
                        "weight_decay": 0.0,
                    }
                ]
                logger.info("Trainable: %d scaling", len(scaling_params))
            elif method == "mdbf":
                param_groups = [
                    {
                        "params": list(scaling_params) + list(binary_params),
                        "lr": self.dbf_lr,
                        "weight_decay": 0.0,
                    }
                ]
            param_groups = quantization_state.update_parameter_groups(param_groups)

            for extension in resolved_extensions:
                initialized_extensions.append(extension)
                extension.setup(training_context)
                extension_states.append((extension, extension.snapshot_state(training_context)))
                param_groups = extension.update_parameter_groups(
                    training_context,
                    param_groups,
                )

            # DeepSpeed ZeRO requires contiguous tensors for all-reduce.
            for pg in param_groups:
                for p in pg["params"]:
                    if isinstance(p, torch.nn.Parameter) and not p.data.is_contiguous():
                        p.data = p.data.contiguous()

            total_trainable = sum(len(pg["params"]) for pg in param_groups)
            if total_trainable == 0:
                logger.warning("No trainable parameters — skipping.")
                outcome = TrainingOutcome.SKIPPED
                return {"global_executed": False, "reason": "no_params"}

            # ------------------------------------------------------------------
            # 4. Gradient checkpointing (delegated to Trainer via TrainingArguments)
            # ------------------------------------------------------------------
            quantized_model.config.use_cache = False

            # ------------------------------------------------------------------
            # 5. Teacher model (cf. core.py section 3)
            # ------------------------------------------------------------------
            need_teacher = self.w_distill > 0
            if need_teacher:
                resolved_teacher_device = self.teacher_device
                if resolved_teacher_device is None and (self.deepspeed_config or world_size > 1):
                    resolved_teacher_device = "cpu"
                teacher_dev = torch.device(resolved_teacher_device or dev)
                logger.info("Loading FP16 teacher model on %s...", teacher_dev)
                teacher_model = model_config.load_model(device_map="cpu")
                teacher_model.eval()
                for p in teacher_model.parameters():
                    p.requires_grad = False
                if teacher_dev.type != "cpu":
                    teacher_model.to(teacher_dev)
            else:
                logger.info("w_distill=0 — skipping teacher model load (NTP-only objective).")

            for extension in initialized_extensions:
                extension.bind_reference_model(training_context, teacher_model)
            # ------------------------------------------------------------------
            # 6. TrainingArguments (cf. preprocess_args.py defaults)
            # ------------------------------------------------------------------
            lr = self.gptq_lr if method == "gptq" else self.dbf_lr
            resolved_output_dir = (
                self.output_dir
                if self.output_dir is not None
                else tempfile.mkdtemp(prefix="global_ptq_distributed_")
            )

            eval_epoch_interval = max(1, self.eval_interval)

            training_args = TrainingArguments(
                output_dir=resolved_output_dir,
                num_train_epochs=self.epochs,
                per_device_train_batch_size=self.per_device_train_batch_size,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                learning_rate=lr,
                lr_scheduler_type=self.lr_scheduler_type,
                warmup_steps=self.warmup_ratio,
                bf16=self.bf16 and dev.type == "cuda",
                gradient_checkpointing=self.use_gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=self.logging_steps,
                eval_strategy="epoch" if eval_epoch_interval == 1 else "steps",
                eval_steps=(
                    None
                    if eval_epoch_interval == 1
                    else eval_epoch_interval
                    * max(
                        1,
                        len(train_dataset)
                        // self.per_device_train_batch_size
                        // self.gradient_accumulation_steps,
                    )
                ),
                save_strategy=self.save_strategy,
                save_steps=self.save_steps,
                report_to=self.report_to,
                deepspeed=self.deepspeed_config,
                max_grad_norm=self.max_grad_norm,
                disable_tqdm=False,
            )

            # ------------------------------------------------------------------
            # 7. Train (cf. core.py section 7)
            # ------------------------------------------------------------------
            trainer = _GlobalPTQTrainer(
                model=quantized_model,
                teacher_model=teacher_model,
                teacher_device=teacher_dev if need_teacher else None,
                quantization_state=quantization_state,
                temperature=self.temperature,
                w_distill=self.w_distill,
                w_ntp=self.w_ntp,
                custom_param_groups=param_groups,
                training_context=training_context,
                training_extensions=tuple(initialized_extensions),
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=train_dataset,
                processing_class=tokenizer,
                data_collator=default_data_collator,
            )

            evaluate_before_training = getattr(
                trainer,
                "evaluate_before_training",
                trainer.evaluate,
            )
            baseline_loss = evaluate_before_training()["eval_loss"]
            logger.info("Initial eval_loss = %.6f", baseline_loss)

            train_output = trainer.train()
            self._last_train_loss = getattr(train_output, "training_loss", None)
            final_result, prepared_extensions = trainer.evaluate_with_prepared_state()
            rollback_happened = False
            evaluation_state_finalized = False
            try:
                final_loss = final_result["eval_loss"]
                self._last_log_history = list(trainer.state.log_history)

                # --------------------------------------------------------------
                # 8. Finalize — rollback if training degraded quality
                # --------------------------------------------------------------
                rollback_happened = _should_rollback(baseline_loss, final_loss)
                if rollback_happened:
                    logger.info(
                        "eval_loss did not improve (%.6f -> %.6f) "
                        "— rolling back to initial state.",
                        baseline_loss,
                        final_loss,
                    )
                    # Resume may reattach stale DBF training parameters or undo
                    # extension evaluation weights. Rollback must be terminal.
                    evaluation_state_finalized = True
                    trainer._resume_training_state(prepared_extensions)
                    quantization_state.rollback(initial_state)
                else:
                    commit_evaluation_state = getattr(
                        trainer,
                        "_commit_evaluation_state",
                        None,
                    )
                    # The commit helper owns partial-failure unwind. Do not
                    # resume quantization or already-committed extensions again.
                    evaluation_state_finalized = True
                    if commit_evaluation_state is None:
                        _commit_prepared_evaluation_state(
                            quantization_state,
                            training_context,
                            prepared_extensions,
                        )
                    else:
                        commit_evaluation_state(prepared_extensions)
                    quantization_state.commit()
            finally:
                if not evaluation_state_finalized:
                    evaluation_error = sys.exc_info()[1]
                    evaluation_state_finalized = True
                    try:
                        trainer._resume_training_state(prepared_extensions)
                    except Exception:
                        if evaluation_error is None:
                            raise
                        logger.exception("Evaluation unwind failed after finalization failure.")

            if rollback_happened:
                outcome = TrainingOutcome.ROLLED_BACK
            else:
                outcome = TrainingOutcome.COMMITTED
        finally:
            active_error = sys.exc_info()[1]
            extension_restore_error = None
            extension_cleanup_error = None
            quantization_restore_error = None
            quantization_cleanup_error = None
            if outcome is not TrainingOutcome.COMMITTED:
                extension_restore_error = _restore_training_extensions(
                    training_context,
                    extension_states,
                    outcome,
                )

            if (
                outcome is TrainingOutcome.FAILED
                and quantization_state is not None
                and snapshot_acquired
                and setup_attempted
            ):
                try:
                    quantization_state.rollback(initial_state)
                except Exception as error:
                    logger.exception("Quantization state rollback failed during cleanup.")
                    quantization_restore_error = error

            if quantization_state is not None and setup_attempted:
                try:
                    quantization_state.cleanup()
                except Exception as error:
                    logger.exception("Quantization state cleanup failed.")
                    quantization_cleanup_error = error

            mandatory_cleanup_errors = []

            def cleanup_step(description, callback):
                try:
                    callback()
                except Exception as error:
                    logger.exception("%s failed during mandatory cleanup.", description)
                    mandatory_cleanup_errors.append(error)

            if original_use_cache is not None:
                cleanup_step(
                    "Restoring use_cache",
                    lambda: setattr(quantized_model.config, "use_cache", original_use_cache),
                )

            if teacher_model is not None:
                del teacher_model
            if initialized_extensions:
                extension_cleanup_error = _cleanup_training_extensions(
                    tuple(initialized_extensions),
                    training_context,
                    outcome,
                )
            cleanup_step("Garbage collection", gc.collect)
            cleanup_step("CUDA cache cleanup", torch.cuda.empty_cache)

            cleanup_step("Moving student to CPU", quantized_model.cpu)
            for param in quantized_model.parameters():
                cleanup_step("Freezing student parameter", lambda: param.requires_grad_(False))
            cleanup_step("Setting student eval mode", quantized_model.eval)

            # HF Trainer enables gradient checkpointing by attaching a
            # non-picklable forward hook (``make_inputs_require_grads``, a
            # local closure) via ``enable_input_require_grads``. Leaving it on
            # the model breaks ``torch.save(model)`` in
            # ``save_quantized_model_pt`` with an AttributeError. Remove it
            # here (no-op when no hook is registered).
            if hasattr(quantized_model, "gradient_checkpointing_disable"):
                cleanup_step(
                    "Disabling gradient checkpointing",
                    quantized_model.gradient_checkpointing_disable,
                )
            if hasattr(quantized_model, "disable_input_require_grads"):
                cleanup_step(
                    "Disabling input gradients", quantized_model.disable_input_require_grads
                )

            # DeepSpeed wraps the module and injects non-picklable forward
            # (pre/post) hook closures (e.g. ``_module_forward_post_hook`` from
            # ``DeepSpeedEngine``) onto every submodule. These persist after
            # training and likewise break ``torch.save(model)``. Strip any hook
            # whose closure originates from DeepSpeed.
            cleanup_step(
                "Removing DeepSpeed hooks", lambda: _remove_deepspeed_hooks(quantized_model)
            )

            if active_error is None and extension_restore_error is not None:
                raise extension_restore_error
            if active_error is None and outcome is not TrainingOutcome.FAILED:
                if quantization_restore_error is not None:
                    raise quantization_restore_error
                if quantization_cleanup_error is not None:
                    raise quantization_cleanup_error
            if active_error is None and extension_cleanup_error is not None:
                raise extension_cleanup_error
            if active_error is None and mandatory_cleanup_errors:
                raise mandatory_cleanup_errors[0]

        logger.info("GlobalPTQDistributed complete.")
        return {"global_executed": True, "method": method}
