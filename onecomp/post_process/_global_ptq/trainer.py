"""Trainer-based KL-distillation training for global PTQ.

Provides ``_GlobalPTQTrainer`` (a ``transformers.Trainer`` subclass) and
``_KDDataset`` (a calibration data wrapper).

The Trainer overrides follow patterns established in this codebase
(``_PreprocessTrainer`` in ``onecomp.pre_process.train_rotation``) and
the LittleBit ``KDTrainer`` reference implementation.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

import math
import sys
from logging import getLogger

import torch
import torch.nn as nn
from transformers import Trainer, TrainerCallback

from ..training_extension import TrainingContext, TrainingExtension, TrainingPhase
from .helpers import get_logits
from .losses import compute_kl_loss, compute_ntp_loss
from .training_state import _QuantizationTrainingState

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class _KDDataset(torch.utils.data.Dataset):
    """Calibration dataset for knowledge distillation.

    Each item is a dict with ``input_ids`` — matching the format
    expected by ``transformers.Trainer`` and ``default_data_collator``.

    Follows the same pattern as ``_PreprocessTrainDataset`` in
    ``onecomp.pre_process.train_rotation``.

    Args:
        input_ids: ``(num_samples, seq_len)`` tensor on CPU.
    """

    def __init__(self, input_ids: torch.Tensor):
        self.data = [{"input_ids": input_ids[i].tolist()} for i in range(input_ids.size(0))]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class _TrainingExtensionCallback(TrainerCallback):
    """Forward Trainer lifecycle events to public training extensions."""

    def __init__(
        self,
        context: TrainingContext,
        extensions: tuple[TrainingExtension, ...],
    ) -> None:
        self.context = context
        self.extensions = extensions

    def on_epoch_begin(self, args, state, control, **kwargs):
        del kwargs
        epoch = int(state.epoch or 0)
        total_epochs = max(1, math.ceil(args.num_train_epochs))
        for extension in self.extensions:
            extension.on_epoch_start(self.context, epoch, total_epochs)
        return control

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        del args, state, kwargs
        if optimizer is None:
            raise RuntimeError("Trainer did not provide the optimizer callback argument.")
        for extension in self.extensions:
            extension.after_optimizer_step(self.context, optimizer)
        return control


def _commit_prepared_evaluation_state(quantization_state, training_context, prepared_extensions):
    """Commit evaluation, owning the unwind of only still-uncommitted extensions."""
    pending_extensions = list(prepared_extensions)
    try:
        # Resume quantization exactly once, even when it fails partway through.
        quantization_state.resume_training()
        while pending_extensions:
            extension = pending_extensions[-1]
            extension.commit_evaluation(training_context)
            pending_extensions.pop()
    except BaseException:
        # The failing callback may have changed state before raising. Unwind it
        # and all remaining callbacks, but never undo a successful commit here.
        for extension in reversed(pending_extensions):
            try:
                extension.resume_training(training_context)
            except Exception:
                logger.exception(
                    "Training extension unwind failed after evaluation commit failure."
                )
        raise


class _GlobalPTQTrainer(Trainer):
    """KL-distillation trainer for global PTQ.

    Overrides:
        compute_loss  — KL distillation + optional NTP loss
        create_optimizer — quantization-parameter-only param_groups
        evaluate — write-back / forward-restore cycle around eval
        log — route metrics through module logger (not stdout)
    """

    def __init__(
        self,
        *,
        teacher_model: nn.Module,
        teacher_device=None,
        quantization_state: _QuantizationTrainingState,
        temperature: float,
        w_distill: float,
        w_ntp: float,
        custom_param_groups: list,
        training_context: TrainingContext,
        training_extensions: tuple[TrainingExtension, ...],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.teacher_model = teacher_model
        self.teacher_device = teacher_device
        self.quantization_state = quantization_state
        self.temperature = temperature
        self.w_distill = w_distill
        self.w_ntp = w_ntp
        self._custom_param_groups = custom_param_groups
        self.training_context = training_context
        self.training_extensions = training_extensions
        if training_extensions:
            self.add_callback(
                _TrainingExtensionCallback(
                    training_context,
                    training_extensions,
                )
            )

    # -- log (same as _PreprocessTrainer in train_rotation.py) ---------------

    def log(self, logs, start_time=None):
        """Route training metrics through logger instead of print."""
        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch

        self.state.log_history.append({**logs, "step": self.state.global_step})

        if self.state.is_local_process_zero:
            display = {
                k: (f"{v:.4g}" if isinstance(v, float) else v)
                for k, v in logs.items()
                if k != "total_flos"
            }
            logger.info(display)

    # -- create_optimizer (same pattern as _PreprocessTrainer) ---------------

    def create_optimizer(self, model=None):
        """Create AdamW with custom quantization-parameter groups."""
        if self.optimizer is not None:
            return self.optimizer

        self.optimizer = torch.optim.AdamW(self._custom_param_groups)
        return self.optimizer

    # -- compute_loss (KL + NTP, following LittleBit KDTrainer) --------------

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute L = w_distill * KL + w_ntp * NTP."""
        input_ids = inputs["input_ids"]
        logits_s = get_logits(model(input_ids))

        loss = torch.tensor(0.0, device=logits_s.device)
        if self.w_distill > 0 and self.teacher_model is not None:
            with torch.no_grad():
                teacher_inputs = input_ids
                if self.teacher_device is not None:
                    teacher_inputs = input_ids.to(self.teacher_device)
                logits_t = get_logits(self.teacher_model(teacher_inputs)).to(logits_s.device)
            loss = loss + self.w_distill * compute_kl_loss(
                logits_t,
                logits_s,
                self.temperature,
            )
        if self.w_ntp > 0:
            loss = loss + self.w_ntp * compute_ntp_loss(logits_s, input_ids)

        if model.training:
            for extension in self.training_extensions:
                additional_loss = extension.additional_loss(
                    self.training_context,
                    TrainingPhase.TRAIN,
                    inputs,
                    logits_s,
                )
                if additional_loss is not None:
                    loss = loss + additional_loss

        return (loss, logits_s) if return_outputs else loss

    # -- prediction_step (ensure eval_loss is computed) ----------------------

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Always compute loss even when the dataset has no ``labels`` key."""
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return (loss.detach(), None, None)

    def evaluate_before_training(self, eval_dataset=None):
        """Evaluate without initializing the Trainer accelerator backend."""
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.args.eval_batch_size,
            collate_fn=self.data_collator,
        )
        prepared_extensions = self._prepare_evaluation_state()
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        try:
            for inputs in dataloader:
                inputs = {
                    key: (
                        value.to(self.training_context.device)
                        if isinstance(value, torch.Tensor)
                        else value
                    )
                    for key, value in inputs.items()
                }
                batch_size = inputs["input_ids"].shape[0]
                with torch.no_grad():
                    loss = self.compute_loss(self.model, inputs)
                total_loss += loss.detach().float().item() * batch_size
                total_samples += batch_size
        finally:
            self._resume_training_state(prepared_extensions)
            self.model.train(was_training)

        if total_samples == 0:
            raise ValueError("Evaluation dataset is empty.")
        return {"eval_loss": total_loss / total_samples}

    # -- evaluate (write-back / forward-restore cycle) -----------------------

    def _prepare_evaluation_state(self):
        prepared_extensions = []
        quantization_prepare_attempted = False
        try:
            for extension in self.training_extensions:
                prepared_extensions.append(extension)
                extension.prepare_evaluation(self.training_context)
            quantization_prepare_attempted = True
            self.quantization_state.prepare_evaluation(materialize_dbf=True)
        except BaseException:
            # A failing prepare may already have mutated state. Resume only
            # attempted participants, preserving the original prepare error.
            if quantization_prepare_attempted:
                try:
                    self.quantization_state.resume_training()
                except BaseException:
                    logger.exception("Quantization evaluation prepare unwind failed.")
            for extension in reversed(prepared_extensions):
                try:
                    extension.resume_training(self.training_context)
                except BaseException:
                    logger.exception("Training extension evaluation prepare unwind failed.")
            raise
        return prepared_extensions

    def _resume_training_state(self, prepared_extensions):
        """Unwind evaluation once, attempting every callback without masking errors."""
        active_error = sys.exc_info()[1]
        first_error = None
        try:
            self.quantization_state.resume_training()
        except Exception as error:
            logger.exception("Quantization evaluation unwind failed.")
            first_error = error
        for extension in reversed(prepared_extensions):
            try:
                extension.resume_training(self.training_context)
            except Exception as error:
                logger.exception("Training extension evaluation unwind failed.")
                if first_error is None:
                    first_error = error
        if active_error is None and first_error is not None:
            raise first_error

    def _commit_evaluation_state(self, prepared_extensions):
        """Commit accepted state, unwinding uncommitted extensions on failure."""
        _commit_prepared_evaluation_state(
            self.quantization_state,
            self.training_context,
            prepared_extensions,
        )

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Write-back quantization params before eval, restore after."""
        result, prepared_extensions = self.evaluate_with_prepared_state(
            eval_dataset,
            ignore_keys,
            metric_key_prefix,
        )

        self._resume_training_state(prepared_extensions)
        return result

    def evaluate_with_prepared_state(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        """Evaluate and leave accepted extension weights materialized."""
        prepared_extensions = self._prepare_evaluation_state()

        try:
            result = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        except BaseException:
            self._resume_training_state(prepared_extensions)
            raise

        return result, prepared_extensions
