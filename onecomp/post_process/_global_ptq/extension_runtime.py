"""Private runtime helpers for training extensions.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

import os
import sys
from functools import wraps
from logging import getLogger
from typing import Callable

import torch
import torch.nn as nn

from ..training_extension import (
    TrainingContext,
    TrainingExtension,
    TrainingOutcome,
    TrainingPhase,
)

logger = getLogger(__name__)


def manage_extension_transactions(function: Callable) -> Callable:
    """Close every transaction registered during one core invocation."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        transactions = []
        kwargs["_extension_transactions"] = transactions
        try:
            result = function(*args, **kwargs)
        except BaseException:
            for transaction in reversed(transactions):
                transaction.close()
            raise

        first_error = None
        for transaction in reversed(transactions):
            error = transaction.close()
            if error is not None and first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error
        return result

    return wrapper


def build_training_context(
    model: nn.Module,
    method: str,
    device: torch.device,
    sample_batches: tuple[dict[str, torch.Tensor], ...] = (),
) -> TrainingContext:
    """Create extension runtime context from the process environment."""
    return TrainingContext(
        model=model,
        method=method,
        device=device,
        global_rank=int(os.environ.get("RANK", 0)),
        local_rank=int(os.environ.get("LOCAL_RANK", 0)),
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        sample_batches=sample_batches,
    )


class TrainingExtensionTransaction:
    """Run extension callbacks as one failure-safe transaction."""

    def __init__(
        self,
        extensions: tuple[TrainingExtension, ...],
        context: TrainingContext,
    ) -> None:
        self.extensions = extensions
        self.context = context
        self.initialized: list[TrainingExtension] = []
        self.states: list[tuple[TrainingExtension, object]] = []
        self.outcome = TrainingOutcome.FAILED
        self.closed = False

    def setup(self, parameter_groups: list[dict]) -> list[dict]:
        """Initialize extensions and update optimizer parameter groups."""
        controllers = [
            extension for extension in self.extensions if extension.controls_optimizer_step()
        ]
        if len(controllers) > 1:
            raise ValueError("Only one optimizer step controller may be configured.")
        for extension in self.extensions:
            self.initialized.append(extension)
            extension.setup(self.context)
            self.states.append((extension, extension.snapshot_state(self.context)))
            parameter_groups = extension.update_parameter_groups(
                self.context,
                parameter_groups,
            )
        return parameter_groups

    def additional_loss(
        self,
        inputs: dict,
        student_logits: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return the sum of training-only extension objectives."""
        total = None
        for extension in self.initialized:
            additional = extension.additional_loss(
                self.context,
                TrainingPhase.TRAIN,
                inputs,
                student_logits,
            )
            if additional is not None:
                total = additional if total is None else total + additional
        return total

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        """Notify initialized extensions in declaration order."""
        for extension in self.initialized:
            extension.on_epoch_start(self.context, epoch, total_epochs)

    def bind_reference_model(self, reference_model: nn.Module | None) -> None:
        """Provide the base objective's optional reference model."""
        for extension in self.initialized:
            extension.bind_reference_model(self.context, reference_model)

    def after_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Notify extensions after a completed optimizer update."""
        for extension in self.initialized:
            extension.after_optimizer_step(self.context, optimizer)

    def optimizer_step(
        self,
        optimizer: torch.optim.Optimizer,
        closure: Callable[[], torch.Tensor],
        parameter_groups: list[dict],
        grad_clip: float,
    ) -> tuple[bool, bool]:
        """Return whether a custom step handled and completed the update."""
        parameters = [parameter for group in parameter_groups for parameter in group["params"]]
        for extension in self.initialized:
            if extension.controls_optimizer_step():
                return (
                    True,
                    extension.optimizer_step(
                        self.context,
                        optimizer,
                        closure,
                        parameters,
                        grad_clip,
                    ),
                )
        return False, False

    def prepare_evaluation(self) -> list[TrainingExtension]:
        """Prepare extensions for evaluation in declaration order."""
        prepared = []
        try:
            for extension in self.initialized:
                prepared.append(extension)
                extension.prepare_evaluation(self.context)
        except BaseException:
            self.resume_training(prepared)
            raise
        return prepared

    def resume_training(self, prepared: list[TrainingExtension] | None = None) -> None:
        """Resume extension training state in reverse preparation order."""
        extensions = self.initialized if prepared is None else prepared
        active_error = sys.exc_info()[1]
        first_error = None
        for extension in reversed(extensions):
            try:
                extension.resume_training(self.context)
            except BaseException as error:
                logger.exception("Training extension evaluation unwind failed.")
                if first_error is None:
                    first_error = error
        if active_error is None and first_error is not None:
            raise first_error

    def snapshot_evaluation_state(self) -> list[tuple[TrainingExtension, object]]:
        """Save inference-only extension values alongside a quantization snapshot."""
        return [
            (extension, extension.snapshot_evaluation_state(self.context))
            for extension in self.initialized
        ]

    def restore_evaluation_state(self, states: list[tuple[TrainingExtension, object]]) -> None:
        """Restore one accepted candidate without writing newer training values."""
        for extension, state in states:
            extension.restore_evaluation_state(self.context, state)

    def commit_evaluation(self) -> None:
        """Discard evaluation backups after restoring an accepted candidate."""
        for extension in reversed(self.initialized):
            extension.commit_evaluation(self.context)

    def finish(self, outcome: TrainingOutcome) -> None:
        """Record the outcome used when the transaction closes."""
        self.outcome = outcome

    def close(self) -> Exception | None:
        """Restore and clean up initialized extensions in reverse order."""
        if self.closed:
            return None
        self.closed = True

        outcome = self.outcome
        first_error = None
        if outcome is not TrainingOutcome.COMMITTED:
            for extension, state in reversed(self.states):
                try:
                    extension.restore_state(self.context, state)
                except Exception as error:
                    logger.exception("Training extension state restoration failed.")
                    if outcome is not TrainingOutcome.FAILED and first_error is None:
                        first_error = error

        for extension in reversed(self.initialized):
            try:
                extension.cleanup(self.context, outcome)
            except Exception as error:
                logger.exception("Training extension cleanup failed.")
                if outcome is not TrainingOutcome.FAILED and first_error is None:
                    first_error = error
        return first_error
