"""Public extension points for post-process training.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import torch
import torch.nn as nn


class TrainingPhase(str, Enum):
    """Lifecycle phase in which an extension callback is invoked."""

    TRAIN = "train"
    EVALUATION = "evaluation"


class TrainingOutcome(str, Enum):
    """Final state of a training extension transaction."""

    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class TrainingContext:
    """Public runtime information for a training extension."""

    model: nn.Module
    method: str
    device: torch.device
    global_rank: int
    local_rank: int
    world_size: int
    sample_batches: tuple[dict[str, torch.Tensor], ...] = ()


class TrainingExtension:
    """Optional customisation points for post-process training."""

    def setup(self, context: TrainingContext) -> None:
        """Initialize extension-owned runtime state before training."""

    def snapshot_state(self, context: TrainingContext):
        """Return extension state to restore after rollback or failure."""
        return None

    def restore_state(self, context: TrainingContext, state) -> None:
        """Restore a state value previously returned by ``snapshot_state``."""

    def update_parameter_groups(
        self,
        context: TrainingContext,
        parameter_groups: list[dict],
    ) -> list[dict]:
        """Return parameter groups used to construct the optimizer."""
        return parameter_groups

    def on_epoch_start(
        self,
        context: TrainingContext,
        epoch: int,
        total_epochs: int,
    ) -> None:
        """Handle the start of a zero-based training epoch."""

    def bind_reference_model(
        self,
        context: TrainingContext,
        reference_model: Optional[nn.Module],
    ) -> None:
        """Receive an optional frozen model used by the base objective."""

    def after_optimizer_step(
        self,
        context: TrainingContext,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """Handle a completed optimizer update."""

    def controls_optimizer_step(self) -> bool:
        """Return whether this extension replaces the base optimizer step."""
        return False

    def optimizer_step(
        self,
        context: TrainingContext,
        optimizer: torch.optim.Optimizer,
        closure: Callable[[], torch.Tensor],
        parameters: list[nn.Parameter],
        grad_clip: float,
    ) -> bool:
        """Run a custom optimizer step and return whether parameters changed."""
        return False

    def additional_loss(
        self,
        context: TrainingContext,
        phase: TrainingPhase,
        inputs: dict,
        student_logits: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Return an optional scalar loss term."""
        return None

    def prepare_evaluation(self, context: TrainingContext) -> None:
        """Materialize extension-owned state needed by evaluation."""

    def resume_training(self, context: TrainingContext) -> None:
        """Restore extension-owned trainable state after evaluation."""

    def commit_evaluation(self, context: TrainingContext) -> None:
        """Keep extension-owned evaluation state as the accepted final state."""

    def snapshot_evaluation_state(self, context: TrainingContext):
        """Copy extension-owned inference values from a prepared evaluation.

        Return detached, independently owned values sufficient to reproduce
        this evaluation after further training. Quantization inference values
        are saved separately by the engine. This is not a training checkpoint
        and must not reuse mutable evaluation backups or optimizer state.
        """
        return None

    def restore_evaluation_state(self, context: TrainingContext, state) -> None:
        """Restore accepted evaluation values without starting a new evaluation.

        Called after the engine restores its quantization inference snapshot.
        Do not overwrite that snapshot with newer training values. The engine
        subsequently calls ``commit_evaluation`` and ``cleanup``, not another
        optimizer step. Existing extensions default to no additional values.
        """

    def cleanup(self, context: TrainingContext, outcome: TrainingOutcome) -> None:
        """Release extension-owned runtime state after training completes."""
