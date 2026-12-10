"""Public contracts for custom quantization training state.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, runtime_checkable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class QuantizationModuleState:
    """Read-only view of one module participating in quantization training."""

    name: str
    module: nn.Module
    values: Mapping[str, torch.Tensor]


@runtime_checkable
class QuantizationTrainingState(Protocol):
    """Lifecycle contract owned by the GlobalPTQ transaction."""

    method: str

    @property
    def module_states(self) -> tuple[QuantizationModuleState, ...]: ...

    def setup(
        self,
        device: torch.device,
        *,
        ste_k: float = 2.0,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]: ...

    def update_parameter_groups(self, parameter_groups: list[dict]) -> list[dict]: ...

    def snapshot(self): ...

    def restore_snapshot(self, state) -> None: ...

    def prepare_evaluation(self, **kwargs) -> None: ...

    def resume_training(self) -> None: ...

    def commit(self) -> None: ...

    def rollback(self, state) -> None: ...

    def cleanup(self) -> None: ...


QuantizationTrainingStateFactory = Callable[
    [QuantizationTrainingState, tuple[QuantizationModuleState, ...]],
    QuantizationTrainingState,
]


def decorate_quantization_training_state(
    default_state: QuantizationTrainingState,
    factory: QuantizationTrainingStateFactory | None,
) -> QuantizationTrainingState:
    """Apply a runtime state factory to the default Lab state."""
    if factory is None:
        return default_state
    return factory(default_state, default_state.module_states)
