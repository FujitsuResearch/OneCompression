"""Private quantization state lifecycle for GlobalPTQ training.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

"""

from dataclasses import dataclass, field
from types import MappingProxyType

import torch
import torch.nn as nn

from ..quantization_training_state import QuantizationModuleState
from . import dbf_adapter, gptq_adapter, mdbf_adapter


@dataclass
class _QuantizationTrainingState:
    """Own method-specific transitions between training and inference state."""

    method: str
    modules: list[tuple[str, nn.Module]]
    original_forwards: dict[str, object]
    optimize_binary: bool = False
    _dbf_training_parameters: dict[str, dict[str, nn.Parameter]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @property
    def module_states(self) -> tuple[QuantizationModuleState, ...]:
        """Expose standard trainable values without adapter implementation details."""
        states = []
        for name, module in self.modules:
            values = {}
            if self.method == "gptq":
                if hasattr(module, "_opt_scales"):
                    values["scale"] = module._opt_scales
                if hasattr(module, "_opt_zeros"):
                    values["offset"] = module._opt_zeros
            elif self.method == "dbf":
                for attr in ("scaling0", "scaling2", "scaling4"):
                    if hasattr(module, attr):
                        values[attr] = getattr(module, attr)
            states.append(
                QuantizationModuleState(
                    name=name,
                    module=module,
                    values=MappingProxyType(values),
                )
            )
        return tuple(states)

    def setup(
        self,
        device: torch.device,
        *,
        ste_k: float = 2.0,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Create differentiable state and return primary and binary parameters."""
        binary_parameters: list[nn.Parameter] = []
        if self.method == "gptq":
            self.original_forwards, parameters = gptq_adapter.setup_gptq_differentiable(
                self.modules,
                device,
            )
        elif self.method == "dbf":
            self.original_forwards, parameters = dbf_adapter.setup_dbf_differentiable(
                self.modules,
            )
            self._dbf_training_parameters = {
                name: {
                    attr: getattr(module, attr) for attr in ("scaling0", "scaling2", "scaling4")
                }
                for name, module in self.modules
            }
        elif self.method == "mdbf":
            (
                self.original_forwards,
                parameters,
                binary_parameters,
            ) = mdbf_adapter.setup_mdbf_differentiable(
                self.modules,
                optimize_binary=self.optimize_binary,
                ste_k=ste_k,
            )
        else:
            raise ValueError(
                f"Unsupported quantization training method {self.method!r}; "
                "expected 'gptq', 'dbf', or 'mdbf'."
            )
        return list(parameters), list(binary_parameters)

    def update_parameter_groups(self, parameter_groups: list[dict]) -> list[dict]:
        """Return default optimizer groups unchanged."""
        return parameter_groups

    def snapshot(self):
        """Capture inference parameters for best-state selection or rollback."""
        if self.method == "gptq":
            return gptq_adapter.save_gptq_state(self.modules)
        if self.method == "dbf":
            return dbf_adapter.save_dbf_state(self.modules)
        if self.method == "mdbf":
            return mdbf_adapter.save_mdbf_state(self.modules)
        return None

    def restore_snapshot(self, state) -> None:
        """Restore a snapshot without changing the active forward."""
        if self.method == "gptq":
            gptq_adapter.load_gptq_state(self.modules, state)
        elif self.method == "dbf":
            dbf_adapter.load_dbf_state(self.modules, state)
        elif self.method == "mdbf":
            mdbf_adapter.load_mdbf_state(self.modules, state)

    def prepare_evaluation(self, *, materialize_dbf: bool = False) -> None:
        """Materialize trainable values and restore inference forwards."""
        if self.method == "gptq":
            gptq_adapter.write_back_gptq_params(self.modules)
            gptq_adapter.restore_gptq_original(self.modules, self.original_forwards)
        elif self.method == "dbf":
            if materialize_dbf:
                dbf_adapter.write_back_dbf_scaling(self.modules)
            dbf_adapter.restore_dbf_original(self.modules, self.original_forwards)
        elif self.method == "mdbf":
            mdbf_adapter.write_back_mdbf_amp(self.modules)
            mdbf_adapter.write_back_mdbf_binary(self.modules)
            mdbf_adapter.restore_mdbf_original(
                self.modules,
                self.original_forwards,
                cleanup=False,
            )

    def resume_training(self) -> None:
        """Reinstall differentiable forwards after evaluation."""
        if self.method == "gptq":
            gptq_adapter.setup_gptq_forwards_only(self.modules, self.original_forwards)
        elif self.method == "dbf":
            for name, module in self.modules:
                for attr, parameter in self._dbf_training_parameters.get(name, {}).items():
                    setattr(module, attr, parameter)
            dbf_adapter.setup_dbf_forwards_only(self.modules, self.original_forwards)
        elif self.method == "mdbf":
            mdbf_adapter.setup_mdbf_forwards_only(self.modules, self.original_forwards)

    def commit(self) -> None:
        """Materialize the accepted trainable state for inference."""
        if self.method == "gptq":
            gptq_adapter.write_back_gptq_params(self.modules)
        elif self.method == "dbf":
            dbf_adapter.write_back_dbf_scaling(self.modules)
        elif self.method == "mdbf":
            mdbf_adapter.write_back_mdbf_amp(self.modules)
            if self.optimize_binary:
                mdbf_adapter.write_back_mdbf_binary(self.modules)

    def rollback(self, state) -> None:
        """Restore the initial snapshot and materialize it for inference."""
        self.restore_snapshot(state)
        if self.method == "dbf":
            # DBF replaces scaling attributes with FP32 training Parameters.
            # Convert the restored values to frozen inference Parameters.
            # GPTQ/MDBF snapshots already restore inference buffers: writing
            # their stale _opt_* values back here would undo the rollback.
            dbf_adapter.write_back_dbf_scaling(self.modules)

    def cleanup(self) -> None:
        """Restore inference forwards and remove temporary training state."""
        if self.method == "gptq":
            gptq_adapter.restore_gptq_original(
                self.modules,
                self.original_forwards,
                cleanup=True,
            )
        elif self.method == "dbf":
            dbf_adapter.write_back_dbf_scaling(self.modules)
            dbf_adapter.restore_dbf_original(
                self.modules,
                self.original_forwards,
                cleanup=True,
            )
            self._dbf_training_parameters = {}
        elif self.method == "mdbf":
            mdbf_adapter.restore_mdbf_original(
                self.modules,
                self.original_forwards,
                cleanup=True,
            )
