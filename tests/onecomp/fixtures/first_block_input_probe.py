"""Probe of whether block-wise quantization still references the first block's input
after the quantized first block's outputs go to a new tensor.

Copyright 2025-2026 Fujitsu Ltd.
"""

import weakref
from dataclasses import dataclass, field
from types import ModuleType

import pytest
import torch


@dataclass
class FirstBlockInputProbe:
    """What the probe recorded while block-wise quantization ran.

    Attributes:
        forward_input_returned_its_input (list[bool]): For each ``forward_input`` call,
            whether it returned the tensor it was given (written in place).
        first_input_alive_when_second_block_runs (list[bool]): Empty until ``layers[1]``
            first runs, then one entry that is True if the tensor returned by
            ``get_blocks_and_inputs`` was still referenced at that moment.
    """

    forward_input_returned_its_input: list[bool] = field(default_factory=list)
    first_input_alive_when_second_block_runs: list[bool] = field(default_factory=list)


def probe_first_block_input_after_quantized_fallback(
    monkeypatch: pytest.MonkeyPatch, runner: ModuleType, layers: torch.nn.ModuleList
) -> FirstBlockInputProbe:
    """Make the quantized first block return its input and record what happens to it.

    On the CPU, the returned input shares storage with the activation tensor, so
    ``forward_input(..., inplace=True)`` switches the quantized side to a new tensor, while
    the full-precision copy of the block returns its own output, written in place.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces ``get_blocks_and_inputs`` and
            ``forward_input`` in ``runner`` with recording wrappers.
        runner (ModuleType): Module that runs block-wise quantization and imports
            ``get_blocks_and_inputs`` and ``forward_input``.
        layers (torch.nn.ModuleList): Transformer blocks, at least two.

    Returns:
        FirstBlockInputProbe: Filled in while ``runner`` runs.
    """
    probe = FirstBlockInputProbe()
    first_input_refs: list[weakref.ref] = []
    real_get_blocks_and_inputs = runner.get_blocks_and_inputs
    real_forward_input = runner.forward_input

    def get_blocks_and_inputs(*args: object, **kwargs: object) -> tuple:
        blocks, inps, block_kwargs = real_get_blocks_and_inputs(*args, **kwargs)
        first_input_refs.append(weakref.ref(inps))
        return blocks, inps, block_kwargs

    def forward_input(inps: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        out = real_forward_input(inps, *args, **kwargs)
        probe.forward_input_returned_its_input.append(out is inps)
        return out

    # Block-wise quantization also runs a deepcopy of each block as the full-precision
    # reference, and the copy carries these hooks too.
    def return_input(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> object:
        return args[0] if module is layers[0] else None

    def record_first_input(module: torch.nn.Module, _args: object) -> None:
        if module is layers[1] and not probe.first_input_alive_when_second_block_runs:
            probe.first_input_alive_when_second_block_runs.append(
                first_input_refs[0]() is not None
            )

    monkeypatch.setattr(runner, "get_blocks_and_inputs", get_blocks_and_inputs)
    monkeypatch.setattr(runner, "forward_input", forward_input)
    layers[0].register_forward_hook(return_input)
    layers[1].register_forward_pre_hook(record_first_input)
    return probe
