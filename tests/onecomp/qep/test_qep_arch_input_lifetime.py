"""Tests of how long ``onecomp.qep._quantize_with_qep_arch`` references the first block's input.

Copyright 2025-2026 Fujitsu Ltd.
"""

import pytest
import torch

from onecomp.qep import QEPConfig, _quantize_with_qep_arch
from onecomp.quantizer.gptq import GPTQ
from tests.onecomp.fixtures.first_block_input_probe import (
    probe_first_block_input_after_quantized_fallback,
)
from tests.onecomp.fixtures.tiny_llama import (
    make_fake_model_config,
    make_random_calibration_inputs,
    make_tiny_llama,
)


def test_first_block_input_is_freed_after_the_quantized_block_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only the quantized first block's outputs go to a new tensor, architecture-aware
    QEP no longer references the first block's input by the time the second block runs."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    monkeypatch.setattr(
        _quantize_with_qep_arch, "prepare_calibration_dataset", make_random_calibration_inputs
    )
    probe = probe_first_block_input_after_quantized_fallback(
        monkeypatch, _quantize_with_qep_arch, model.model.layers
    )

    _quantize_with_qep_arch.run_quantize_with_qep_arch(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=QEPConfig(device="cpu"),
        calibration_config=None,
        report_progress=False,
    )

    # Calls in order: block 0 quantized, block 0 full precision, then the same for block 1.
    assert probe.forward_input_returned_its_input == [False, True, True, True]
    assert probe.first_input_alive_when_second_block_runs == [False]
