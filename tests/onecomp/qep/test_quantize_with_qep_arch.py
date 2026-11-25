"""Tests for ``onecomp.qep._quantize_with_qep_arch``.

Copyright 2025-2026 Fujitsu Ltd.
"""

import pytest
import torch
import torch.nn.functional as F

from onecomp.qep._qep_config import QEPConfig
from onecomp.qep._quantize_with_qep_arch import _compute_block_mse, run_quantize_with_qep_arch
from onecomp.quantizer.gptq import GPTQ
from tests.onecomp.fixtures.tiny_llama import (
    make_fake_model_config,
    make_random_calibration_inputs,
    make_tiny_llama,
)


def test_compute_block_mse_averages_over_all_elements_with_a_ragged_last_batch() -> None:
    """Five samples in batches of two give the same mean as ``F.mse_loss`` over all of them."""
    torch.manual_seed(0)
    inps_q = torch.randn(5, 4, 6, dtype=torch.float16)
    inps_f = torch.randn(5, 4, 6, dtype=torch.float16)

    mse = _compute_block_mse(inps_q, inps_f, batch_size=2, device=torch.device("cpu"))

    assert mse == pytest.approx(F.mse_loss(inps_q.float(), inps_f.float()).item(), rel=1e-6)


def test_compute_block_mse_leaves_float32_inputs_on_the_cpu_unchanged() -> None:
    """Float32 inputs on the CPU keep their values, and the mean is the one of those values."""
    # Float32 on the CPU because .to(device) and .float() then return the inputs themselves, so
    # an in-place operation on them would overwrite inps_q, which the next block reads.
    torch.manual_seed(0)
    inps_q = torch.randn(5, 4, 6, dtype=torch.float32)
    inps_f = torch.randn(5, 4, 6, dtype=torch.float32)
    inps_q_before = inps_q.clone()
    inps_f_before = inps_f.clone()

    mse = _compute_block_mse(inps_q, inps_f, batch_size=2, device=torch.device("cpu"))

    assert mse == pytest.approx(F.mse_loss(inps_q_before, inps_f_before).item(), rel=1e-6)
    assert torch.equal(inps_q, inps_q_before)
    assert torch.equal(inps_f, inps_f_before)


def test_processed_blocks_are_released_to_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the CPU, architecture-aware QEP moves the first block to meta before the second block
    first runs, and leaves every transformer block, but not the embeddings, on meta."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    first_block_on_meta = []

    def record_first_block_state(module: torch.nn.Module, _args: object) -> None:
        # block_f is a deepcopy of the second block and carries this hook too.
        if module is layers[1] and not first_block_on_meta:
            first_block_on_meta.append(
                all(t.is_meta for t in [*layers[0].parameters(), *layers[0].buffers()])
            )

    layers[1].register_forward_pre_hook(record_first_block_state)
    monkeypatch.setattr(
        "onecomp.qep._quantize_with_qep_arch.prepare_calibration_dataset",
        make_random_calibration_inputs,
    )

    run_quantize_with_qep_arch(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=QEPConfig(device="cpu"),
        calibration_config=None,
        report_progress=False,
    )

    assert first_block_on_meta == [True]
    assert all(t.is_meta for t in [*layers.parameters(), *layers.buffers()])
    assert not model.model.embed_tokens.weight.is_meta


def test_processed_blocks_are_copied_back_when_blocks_share_a_submodule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a shared ``self_attn``, QEP keeps the processed blocks on the CPU instead of meta."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[1].self_attn = layers[0].self_attn
    monkeypatch.setattr(
        "onecomp.qep._quantize_with_qep_arch.prepare_calibration_dataset",
        make_random_calibration_inputs,
    )

    run_quantize_with_qep_arch(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=QEPConfig(device="cpu"),
        calibration_config=None,
        report_progress=False,
    )

    assert all(t.device.type == "cpu" for t in [*layers.parameters(), *layers.buffers()])
