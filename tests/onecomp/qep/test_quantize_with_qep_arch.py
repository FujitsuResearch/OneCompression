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
    record_first_block_on_meta_when_second_block_runs,
    share_lazy_offset,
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
    first runs, leaves every transformer block on meta, and keeps the embeddings on the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    first_block_on_meta = record_first_block_on_meta_when_second_block_runs(layers)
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
    assert model.model.embed_tokens.weight.device.type == "cpu"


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


def test_processed_blocks_are_copied_back_when_a_shared_submodule_registers_a_buffer_in_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a submodule shared by the blocks that holds no tensors until its first forward
    pass, QEP keeps the processed blocks and that submodule's buffer on the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    lazy_offset = share_lazy_offset(layers)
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

    assert lazy_offset.offset.device.type == "cpu"
    assert all(t.device.type == "cpu" for t in [*layers.parameters(), *layers.buffers()])


def test_only_the_block_with_a_quantized_buffer_is_copied_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the CPU, QEP keeps the first block, which holds a qint8 buffer, off meta and still
    releases the second block."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[0].register_buffer(
        "qscale", torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8)
    )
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

    assert all(t.device.type == "cpu" for t in [*layers[0].parameters(), *layers[0].buffers()])
    assert layers[0].qscale.is_quantized
    assert all(t.is_meta for t in [*layers[1].parameters(), *layers[1].buffers()])


def test_only_the_block_with_a_named_parameter_is_copied_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the CPU, QEP keeps the first block, which holds a parameter with dimension names,
    off meta and still releases the second block."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[0].named_scale = torch.nn.Parameter(
        torch.ones(2, names=("channel",)), requires_grad=False
    )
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

    assert all(t.device.type == "cpu" for t in [*layers[0].parameters(), *layers[0].buffers()])
    assert layers[0].named_scale.names == ("channel",)
    assert all(t.is_meta for t in [*layers[1].parameters(), *layers[1].buffers()])
