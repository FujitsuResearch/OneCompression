"""Tests for ``onecomp.qep._quantize_with_qep_arch``.

Copyright 2025-2026 Fujitsu Ltd.
"""

import pytest
import torch
import torch.nn.functional as F

from onecomp.qep._quantize_with_qep_arch import _compute_block_mse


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
