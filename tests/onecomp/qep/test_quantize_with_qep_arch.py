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
