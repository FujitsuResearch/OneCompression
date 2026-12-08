"""Tests for the RTN error estimates of AutoBit's ILP assignment.

Copyright 2025-2026 Fujitsu Ltd.
"""

import logging
import math
from unittest.mock import patch

import pytest
import torch

from onecomp.quantizer.autobit.ilp import _rtn_errors
from onecomp.quantizer.gptq import GPTQ
from onecomp.quantizer.jointq import JointQ
from onecomp.quantizer.rtn.quantizer import pseudo_quantize_tensor


@pytest.mark.parametrize("activation_aware", [False, True])
def test_rtn_errors_accept_groupsize_that_does_not_divide_in_features(
    activation_aware: bool,
) -> None:
    """in_features 40 with groupsize 16 leaves a last group of 8 columns."""
    torch.manual_seed(0)
    out_features, in_features = 8, 40
    weight = torch.randn(out_features, in_features)
    quantizers = [GPTQ(wbits=4, groupsize=16), GPTQ(wbits=8, groupsize=16)]
    activation = {}
    if activation_aware:
        activation = {
            "a_diag": torch.rand(in_features) + 0.1,
            "b_diag": torch.rand(out_features) + 0.1,
        }

    error_4bit, error_8bit = _rtn_errors(
        weight, quantizers, logging.getLogger(__name__), **activation
    )

    assert all(math.isfinite(error) and error > 0 for error in (error_4bit, error_8bit))
    assert error_4bit > error_8bit


@pytest.mark.parametrize("activation_aware", [False, True])
def test_jointq_rtn_errors_use_candidate_group_size(activation_aware, caplog):
    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(7))
    candidates = [
        GPTQ(wbits=4, groupsize=4),
        JointQ(bits=4, group_size=4),
        JointQ(bits=4, group_size=None),
    ]
    activation = {"a_diag": torch.ones(8), "b_diag": torch.ones(4)} if activation_aware else {}
    with patch(
        "onecomp.quantizer.autobit.ilp.pseudo_quantize_tensor", wraps=pseudo_quantize_tensor
    ) as rtn:
        gptq, grouped, channelwise = _rtn_errors(
            weight, candidates, logging.getLogger(__name__), **activation
        )

    assert [call.kwargs["q_group_size"] for call in rtn.call_args_list] == [4, 4, -1]
    assert grouped == pytest.approx(gptq)
    assert grouped != pytest.approx(channelwise)
    assert "Group size is not set" not in caplog.text
