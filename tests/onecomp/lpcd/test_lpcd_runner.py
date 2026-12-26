"""End-to-end LPCD integration test via ``Runner``.

Runs GPTQ quantization with LPCD enabled on a single TinyLlama decoder
block and verifies that:

1. ``Runner.run()`` completes without raising when ``lpcd=True``.
2. ``quantizer.results`` is populated with every linear layer in the
   targeted block and all dequantized weights are finite.
3. LPCD with ``enable_residual=True`` actually modifies the residual
   layers (``o_proj`` / ``down_proj``) relative to a plain GPTQ+QEP
   baseline, while leaving non-LPCD layers close to the baseline.

Copyright 2025-2026 Fujitsu Ltd.

Author: Keiji Kimura

Usage:
    pytest tests/onecomp/lpcd/test_lpcd_runner.py -v -s --log-cli-level=INFO
"""

import gc

import pytest
import torch

from onecomp import CalibrationConfig, LPCDConfig, ModelConfig, Runner, setup_logger
from onecomp.lpcd._lpcd_runner import run_quantize_with_lpcd
from onecomp.qep import QEPConfig
from onecomp.quantizer.gptq import GPTQ
from tests.onecomp.fixtures.tiny_llama import (
    make_fake_model_config,
    make_random_calibration_inputs,
    make_tiny_llama,
    record_first_block_on_meta_when_second_block_runs,
    share_lazy_offset,
)

MODEL_ID = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

# Process exactly one transformer block (7 linear layers per block).
NUM_LAYERS = 7

# Names (relative to the first decoder block) that LPCD's default
# residual-only configuration targets.
RESIDUAL_LAYER_SUFFIXES = ("self_attn.o_proj", "mlp.down_proj")

# Names that LPCD should NOT touch directly (quantized via the plain
# block-wise path).  Note: ``gate_proj`` / ``up_proj`` still see
# LPCD-modified activations from the refined ``o_proj``, so their
# weights may differ from the no-LPCD baseline.  Only the pre-attention
# projections (``q_proj`` / ``k_proj`` / ``v_proj``) are completely
# independent of any LPCD refinement inside the same block.
NON_LPCD_LAYER_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="LPCD integration test requires CUDA",
)


def _calib_config() -> CalibrationConfig:
    """Small calibration config (LPCD hard-codes internal batch_size=16)."""
    return CalibrationConfig(
        num_calibration_samples=16,
        max_length=128,
        strategy="drop_rand",
        seed=0,
    )


def _run_gptq(
    *,
    lpcd: bool,
    lpcd_config: LPCDConfig | None = None,
    qep: bool = True,
) -> dict:
    """Run GPTQ (optionally + QEP + LPCD) on the first TinyLlama block.

    Returns ``quantizer.results`` (layer-name → ``QuantResult``).
    """
    setup_logger()

    model_config = ModelConfig(model_id=MODEL_ID, device="cuda:0")
    quantizer = GPTQ(
        wbits=4,
        groupsize=128,
        sym=False,
        num_layers=NUM_LAYERS,
    )

    runner = Runner(
        model_config=model_config,
        quantizer=quantizer,
        calibration_config=_calib_config(),
        qep=qep,
        lpcd=lpcd,
        lpcd_config=lpcd_config,
    )
    runner.run()

    results = quantizer.results

    del runner, quantizer, model_config
    gc.collect()
    torch.cuda.empty_cache()

    return results


@pytest.fixture(scope="module")
def results_lpcd_residual() -> dict:
    """GPTQ + QEP + LPCD (residual-only, default config)."""
    return _run_gptq(lpcd=True, lpcd_config=LPCDConfig(), qep=True)


@pytest.fixture(scope="module")
def results_baseline() -> dict:
    """GPTQ + QEP baseline (no LPCD)."""
    return _run_gptq(lpcd=False, qep=True)


def _relative_error(w_a: torch.Tensor, w_b: torch.Tensor) -> float:
    diff = torch.norm(w_a.float() - w_b.float()).item()
    base = torch.norm(w_a.float()).item()
    return diff / base if base > 0 else float("inf")


class TestLPCDRunnerSmoke:
    """Smoke tests for the LPCD pipeline through ``Runner``."""

    def test_runs_without_error(self, results_lpcd_residual):
        """Runner.run() with ``lpcd=True`` completes without raising."""
        assert isinstance(results_lpcd_residual, dict)
        assert len(results_lpcd_residual) > 0

    def test_all_block_layers_quantized(self, results_lpcd_residual):
        """Every linear layer in the first decoder block is quantized."""
        expected_suffixes = set(RESIDUAL_LAYER_SUFFIXES) | set(NON_LPCD_LAYER_SUFFIXES)
        for suffix in expected_suffixes:
            matching = [name for name in results_lpcd_residual if name.endswith(suffix)]
            assert matching, f"No quantized layer found with suffix {suffix!r}"

    def test_dequantized_weights_are_finite(self, results_lpcd_residual):
        """Dequantized weights produced by LPCD are finite and non-zero."""
        for name, result in results_lpcd_residual.items():
            w = result.compute_dequantized_weight()
            assert torch.isfinite(w).all(), f"{name}: contains NaN/Inf"
            assert w.abs().sum().item() > 0, f"{name}: all zeros"


class TestLPCDRunnerWithQEPConfig:
    """Explicit LPCD + QEP combination should also work."""

    def test_runs_with_explicit_qep_config(self):
        qep_config = QEPConfig(percdamp=0.01, perccorr=0.5)
        setup_logger()

        model_config = ModelConfig(model_id=MODEL_ID, device="cuda:0")
        quantizer = GPTQ(
            wbits=4,
            groupsize=128,
            sym=False,
            num_layers=NUM_LAYERS,
        )
        runner = Runner(
            model_config=model_config,
            quantizer=quantizer,
            calibration_config=_calib_config(),
            qep=True,
            qep_config=qep_config,
            lpcd=True,
            lpcd_config=LPCDConfig(),
        )
        runner.run()

        assert len(quantizer.results) > 0

        del runner, quantizer, model_config
        gc.collect()
        torch.cuda.empty_cache()


class TestLPCDBehavior:
    """LPCD must actually change the residual layers relative to the baseline."""

    def test_same_layer_set(self, results_lpcd_residual, results_baseline):
        assert set(results_lpcd_residual.keys()) == set(results_baseline.keys())

    def test_residual_layers_modified(self, results_lpcd_residual, results_baseline):
        """``o_proj`` / ``down_proj`` weights differ meaningfully from baseline."""
        # At least one residual layer must differ beyond this threshold.
        # The value is loose because the exact refinement amount depends
        # on calibration data and GPTQ rounding, but a no-op LPCD run
        # would produce bit-identical results (diff = 0).
        MIN_RELATIVE_DIFF = 1e-4

        any_modified = False
        for name in results_lpcd_residual:
            if not name.endswith(RESIDUAL_LAYER_SUFFIXES):
                continue
            w_lpcd = results_lpcd_residual[name].compute_dequantized_weight()
            w_base = results_baseline[name].compute_dequantized_weight()
            rel_err = _relative_error(w_lpcd, w_base)
            if rel_err > MIN_RELATIVE_DIFF:
                any_modified = True
                break
        assert any_modified, (
            "LPCD did not modify any residual layer (o_proj / down_proj) "
            "beyond the baseline GPTQ+QEP output"
        )

    def test_pre_attn_projections_match_baseline(self, results_lpcd_residual, results_baseline):
        """Pre-attention projections (q/k/v_proj) match the baseline.

        ``q_proj`` / ``k_proj`` / ``v_proj`` are quantised before any
        LPCD refinement happens within the block, and their input
        (``input_layernorm(residual)``) does not depend on any
        LPCD-refined module.  They therefore must reproduce the
        baseline GPTQ+QEP result bit-for-bit.

        Later layers (``gate_proj``, ``up_proj``) see
        post-attention residual states whose computation includes the
        LPCD-refined ``o_proj``, so they are *not* expected to match
        the baseline — that comparison is deliberately omitted.
        """
        PRE_ATTN_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        for name in results_lpcd_residual:
            if not name.endswith(PRE_ATTN_SUFFIXES):
                continue
            w_lpcd = results_lpcd_residual[name].compute_dequantized_weight()
            w_base = results_baseline[name].compute_dequantized_weight()
            rel_err = _relative_error(w_lpcd, w_base)
            assert rel_err <= 1e-4, (
                f"{name}: pre-attention projection diverges from baseline "
                f"(rel_err={rel_err:.2e})"
            )


def test_processed_blocks_are_released_to_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    """On CUDA, LPCD moves the first block to meta before the second block first runs, and
    leaves every transformer block on meta, and keeps the embeddings on the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    first_block_on_meta = record_first_block_on_meta_when_second_block_runs(layers)
    monkeypatch.setattr(
        "onecomp.lpcd._lpcd_runner.prepare_calibration_dataset", make_random_calibration_inputs
    )

    run_quantize_with_lpcd(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=None,
        lpcd_config=LPCDConfig(device="cuda"),
        calibration_config=None,
    )

    assert first_block_on_meta == [True]
    assert all(t.is_meta for t in [*layers.parameters(), *layers.buffers()])
    assert model.model.embed_tokens.weight.device.type == "cpu"


def test_processed_blocks_are_copied_back_when_blocks_share_a_submodule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a shared ``self_attn``, LPCD copies the processed blocks back to the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[1].self_attn = layers[0].self_attn
    monkeypatch.setattr(
        "onecomp.lpcd._lpcd_runner.prepare_calibration_dataset", make_random_calibration_inputs
    )

    run_quantize_with_lpcd(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=None,
        lpcd_config=LPCDConfig(device="cuda"),
        calibration_config=None,
    )

    assert all(t.device.type == "cpu" for t in [*layers.parameters(), *layers.buffers()])


def test_processed_blocks_are_copied_back_when_a_shared_submodule_registers_a_buffer_in_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a submodule shared by the blocks that holds no tensors until its first forward
    pass, LPCD copies the processed blocks and that submodule's buffer back to the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    lazy_offset = share_lazy_offset(layers)
    monkeypatch.setattr(
        "onecomp.lpcd._lpcd_runner.prepare_calibration_dataset", make_random_calibration_inputs
    )

    run_quantize_with_lpcd(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=None,
        lpcd_config=LPCDConfig(device="cuda"),
        calibration_config=None,
    )

    assert lazy_offset.offset.device.type == "cpu"
    assert all(t.device.type == "cpu" for t in [*layers.parameters(), *layers.buffers()])


def test_only_the_block_with_a_quantized_buffer_is_copied_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On CUDA, LPCD copies the first block, which holds a qint8 buffer, back to the CPU and
    still releases the second block."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[0].register_buffer(
        "qscale", torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8)
    )
    monkeypatch.setattr(
        "onecomp.lpcd._lpcd_runner.prepare_calibration_dataset", make_random_calibration_inputs
    )

    run_quantize_with_lpcd(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=None,
        lpcd_config=LPCDConfig(device="cuda"),
        calibration_config=None,
    )

    assert all(t.device.type == "cpu" for t in [*layers[0].parameters(), *layers[0].buffers()])
    assert layers[0].qscale.is_quantized
    assert all(t.is_meta for t in [*layers[1].parameters(), *layers[1].buffers()])


def test_only_the_block_with_a_named_parameter_is_copied_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On CUDA, LPCD copies the first block, which holds a parameter with dimension names,
    back to the CPU and still releases the second block."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    layers = model.model.layers
    layers[0].named_scale = torch.nn.Parameter(
        torch.ones(2, names=("channel",)), requires_grad=False
    )
    monkeypatch.setattr(
        "onecomp.lpcd._lpcd_runner.prepare_calibration_dataset", make_random_calibration_inputs
    )

    run_quantize_with_lpcd(
        model_config=make_fake_model_config(model),
        quantizer=GPTQ(wbits=4, groupsize=-1),
        qep_config=None,
        lpcd_config=LPCDConfig(device="cuda"),
        calibration_config=None,
    )

    assert all(t.device.type == "cpu" for t in [*layers[0].parameters(), *layers[0].buffers()])
    assert layers[0].named_scale.names == ("channel",)
    assert all(t.is_meta for t in [*layers[1].parameters(), *layers[1].buffers()])
