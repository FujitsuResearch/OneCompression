"""CPU-only tests for Runner's QEP workflow with JointQ and AutoBit."""

import copy
from unittest.mock import Mock

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from onecomp import CalibrationConfig, ModelConfig, QEPConfig, Runner
from onecomp.qep._quantize_with_qep_arch import (
    _compute_per_module_hessians,
    compute_hessian_and_crossterm,
)
from onecomp.quantizer.autobit import AutoBitQuantizer
from onecomp.quantizer.gptq import GPTQ
from onecomp.quantizer.jointq import JointQ
from tests.onecomp.fixtures.block_weight_recorder import record_linear_weights_in_block_forwards


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_precomputed_statistics_reach_jointq_after_weight_correction(monkeypatch, dtype):
    module = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.eye(8))
    quantizer = JointQ(bits=2, group_size=8)
    quantizer.module_to_name[module] = "layer"
    hessian = 2 * torch.eye(8, dtype=dtype)
    crossterm = 0.5 * torch.eye(8, dtype=dtype)
    original_hessian = hessian.clone()
    original_crossterm = crossterm.clone()
    captured = {}

    def capture_quantize_layer(layer, input=None, hessian=None, **kwargs):
        captured.update(kwargs)
        captured["weight"] = layer.weight.detach().clone()
        return layer.weight.detach().clone()

    monkeypatch.setattr(quantizer, "quantize_layer", capture_quantize_layer)
    quantizer.quantize_with_qep(
        module,
        quant_input_activation=None,
        hessian=hessian,
        delta_hatX=crossterm,
        nsamples=12,
        percdamp=0.1,
        perccorr=0.5,
    )

    assert captured["dim_n"] == 12
    assert captured["matrix_XX"].dtype == torch.float64
    torch.testing.assert_close(captured["matrix_XX"], original_hessian.double() * 6)
    torch.testing.assert_close(captured["weight"], torch.eye(8) * (1 + 0.25 / 2.2))
    torch.testing.assert_close(hessian, original_hessian, rtol=0, atol=0)
    torch.testing.assert_close(crossterm, original_crossterm, rtol=0, atol=0)
    torch.testing.assert_close(
        quantizer.results["layer"].compute_dequantized_weight(), captured["weight"].half()
    )


@pytest.mark.parametrize("nsamples", [None, 0, -1, 1.5, True])
def test_precomputed_statistics_require_valid_sample_count(monkeypatch, nsamples):
    module = torch.nn.Linear(8, 8, bias=False)
    weight = module.weight.detach().clone()
    quantizer = JointQ(bits=4, group_size=4)
    quantizer.module_to_name[module] = "layer"
    quantize_layer = Mock()
    monkeypatch.setattr(quantizer, "quantize_layer", quantize_layer)

    with pytest.raises(ValueError, match="positive integer nsamples"):
        quantizer.quantize_with_qep(
            module,
            quant_input_activation=None,
            hessian=torch.eye(8, dtype=torch.float64),
            delta_hatX=torch.eye(8, dtype=torch.float64),
            nsamples=nsamples,
        )

    quantize_layer.assert_not_called()
    torch.testing.assert_close(module.weight, weight, rtol=0, atol=0)
    assert not quantizer.results


def test_jointq_qep_requires_activations_or_statistics():
    module = torch.nn.Linear(8, 8, bias=False)
    quantizer = JointQ(bits=4, group_size=4)
    quantizer.module_to_name[module] = "layer"

    with pytest.raises(ValueError, match="input activations or a precomputed Hessian"):
        quantizer.quantize_with_qep(module, quant_input_activation=None)


@pytest.mark.parametrize("apply_correction", [False, True])
def test_jointq_qep_handles_singular_statistics_without_mutating_them(apply_correction):
    torch.manual_seed(0)
    module = torch.nn.Linear(8, 8, bias=False)
    original_weight = module.weight.detach().clone()
    quantizer = JointQ(
        bits=4,
        group_size=4,
        enable_clip_optimize=False,
        regularization_lambda=0.01,
        regularization_mode="identity",
    )
    quantizer.module_to_name[module] = "layer"
    hessian = torch.zeros(8, 8, dtype=torch.float64)
    hessian[0, 0] = 2
    original_hessian = hessian.clone()
    quantizer.quantize_with_qep(
        module,
        quant_input_activation=None,
        hessian=hessian,
        delta_hatX=torch.zeros_like(hessian) if apply_correction else None,
        nsamples=3,
    )

    assert torch.isfinite(quantizer.results["layer"].compute_dequantized_weight()).all()
    torch.testing.assert_close(hessian, original_hessian, rtol=0, atol=0)
    if apply_correction:
        assert torch.count_nonzero(module.weight[:, 1:]) == 0
    else:
        torch.testing.assert_close(module.weight, original_weight, rtol=0, atol=0)


@pytest.mark.parametrize("ndim", [2, 3])
def test_jointq_qep_identical_inputs_do_not_correct_weights(ndim):
    torch.manual_seed(0)
    module = torch.nn.Linear(8, 8, bias=False)
    original_weight = module.weight.detach().clone()
    quantizer = JointQ(bits=4, group_size=4, enable_clip_optimize=False)
    quantizer.module_to_name[module] = "layer"
    activation = torch.randn(3, 4, 8)
    if ndim == 2:
        activation = activation.reshape(-1, 8)
    quantizer.quantize_with_qep(module, activation, activation)

    torch.testing.assert_close(module.weight, original_weight, rtol=0, atol=0)
    assert torch.isfinite(quantizer.results["layer"].compute_dequantized_weight()).all()


@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("perccorr", [0.0, 0.5])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"actorder": True, "regularization_lambda": 0.05},
        {"regularization_retry_lambda": 0.01, "regularization_retry_threshold": 0.0},
    ],
)
def test_jointq_qep_matches_explicit_correction_and_quantization(precomputed, perccorr, options):
    torch.manual_seed(0)
    module = torch.nn.Linear(8, 8, bias=False)
    reference_module = copy.deepcopy(module)
    quant_input = torch.randn(3, 4, 8)
    original_input = quant_input + 0.1 * torch.randn_like(quant_input)
    quantizer = JointQ(bits=4, group_size=4, enable_clip_optimize=False, **options)
    reference_quantizer = copy.deepcopy(quantizer)
    quantizer.module_to_name[module] = "layer"
    reference_quantizer.module_to_name[reference_module] = "layer"

    if precomputed:
        flat_quant = quant_input.reshape(-1, 8).double()
        flat_original = original_input.reshape(-1, 8).double()
        nsamples = flat_quant.shape[0]
        matrix_xx = flat_quant.T @ flat_quant
        hessian = (2 / nsamples) * matrix_xx
        crossterm = (2 / nsamples) * (flat_original - flat_quant).T @ flat_quant
        original_hessian = hessian.clone()
        quantizer.quantize_with_qep(
            module,
            quant_input_activation=None,
            hessian=hessian,
            delta_hatX=crossterm,
            nsamples=nsamples,
            perccorr=perccorr,
        )
        reference_quantizer.adjust_weight(
            reference_module,
            None,
            None,
            original_hessian=hessian,
            original_delta_hatX=crossterm,
            perccorr=perccorr,
        )
        expected = reference_quantizer.quantize_layer(
            reference_module, matrix_XX=matrix_xx, dim_n=nsamples
        )
        torch.testing.assert_close(hessian, original_hessian, rtol=0, atol=0)
    else:
        quantizer.quantize_with_qep(module, quant_input, original_input, perccorr=perccorr)
        reference_quantizer.adjust_weight(
            reference_module, quant_input, original_input, perccorr=perccorr
        )
        expected = reference_quantizer.quantize_layer(reference_module, quant_input)

    torch.testing.assert_close(module.weight, reference_module.weight, rtol=0, atol=0)
    torch.testing.assert_close(
        quantizer.results["layer"].compute_dequantized_weight(),
        expected.compute_dequantized_weight(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ndim", [2, 3])
def test_arch_statistics_match_direct_products_with_partial_batch(dtype, ndim):
    torch.manual_seed(0)
    quant_block = torch.nn.Linear(8, 8, bias=False, dtype=torch.float64)
    original_block = copy.deepcopy(quant_block)
    shape = (5, 8) if ndim == 2 else (5, 3, 8)
    quant_input = torch.randn(shape, dtype=torch.float64)
    original_input = quant_input + 0.1 * torch.randn_like(quant_input)
    hessian, crossterm, nsamples = compute_hessian_and_crossterm(
        quant_block,
        original_block,
        quant_block,
        original_block,
        quant_input,
        original_input,
        {},
        batch_size=2,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    flat_quant = quant_input.reshape(-1, 8).to(dtype)
    flat_original = original_input.reshape(-1, 8).to(dtype)
    assert nsamples == flat_quant.shape[0]
    assert hessian.dtype == crossterm.dtype == dtype
    torch.testing.assert_close(hessian, (2 / nsamples) * flat_quant.T @ flat_quant)
    torch.testing.assert_close(
        crossterm, (2 / nsamples) * (flat_original - flat_quant).T @ flat_quant
    )

    unobserved = torch.nn.Linear(8, 8, bias=False)
    per_module = _compute_per_module_hessians(
        quant_block,
        [quant_block, unobserved],
        quant_input,
        {},
        batch_size=2,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    expert_hessian, expert_nsamples = per_module[quant_block]
    assert expert_nsamples == nsamples
    torch.testing.assert_close(expert_hessian, hessian)
    assert per_module[unobserved] is None


@pytest.mark.parametrize("candidates", ["gptq", "jointq", "mixed"])
def test_autobit_promotes_statistics_dtype(candidates):
    gptq = GPTQ(wbits=4, groupsize=4)
    jointq = JointQ(bits=4, group_size=4)
    quantizers = {"gptq": [gptq], "jointq": [jointq], "mixed": [gptq, jointq]}[candidates]
    quantizer = AutoBitQuantizer(quantizers=quantizers, enable_fused_groups=False)
    expected = torch.float32 if candidates == "gptq" else torch.float64
    assert quantizer.hessian_dtype == expected


class _DenseBlock(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(8, 8, bias=False)
        self.shared = torch.nn.Linear(8, 8, bias=False)
        self.second = torch.nn.Linear(8, 8, bias=False)

    def forward(self, hidden_states, **kwargs):
        return hidden_states + self.second(
            torch.tanh(self.first(hidden_states) + self.shared(hidden_states))
        )


class _DenseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 8)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_DenseBlock(), _DenseBlock()])

    def forward(self, input_ids, **kwargs):
        hidden_states = self.embed(input_ids)
        for block in self.model.layers:
            hidden_states = block(hidden_states, **kwargs)
        return hidden_states


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("candidates", ["jointq", "mixed", "all_jointq"])
def test_runner_jointq_qep_updates_all_dense_layers(
    monkeypatch: pytest.MonkeyPatch, general: bool, candidates: str
) -> None:
    """Every Linear ends up with its dequantized weight: in the model after generic QEP, and
    in the last forward of its block with architecture-aware QEP, which releases the block.
    """
    torch.manual_seed(0)
    model = _DenseModel().half()
    original_weights = {
        name: module.weight.detach().clone()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    weights_in_forward = record_linear_weights_in_block_forwards(model, model.model.layers)
    jointq = JointQ(
        bits=4,
        group_size=4,
        enable_clip_optimize=False,
        calc_quant_error=True,
    )
    quantizer = jointq
    children = [jointq]
    if candidates != "jointq":
        first = (
            GPTQ(wbits=4, groupsize=4, calc_quant_error=True)
            if candidates == "mixed"
            else JointQ(bits=2, group_size=4, enable_clip_optimize=False, calc_quant_error=True)
        )
        first.include_layer_keywords = ["first"]
        jointq.include_layer_keywords = ["shared", "second"]
        children.insert(0, first)
        quantizer = AutoBitQuantizer(
            quantizers=children,
            assignment_strategy="manual",
            enable_fused_groups=False,
            auto_dbf=False,
        )

    corrections = {}
    original_adjust_weight = jointq.adjust_weight

    def record_correction(module, *args, **kwargs):
        original_weight = module.weight.detach().clone()
        original_adjust_weight(module, *args, **kwargs)
        name = jointq.module_to_name[module]
        corrections[name] = torch.linalg.vector_norm(module.weight - original_weight).item()

    monkeypatch.setattr(jointq, "adjust_weight", record_correction)
    model_config = ModelConfig(model_id="toy", device="cpu")
    monkeypatch.setattr(model_config, "load_model", lambda **kwargs: model)
    monkeypatch.setattr(model_config, "load_tokenizer", lambda: None)
    qep_module = (
        "onecomp.qep._quantize_with_qep" if general else "onecomp.qep._quantize_with_qep_arch"
    )
    monkeypatch.setattr(
        f"{qep_module}.prepare_calibration_dataset",
        lambda **kwargs: {"input_ids": torch.arange(24).reshape(6, 4)},
    )
    runner = Runner(
        model_config=model_config,
        quantizer=quantizer,
        calibration_config=CalibrationConfig(max_length=4, num_calibration_samples=6),
        qep=True,
        qep_config=QEPConfig(device="cpu", general=general, exclude_layer_keywords=["shared"]),
        report_progress=False,
    )
    runner.check()
    quantizer.validate_params()
    runner.quantize_with_qep()

    assert set(quantizer.results) == set(original_weights)
    assert any(value > 0 for value in corrections.values())
    assert all("shared" not in name for name in corrections)
    for name, module in model.named_modules():
        if name not in original_weights:
            continue
        applied_weight = module.weight if general else weights_in_forward[name]
        result = quantizer.results[name]
        expected = result.compute_dequantized_weight().to(applied_weight)
        assert torch.isfinite(expected).all()
        assert applied_weight.dtype == original_weights[name].dtype
        assert not torch.equal(applied_weight, original_weights[name])
        torch.testing.assert_close(applied_weight, expected, rtol=0, atol=0)
        assert result.weight_squared_error is not None
        assert (result.output_squared_error is not None) == general
        child = next(child for child in children if name in child.results)
        assert result is child.results[name]
    if candidates != "jointq":
        assert all(child.results for child in children)
