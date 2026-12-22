"""Integration tests for the optional onecompBLAS PyTorch operator."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = os.environ.get("ONECOMPBLAS_TORCH_LIBRARY")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    if not LIBRARY:
        pytest.skip("ONECOMPBLAS_TORCH_LIBRARY is not set")
    wrapper = _load_module("onecompblas_wrapper", "onecomp/cpu/onecompblas.py")
    dbf = _load_module("onecompblas_test_dbf", "onecomp/quantizer/dbf/dbf_layer.py")
    gptq = _load_module("onecompblas_test_gptq", "onecomp/quantizer/gptq/gptq_layer.py")
    wrapper.load_library(LIBRARY)
    return wrapper, dbf, gptq


def test_import_does_not_require_gguf():
    code = """
import builtins

original_import = builtins.__import__
def without_gguf(name, *args, **kwargs):
    if name == "gguf" or name.startswith("gguf."):
        raise ModuleNotFoundError("No module named 'gguf'", name="gguf")
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_gguf
import onecomp.cpu.onecompblas
from onecomp.cpu.export.blocks import select_gguf_type
try:
    select_gguf_type(4, True)
except ImportError as exc:
    assert "pip install 'onecomp[gguf]'" in str(exc)
else:
    raise AssertionError("GGUF export must report its missing dependency")
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mid", [1, 13, 16])
def test_dbf_matches_existing_layer(modules, dtype, mid):
    wrapper, dbf, _ = modules
    torch.manual_seed(12)

    def signs(*shape):
        return (torch.randint(0, 2, shape) * 2 - 1).half()

    layer = dbf.DoubleBinaryLinear(
        torch.randn(24).half(),
        signs(24, mid),
        torch.randn(mid).half(),
        signs(mid, 24),
        torch.randn(24).half(),
        bias=torch.randn(24).half(),
        use_gemlite=False,
    )
    x = torch.randn(2, 3, 24, dtype=dtype).transpose(0, 1)
    result = wrapper.OneCompBLASDBFLinear(layer)(x)
    torch.testing.assert_close(
        result, layer(x), atol=0.15 if dtype == torch.bfloat16 else 0.03, rtol=0.03
    )


@pytest.mark.parametrize("mid", [1, 13, 16])
def test_dbf_fp16_padding_does_not_introduce_nan(modules, mid):
    wrapper, dbf, _ = modules
    factor = torch.ones(mid, 1024, dtype=torch.float16)
    factor[:, 512:] = -1
    layer = dbf.DoubleBinaryLinear(
        torch.ones(8),
        torch.ones(8, mid),
        torch.ones(mid),
        factor,
        torch.ones(1024),
        use_gemlite=False,
    )
    x = torch.full((2, 1024), 64, dtype=torch.float16)
    expected = layer(x)
    torch.testing.assert_close(expected, torch.zeros_like(expected), rtol=0, atol=0)
    result = wrapper.OneCompBLASDBFLinear(layer)(x)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_gptq_matches_existing_layer(modules, dtype, checkpoint_format):
    wrapper, _, gptq = modules
    torch.manual_seed(22)
    weight = torch.randint(0, 16, (16, 24), dtype=torch.int32)
    scales = torch.rand(2, 16).half() / 4
    zeros = torch.randint(0, 16, (2, 16), dtype=torch.int32)
    zeros[0, :2] = torch.tensor([0, 15])
    layer = gptq.GPTQLinear(
        24,
        16,
        4,
        16,
        False,
        weight,
        scales,
        zeros,
        bias=torch.randn(16),
        device="cpu",
        use_gemlite=False,
    )
    if checkpoint_format == "gptq_v2":
        layer.qzeros = gptq.pack_zeros(zeros, 4)
        layer.checkpoint_format = "gptq_v2"
    x = torch.randn(2, 3, 24, dtype=dtype).transpose(0, 1)
    result = wrapper.OneCompBLASGPTQLinear(layer)(x)
    torch.testing.assert_close(
        result, layer(x), atol=0.08 if dtype == torch.bfloat16 else 0.02, rtol=0.02
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_bias_is_added_before_output_rounding(modules, dtype):
    wrapper, _, gptq = modules
    layer = gptq.GPTQLinear(
        16, 16, 4, 8, False,
        torch.full((16, 16), 9, dtype=torch.int32),
        torch.ones(2, 16), torch.full((2, 16), 8),
        bias=torch.full((16,), -1.0), device="cpu", use_gemlite=False,
    )
    converted = wrapper.OneCompBLASGPTQLinear(layer)
    x = torch.zeros(2, 16, dtype=dtype)
    x[:, 0], x[:, 1] = 1, 2**-12
    expected = torch.full((2, 16), 2**-12, dtype=dtype)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(converted(x), expected, rtol=0, atol=0)

    if dtype == torch.float16:
        layer.bias.fill_(-8192)
        converted.bias.fill_(-8192)
        x.fill_(4096)
        expected.fill_(57344)
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(converted(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_model_dtype_conversion_casts_scales_and_supports_inference(modules, dtype):
    wrapper, _, gptq = modules
    layer = gptq.GPTQLinear(
        16,
        16,
        4,
        8,
        False,
        torch.full((16, 16), 9, dtype=torch.int32),
        torch.full((2, 16), 1.0009765625),
        torch.full((2, 16), 8),
        device="cpu",
        use_gemlite=False,
    )
    converted = wrapper.OneCompBLASGPTQLinear(layer)
    model = torch.nn.Sequential(converted)
    expected_scales = converted.scales.clone()
    x = torch.ones(1, 16, dtype=dtype)

    model.to(dtype=dtype)
    assert converted.scales.dtype == dtype
    torch.testing.assert_close(converted.scales, expected_scales.to(dtype), rtol=0, atol=0)
    result = model(x)
    expected = torch.ops.onecompblas.quantized_linear(
        x, converted.weight, 1, expected_scales.to(dtype).float(), converted.zeros, 8, 16
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    model.float()
    assert converted.scales.dtype == torch.float32
    torch.testing.assert_close(converted.scales, expected_scales.to(dtype).float(), rtol=0, atol=0)
    torch.testing.assert_close(model(x), result, rtol=0, atol=0)


def test_rejects_nonstandard_gptq_groups(modules):
    wrapper, _, gptq = modules
    layer = gptq.GPTQLinear(
        16,
        16,
        4,
        8,
        False,
        torch.zeros(16, 16, dtype=torch.int32),
        torch.ones(2, 16),
        torch.ones(2, 16),
        device="cpu",
        use_gemlite=False,
    )
    layer.g_idx[0] = 1
    with pytest.raises(ValueError, match="actorder"):
        wrapper.OneCompBLASGPTQLinear(layer)


def test_empty_batch_and_grad_rejected(modules):
    wrapper, _, gptq = modules
    layer = gptq.GPTQLinear(
        16,
        16,
        4,
        8,
        False,
        torch.zeros(16, 16, dtype=torch.int32),
        torch.ones(2, 16),
        torch.ones(2, 16),
        device="cpu",
        use_gemlite=False,
    )
    converted = wrapper.OneCompBLASGPTQLinear(layer)
    assert converted(torch.empty(0, 16)).shape == (0, 16)
    with pytest.raises(ValueError, match="inference only"):
        converted(torch.ones(1, 16, requires_grad=True))


def test_convert_model_preserves_aliases_and_output(modules):
    wrapper, _, _ = modules
    from onecomp.quantizer.dbf.dbf_layer import DoubleBinaryLinear

    layer = DoubleBinaryLinear(
        torch.ones(8),
        torch.ones(8, 13),
        torch.ones(13),
        torch.ones(13, 16),
        torch.ones(16),
        use_gemlite=False,
    )
    model = torch.nn.Module()
    model.first = layer
    model.second = layer
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = layer(x)
        assert wrapper.convert_model(model) is model
        torch.testing.assert_close(model.first(x), expected, atol=0.1, rtol=0.03)
    assert model.first is model.second


def test_convert_model_rejects_hooks_before_mutating(modules):
    wrapper, _, _ = modules
    from onecomp.quantizer.dbf.dbf_layer import DoubleBinaryLinear

    layer = DoubleBinaryLinear(
        torch.ones(8),
        torch.ones(8, 8),
        torch.ones(8),
        torch.ones(8, 8),
        torch.ones(8),
        use_gemlite=False,
    )
    model = torch.nn.Sequential(layer)
    layer.register_forward_pre_hook(lambda module, inputs: None)
    with pytest.raises(ValueError, match="hooks would be lost"):
        wrapper.convert_model(model)
    assert model[0] is layer


@pytest.mark.parametrize(
    "hook_name",
    [
        "register_state_dict_pre_hook",
        "register_state_dict_post_hook",
        "register_load_state_dict_pre_hook",
        "register_load_state_dict_post_hook",
        "register_full_backward_pre_hook",
    ],
)
def test_convert_model_rejects_serialization_and_backward_pre_hooks(hook_name):
    from onecomp.cpu.onecompblas import convert_model
    from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

    def make_layer():
        return GPTQLinear(
            16,
            16,
            4,
            8,
            False,
            torch.zeros(16, 16, dtype=torch.int32),
            torch.ones(2, 16),
            torch.ones(2, 16),
            device="cpu",
            use_gemlite=False,
        )

    first, hooked = make_layer(), make_layer()
    model = torch.nn.Sequential(first, hooked)

    def hook(*args):
        if hook_name == "register_state_dict_post_hook":
            args[1][args[2] + "extra"] = torch.tensor(7)

    getattr(hooked, hook_name)(hook)
    before = model.state_dict()
    if hook_name == "register_state_dict_post_hook":
        assert before["1.extra"].item() == 7
    with pytest.raises(ValueError, match="hooks would be lost"):
        convert_model(model)
    assert model[0] is first and model[1] is hooked
    after = model.state_dict()
    assert before.keys() == after.keys()
    for key in before:
        torch.testing.assert_close(after[key], before[key])


def test_convert_model_gptq_and_failure_are_atomic(modules):
    wrapper, _, _ = modules
    from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

    def layer():
        return GPTQLinear(
            16,
            16,
            4,
            8,
            False,
            torch.zeros(16, 16, dtype=torch.int32),
            torch.ones(2, 16),
            torch.ones(2, 16),
            device="cpu",
            use_gemlite=False,
        )

    first, second = layer(), layer()
    model = torch.nn.Sequential(first, second)
    second.g_idx[0] = 1
    with pytest.raises(ValueError, match="actorder"):
        wrapper.convert_model(model)
    assert model[0] is first and model[1] is second
    second.g_idx[0] = 0
    x = torch.randn(1, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = model(x)
        wrapper.convert_model(model)
        torch.testing.assert_close(model(x), expected, atol=0.1, rtol=0.03)
    assert all(isinstance(item, wrapper.OneCompBLASGPTQLinear) for item in model)
