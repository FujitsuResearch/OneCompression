"""CPU operator integration tests for vLLM quantization methods."""

import os
import weakref
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
pytestmark = pytest.mark.skipif(
    not os.environ.get("ONECOMPBLAS_TORCH_LIBRARY"),
    reason="ONECOMPBLAS_TORCH_LIBRARY is not set",
)


def test_fused_dbf_parts_match_onecomp(monkeypatch):
    from onecomp.quantizer.dbf.dbf_layer import DoubleBinaryLinear
    from vllm_plugins.dbf import vllm_plugin

    monkeypatch.setattr(vllm_plugin, "_USE_ONECOMPBLAS", True)
    monkeypatch.setattr(vllm_plugin, "get_tensor_model_parallel_world_size", lambda: 1)
    method = vllm_plugin.DBFLinearMethod(vllm_plugin.DbfConfig([]))
    fused = torch.nn.Module()
    fused._dbf_mod_cfg = {"bits": 1.3}
    method.create_weights(fused, 16, [8, 8], 16, 16, torch.float16)
    mid = fused._dbf_meta["mid_sizes"][0]
    assert mid % 8 != 0

    torch.manual_seed(29)
    parts = []
    for index in range(2):
        part = DoubleBinaryLinear(
            torch.randn(8).half(),
            (torch.randint(0, 2, (8, mid)) * 2 - 1).half(),
            torch.randn(mid).half(),
            (torch.randint(0, 2, (mid, 16)) * 2 - 1).half(),
            torch.randn(16).half(),
            use_gemlite=False,
        )
        for name in ("bp1", "bp3", "scaling0", "scaling2", "scaling4"):
            parameter = getattr(fused, name)
            parameter.weight_loader(parameter, getattr(part, name), index)
        parts.append(part)

    names = ("bp1", "bp3", "scaling0", "scaling2", "scaling4")
    del parameter
    original = {name: weakref.ref(getattr(fused, name)) for name in names}
    reload_bp1 = fused.bp1.detach().clone()
    method.process_weights_after_loading(fused)
    assert all(not hasattr(fused, name) and ref() is None for name, ref in original.items())
    method.process_weights_after_loading(fused)
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    bias = torch.randn(16, dtype=x.dtype)
    with torch.inference_mode():
        expected = torch.cat([part(x) for part in parts], dim=-1) + bias
        torch.testing.assert_close(method.apply(fused, x, bias), expected, atol=0.15, rtol=0.03)

    fused.bp1 = torch.nn.Parameter(reload_bp1, requires_grad=False)
    with pytest.raises(RuntimeError, match="does not support weight reloading"):
        method.process_weights_after_loading(fused)


def test_gptq_method_matches_onecomp_and_rejects_actorder(monkeypatch):
    from onecomp.quantizer.gptq.gptq_layer import GPTQLinear
    from vllm.model_executor import parameter
    from vllm_plugins.gptq import cpu_vllm_plugin

    monkeypatch.setattr(cpu_vllm_plugin, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    config = cpu_vllm_plugin.OneCompBLASGPTQConfig.from_config(
        {"bits": 4, "group_size": 8, "desc_act": False, "checkpoint_format": "gptq"}
    )
    method = cpu_vllm_plugin.OneCompBLASGPTQMethod(config)
    torch.manual_seed(31)
    source = GPTQLinear(
        16, 16, 4, 8, False, torch.randint(0, 16, (16, 16), dtype=torch.int32),
        torch.rand(2, 16).half(), torch.randint(0, 16, (2, 16), dtype=torch.int32),
        device="cpu", use_gemlite=False,
    )
    layer = torch.nn.Module()
    method.create_weights(layer, 16, [16], 16, 16, torch.bfloat16, weight_loader=lambda *args: None)
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        getattr(layer, name).data.copy_(getattr(source, name))
    names = ("qweight", "qzeros", "scales", "g_idx")
    original = {name: weakref.ref(getattr(layer, name)) for name in names}
    reload_qweight = layer.qweight.detach().clone()
    layer.g_idx.data.zero_()
    with pytest.raises(ValueError, match="nonstandard group indices"):
        method.process_weights_after_loading(layer)
    assert all(getattr(layer, name) is ref() for name, ref in original.items())
    layer.g_idx.data.copy_(source.g_idx)
    method.process_weights_after_loading(layer)
    assert all(not hasattr(layer, name) and ref() is None for name, ref in original.items())
    method.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.onecompblas_gptq.scales, source.scales.float(), rtol=0, atol=0)
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        torch.testing.assert_close(method.apply(layer, x), source(x), atol=0.08, rtol=0.02)

    layer.qweight = torch.nn.Parameter(reload_qweight, requires_grad=False)
    with pytest.raises(RuntimeError, match="does not support weight reloading"):
        method.process_weights_after_loading(layer)

    config.desc_act = True
    with pytest.raises(ValueError, match="no actorder"):
        method.create_weights(torch.nn.Module(), 16, [16], 16, 16, torch.float16)
    with pytest.raises(ValueError, match="rotated"):
        cpu_vllm_plugin.OneCompBLASGPTQConfig.from_config(
            {"bits": 4, "group_size": 8, "desc_act": False, "rotated": True}
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_method_adds_bias_before_output_rounding(dtype):
    from onecomp.cpu.onecompblas import OneCompBLASGPTQLinear, load_library
    from onecomp.quantizer.gptq.gptq_layer import GPTQLinear
    from vllm_plugins.gptq.cpu_vllm_plugin import OneCompBLASGPTQMethod

    load_library(os.environ["ONECOMPBLAS_TORCH_LIBRARY"])
    source = GPTQLinear(
        16, 16, 4, 8, False,
        torch.full((16, 16), 9, dtype=torch.int32),
        torch.ones(2, 16), torch.full((2, 16), 8),
        device="cpu", use_gemlite=False,
    )
    layer = SimpleNamespace(onecompblas_gptq=OneCompBLASGPTQLinear(source))
    method = OneCompBLASGPTQMethod(SimpleNamespace(checkpoint_format="gptq"))
    x = torch.zeros(2, 16, dtype=dtype)
    x[:, 0], x[:, 1] = 1, 2**-12
    bias = torch.nn.Parameter(torch.full((16,), -1, dtype=dtype))
    expected = torch.full((2, 16), 2**-12, dtype=dtype)
    torch.testing.assert_close(method.apply(layer, x, bias), expected, rtol=0, atol=0)

    if dtype == torch.float16:
        x.fill_(4096)
        with torch.no_grad():
            bias.fill_(-8192)
        expected.fill_(57344)
        torch.testing.assert_close(method.apply(layer, x, bias), expected, rtol=0, atol=0)


def test_dbf_failed_conversion_keeps_source_weights(monkeypatch):
    from onecomp.cpu import onecompblas
    from vllm_plugins.dbf import vllm_plugin

    monkeypatch.setattr(vllm_plugin, "_USE_ONECOMPBLAS", True)
    monkeypatch.setattr(vllm_plugin, "get_tensor_model_parallel_world_size", lambda: 1)
    method = vllm_plugin.DBFLinearMethod(vllm_plugin.DbfConfig([]))
    layer = torch.nn.Module()
    layer._dbf_mod_cfg = {"bits": 1.3}
    method.create_weights(layer, 16, [8, 8], 16, 16, torch.float16)
    names = ("bp1", "bp3", "scaling0", "scaling2", "scaling4")
    original = {name: getattr(layer, name) for name in names}
    real_linear = onecompblas.OneCompBLASDBFLinear
    calls = 0

    def fail_second_part(part):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("conversion failed")
        return real_linear(part)

    monkeypatch.setattr(onecompblas, "OneCompBLASDBFLinear", fail_second_part)
    with pytest.raises(ValueError, match="conversion failed"):
        method.process_weights_after_loading(layer)
    assert all(getattr(layer, name) is tensor for name, tensor in original.items())
    assert not hasattr(layer, "_dbf_onecompblas_parts")


@pytest.mark.parametrize("kind", ["dbf", "gptq"])
def test_vllm_layerwise_reload_is_rejected(monkeypatch, kind):
    from vllm.model_executor import parameter
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.v1.worker.cpu_model_runner import CPUModelRunner
    from vllm_plugins.dbf import vllm_plugin
    from vllm_plugins.gptq import cpu_vllm_plugin

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    layer = torch.nn.Module()
    if kind == "dbf":
        monkeypatch.setattr(vllm_plugin, "_USE_ONECOMPBLAS", True)
        monkeypatch.setattr(vllm_plugin, "get_tensor_model_parallel_world_size", lambda: 1)
        layer._dbf_mod_cfg = {"bits": 1.3}
        method = vllm_plugin.DBFLinearMethod(vllm_plugin.DbfConfig([]))
        method.create_weights(layer, 16, [8], 16, 8, torch.float16)
    else:
        monkeypatch.setattr(cpu_vllm_plugin, "get_tensor_model_parallel_world_size", lambda: 1)
        config = cpu_vllm_plugin.OneCompBLASGPTQConfig.from_config(
            {"bits": 4, "group_size": 8, "desc_act": False, "checkpoint_format": "gptq"}
        )
        method = cpu_vllm_plugin.OneCompBLASGPTQMethod(config)
        method.create_weights(
            layer, 16, [16], 16, 16, torch.float16, weight_loader=default_weight_loader
        )
    layer.quant_method = method
    for name, param in layer.named_parameters():
        param.data.fill_(1)
        if name == "g_idx":
            param.data.copy_(torch.arange(16) // 8)

    class Model(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear

        def load_weights(self, weights):
            loaded = set()
            for name, value in weights:
                param = self.get_parameter(name)
                param.weight_loader(param, value)
                loaded.add(name)
            return loaded

    model = Model(layer)
    record_metadata_for_reloading(model)
    weights = [(name, param.detach().clone()) for name, param in model.named_parameters()]
    method.process_weights_after_loading(layer)
    runner = SimpleNamespace(
        get_model=lambda: model,
        model_config=SimpleNamespace(dtype=torch.float16, quantization=kind),
    )
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match="does not support weight reloading"),
    ):
        CPUModelRunner.reload_weights(runner, weights_iterator=iter(weights))
