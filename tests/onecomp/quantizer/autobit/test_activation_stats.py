"""Tests for ``onecomp.quantizer.autobit.activation_stats``.

Copyright 2025-2026 Fujitsu Ltd.
"""

from collections.abc import Callable, Iterator

import pytest
import torch
import transformers
from torch import nn
from torch.nn.modules.module import (
    register_module_buffer_registration_hook,
    register_module_parameter_registration_hook,
)

from onecomp.calibration import CalibrationConfig
from onecomp.quantizer.autobit.activation_stats import (
    _move_temporarily,
    collect_activation_stats_blockwise,
)
from tests.onecomp.fixtures.tiny_llama import make_random_calibration_inputs, make_tiny_llama

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
_CONVERSION_FLAGS = [
    pytest.param(False, False, id="default"),
    pytest.param(True, False, id="overwrite_params_on_conversion"),
    pytest.param(False, True, id="swap_params_on_conversion"),
]


@pytest.fixture
def restore_module_conversion_flags() -> Iterator[None]:
    overwrites_params_before = torch.__future__.get_overwrite_module_params_on_conversion()
    swaps_params_before = torch.__future__.get_swap_module_params_on_conversion()
    yield
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params_before)
    torch.__future__.set_swap_module_params_on_conversion(swaps_params_before)


class _SharedWeightModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.second = nn.Linear(4, 4)
        self.second.weight = self.first.weight


class _UnmovableModule(nn.Module):
    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> nn.Module:
        raise RuntimeError("move failed")


class _BufferUpdatingModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("cache", torch.arange(4.0), persistent=False)
        self.register_buffer("calls", torch.zeros(()))
        self.cached_len = 4

    def forward(self, length: int) -> torch.Tensor:
        device = self.cache.device
        if length > self.cached_len:
            self.register_buffer(
                "cache", torch.arange(float(length), device=device), persistent=False
            )
            self.cached_len = length
        self.calls.add_(1)
        self.register_buffer("last_length", torch.tensor(float(length), device=device))
        return self.cache[:length]


def _list_registered_parameters(module: nn.Module) -> dict[tuple[str, str], nn.Parameter]:
    return {
        (owner_name, name): param
        for owner_name, owner in module.named_modules()
        for name, param in owner.named_parameters(recurse=False, remove_duplicate=False)
    }


@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize("fails_in", ["move", "body"])
def test_move_temporarily_puts_back_the_original_parameters_when_moving_or_the_body_raises(
    fails_in: str,
) -> None:
    """An error while moving or in the body still restores the original, shared Parameters."""
    # Not under the swap flag: there, to("meta") turns the original Parameters themselves
    # into meta tensors, which cannot take their CPU data back. The product moves modules
    # only between the CPU and a GPU.
    torch.__future__.set_swap_module_params_on_conversion(False)
    module = _SharedWeightModule()
    if fails_in == "move":
        module.last = _UnmovableModule()
    before = _list_registered_parameters(module)
    state_dict_keys = set(module.state_dict())

    with pytest.raises(RuntimeError, match=f"{fails_in} failed"):
        with _move_temporarily(module, "meta"):
            assert all(param.is_meta for param in _list_registered_parameters(module).values())
            raise RuntimeError("body failed")

    after = _list_registered_parameters(module)
    assert after.keys() == before.keys()
    assert all(after[key] is param for key, param in before.items())
    assert set(module.state_dict()) == state_dict_keys


@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize(("overwrites_params", "swaps_params"), _CONVERSION_FLAGS)
@pytest.mark.parametrize("device", _DEVICES)
def test_move_temporarily_copies_gradients_back_to_the_cpu_when_the_body_raises(
    device: str, overwrites_params: bool, swaps_params: bool
) -> None:
    """Gradients that a backward in a raising body adds to existing ones end up on the CPU."""
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params)
    torch.__future__.set_swap_module_params_on_conversion(swaps_params)
    module = nn.Linear(4, 4)
    module.bias.grad = torch.ones(4)

    with pytest.raises(RuntimeError, match="body failed"):
        with _move_temporarily(module, device):
            module(torch.ones(2, 4, device=device)).sum().backward()
            raise RuntimeError("body failed")

    assert all(param.device.type == "cpu" for param in module.parameters())
    assert torch.equal(module.weight.grad, torch.full((4, 4), 2.0))
    assert torch.equal(module.bias.grad, torch.full((4,), 3.0))


@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize(("overwrites_params", "swaps_params"), _CONVERSION_FLAGS)
@pytest.mark.parametrize("device", _DEVICES)
def test_move_temporarily_keeps_the_gradients_when_moving_a_gradient_raises(
    monkeypatch: pytest.MonkeyPatch, device: str, overwrites_params: bool, swaps_params: bool
) -> None:
    """A move that raises at the existing gradient of a Linear's bias leaves it on the bias."""
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params)
    torch.__future__.set_swap_module_params_on_conversion(swaps_params)
    module = nn.Linear(4, 4)
    module.bias.grad = torch.ones(4)
    bias_grad = module.bias.grad
    move_tensor = torch.Tensor.to

    def move_tensor_unless_bias_grad(
        tensor: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if tensor is bias_grad:
            raise RuntimeError("moving the gradient failed")
        return move_tensor(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", move_tensor_unless_bias_grad)

    with pytest.raises(RuntimeError, match="moving the gradient failed"):
        with _move_temporarily(module, device):
            pass

    assert all(param.device.type == "cpu" for param in module.parameters())
    assert module.bias.grad is not None
    assert torch.equal(module.bias.grad, torch.ones(4))


@pytest.mark.parametrize("device", _DEVICES)
def test_move_temporarily_copies_back_buffers_the_body_replaced_updated_or_added(
    device: str,
) -> None:
    """Buffers that the forward pass replaces, updates or adds are kept, on the CPU."""
    module = _BufferUpdatingModule()

    with _move_temporarily(module, device):
        module(8)

    buffers = dict(module.named_buffers())
    assert all(buffer.device.type == "cpu" for buffer in buffers.values())
    assert torch.equal(buffers["cache"], torch.arange(8.0))
    assert buffers["calls"].item() == 1
    assert buffers["last_length"].item() == 8


@pytest.mark.parametrize("device", _DEVICES)
def test_move_temporarily_runs_no_registration_hooks(device: str) -> None:
    """Moving a BatchNorm1d, which has parameters and buffers, and back calls no global
    parameter or buffer registration hook, as Module.to() does not."""
    module = nn.BatchNorm1d(4)
    registered_names: list[str] = []

    def record_registration(_owner: nn.Module, name: str, _tensor: torch.Tensor) -> None:
        registered_names.append(name)

    handles = [
        register_module_parameter_registration_hook(record_registration),
        register_module_buffer_registration_hook(record_registration),
    ]
    try:
        with _move_temporarily(module, device):
            pass
    finally:
        for handle in handles:
            handle.remove()

    assert registered_names == []


@requires_cuda
@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize(
    "overwrites_params", [False, True], ids=["default", "overwrite_params_on_conversion"]
)
@pytest.mark.parametrize("tie_word_embeddings", [True, False], ids=["tied", "untied"])
def test_collect_activation_stats_keeps_the_original_cpu_parameters_and_no_head_grads(
    monkeypatch: pytest.MonkeyPatch, tie_word_embeddings: bool, overwrites_params: bool
) -> None:
    """After collecting, every parameter is the same object with the same storage and values,
    a tied ``lm_head`` is still tied, and no parameter has a gradient."""
    torch.manual_seed(0)
    model = make_tiny_llama(dtype=torch.float16, tie_word_embeddings=tie_word_embeddings)
    # Set only after building the model: under the flag, .to(dtype) would replace the tied
    # Parameters one by one and untie lm_head before the call.
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tie_word_embeddings
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "onecomp.calibration.prepare_calibration_dataset", make_random_calibration_inputs
    )
    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and ".layers." in name
    ]
    params = model.named_parameters(remove_duplicate=False)
    before = {name: (p, p.data_ptr(), p.clone()) for name, p in params}

    collect_activation_stats_blockwise(
        model,
        candidates,
        CalibrationConfig(num_calibration_samples=4, max_length=8),
        device="cuda",
    )

    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tie_word_embeddings
    after = dict(model.named_parameters(remove_duplicate=False))
    assert all(after[n] is param for n, (param, _, _) in before.items())
    assert {n: t.data_ptr() for n, t in after.items()} == {n: p for n, (_, p, _) in before.items()}
    assert all(torch.equal(after[n], value) for n, (_, _, value) in before.items())
    assert all(p.grad is None for p in model.parameters())
