"""Tests for ``onecomp.quantizer.autobit.activation_stats``.

Copyright 2025-2026 Fujitsu Ltd.
"""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from types import MethodType

import pytest
import torch
import transformers
from torch import nn
from torch.nn.modules.module import (
    register_module_buffer_registration_hook,
    register_module_module_registration_hook,
    register_module_parameter_registration_hook,
)

from onecomp.calibration import CalibrationConfig
from onecomp.quantizer.autobit.activation_stats import (
    _compute_loss_grad,
    _move_temporarily,
    collect_activation_stats_blockwise,
)
from tests.onecomp.fixtures.tiny_llama import (
    VOCAB_SIZE,
    make_random_calibration_inputs,
    make_tiny_llama,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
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


class _JaggedScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.nested.nested_tensor([torch.full((32,), 0.01)], layout=torch.jagged),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.scale.values()


class _Offset(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.offset = torch.full((size,), 0.01)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.offset


def _apply_also_to_offset(
    module: _Offset, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
) -> nn.Module:
    nn.Module._apply(module, fn, recurse)
    module.offset = fn(module.offset)
    return module


class _OwnApplyOffset(_Offset):
    _apply = _apply_also_to_offset


class _OffsetAddedInForward(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "added"):
            self.added = _OwnApplyOffset(hidden_states.shape[-1]).to(hidden_states.device)
        return self.added(hidden_states)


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
        holder = nn.Module()
        holder.register_buffer("value", torch.tensor(float(length), device=device))
        self.holder = holder
        return self.cache[:length]


@contextmanager
def _record_registrations() -> Generator[list[str], None, None]:
    registered_names: list[str] = []

    def record(_owner: nn.Module, name: str, _value: nn.Module | torch.Tensor) -> None:
        registered_names.append(name)

    handles = [
        register_module_module_registration_hook(record),
        register_module_parameter_registration_hook(record),
        register_module_buffer_registration_hook(record),
    ]
    try:
        yield registered_names
    finally:
        for handle in handles:
            handle.remove()


def _list_registered_parameters(module: nn.Module) -> dict[tuple[str, str], nn.Parameter]:
    return {
        (owner_name, name): param
        for owner_name, owner in module.named_modules()
        for name, param in owner.named_parameters(recurse=False, remove_duplicate=False)
    }


def _add_extra_to_block_input(block: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    return (block.extra(args[0]), *args[1:]), kwargs


def _collect_on_cuda(
    model: nn.Module, monkeypatch: pytest.MonkeyPatch, use_curvature_b: bool = True
) -> None:
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "onecomp.calibration.prepare_calibration_dataset", make_random_calibration_inputs
    )
    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and ".layers." in name
    ]
    collect_activation_stats_blockwise(
        model,
        candidates,
        CalibrationConfig(num_calibration_samples=4, max_length=8),
        use_curvature_b=use_curvature_b,
        device="cuda",
    )


@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize("fails_in", ["move", "body"])
def test_move_temporarily_puts_back_the_original_parameters_when_moving_or_the_body_raises(
    monkeypatch: pytest.MonkeyPatch, fails_in: str
) -> None:
    """An error while moving or in the body still restores the original, shared Parameters."""
    # Not under the swap flag: to("meta") would turn the original Parameters themselves into
    # meta tensors, which cannot take their CPU data back (the product moves only to a GPU).
    torch.__future__.set_swap_module_params_on_conversion(False)
    module = _SharedWeightModule()
    if fails_in == "move":
        last_param = module.second.bias
        move_tensor = torch.Tensor.to

        def move_tensor_unless_last_param(
            tensor: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            if tensor is last_param:
                assert module.first.weight.is_meta
                raise RuntimeError("move failed")
            return move_tensor(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", move_tensor_unless_last_param)
    before = _list_registered_parameters(module)
    state_dict_keys = set(module.state_dict())

    with pytest.raises(RuntimeError, match=f"{fails_in} failed"):
        with _move_temporarily(module, device="meta"):
            assert all(param.is_meta for param in _list_registered_parameters(module).values())
            raise RuntimeError("body failed")

    after = _list_registered_parameters(module)
    assert after.keys() == before.keys()
    assert all(after[key] is param for key, param in before.items())
    assert set(module.state_dict()) == state_dict_keys


@requires_cuda
@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize(("overwrites_params", "swaps_params"), _CONVERSION_FLAGS)
def test_move_temporarily_copies_gradients_back_to_the_cpu_when_the_body_raises(
    overwrites_params: bool, swaps_params: bool
) -> None:
    """Gradients that a backward on the GPU in a raising body adds to existing ones end up on
    the CPU."""
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params)
    torch.__future__.set_swap_module_params_on_conversion(swaps_params)
    module = nn.Linear(4, 4)
    module.bias.grad = torch.ones(4)

    with pytest.raises(RuntimeError, match="body failed"):
        with _move_temporarily(module, device="cuda"):
            module(torch.ones(2, 4, device="cuda")).sum().backward()
            raise RuntimeError("body failed")

    assert all(param.device.type == "cpu" for param in module.parameters())
    assert torch.equal(module.weight.grad, torch.full((4, 4), 2.0))
    assert torch.equal(module.bias.grad, torch.full((4,), 3.0))


@requires_cuda
@pytest.mark.usefixtures("restore_module_conversion_flags")
@pytest.mark.parametrize(
    ("overwrites_params", "swaps_params", "beside_own_apply"),
    [
        pytest.param(False, False, False, id="default"),
        pytest.param(True, False, False, id="overwrite_params_on_conversion"),
        pytest.param(False, True, False, id="swap_params_on_conversion"),
        pytest.param(False, True, True, id="swap_params_on_conversion-beside_own_apply"),
    ],
)
def test_move_temporarily_keeps_the_gradients_when_moving_a_gradient_raises(
    monkeypatch: pytest.MonkeyPatch,
    overwrites_params: bool,
    swaps_params: bool,
    beside_own_apply: bool,
) -> None:
    """A move to the GPU that raises at the existing gradient of a Linear's bias, alone or
    beside a module with its own ``_apply``, leaves the gradient on the bias."""
    torch.__future__.set_overwrite_module_params_on_conversion(overwrites_params)
    torch.__future__.set_swap_module_params_on_conversion(swaps_params)
    linear = nn.Linear(4, 4)
    module = nn.Sequential(linear, _OwnApplyOffset(4)) if beside_own_apply else linear
    linear.bias.grad = torch.ones(4)
    bias_grad = linear.bias.grad
    move_tensor = torch.Tensor.to

    def move_tensor_unless_bias_grad(
        tensor: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if tensor is bias_grad:
            raise RuntimeError("moving the gradient failed")
        return move_tensor(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", move_tensor_unless_bias_grad)

    with pytest.raises(RuntimeError, match="moving the gradient failed"):
        with _move_temporarily(module, device="cuda"):
            pass

    assert all(param.device.type == "cpu" for param in module.parameters())
    assert linear.bias.grad is not None
    assert torch.equal(linear.bias.grad, torch.ones(4))


@requires_cuda
def test_move_temporarily_copies_back_buffers_the_body_replaced_updated_or_added() -> None:
    """Buffers that a forward pass on the GPU replaces, updates or adds, also in a submodule
    that it adds, are kept, on the CPU."""
    module = _BufferUpdatingModule()

    with _move_temporarily(module, device="cuda"):
        module(8)

    buffers = dict(module.named_buffers())
    assert all(buffer.device.type == "cpu" for buffer in buffers.values())
    assert torch.equal(buffers["cache"], torch.arange(8.0))
    assert buffers["calls"].item() == 1
    assert buffers["last_length"].item() == 8
    assert buffers["holder.value"].item() == 8


def test_move_temporarily_runs_no_registration_hooks() -> None:
    """Moving a BatchNorm1d, which has parameters and buffers, on the CPU and putting it back
    calls no global module, parameter or buffer registration hook."""
    module = nn.BatchNorm1d(4)

    with _record_registrations() as registered_names:
        with _move_temporarily(module, device="cpu"):
            pass

    assert registered_names == []


@requires_cuda
def test_compute_loss_grad_puts_back_a_norm_that_lm_head_also_holds() -> None:
    """With an lm_head that holds the final norm and a norm weight that already has a
    gradient, the loss gradient comes back and the norm keeps its CPU weight and gradient."""
    torch.manual_seed(0)
    norm = nn.LayerNorm(8)
    lm_head = nn.Sequential(norm, nn.Linear(8, 16))
    norm.weight.grad = torch.ones(8)
    norm_weight = norm.weight

    loss_grad = _compute_loss_grad(
        torch.randn(2, 5, 8), norm, lm_head, torch.randint(0, 16, (2, 5)), "cuda"
    )

    assert loss_grad.shape == (2, 5, 8)
    assert loss_grad.device.type == "cpu"
    assert norm.weight is norm_weight
    assert all(param.device.type == "cpu" for param in lm_head.parameters())
    assert torch.equal(norm.weight.grad, torch.ones(8))


def test_compute_loss_grad_runs_no_registration_hooks() -> None:
    """Computing the loss gradient through a LayerNorm and a Linear on the CPU calls no global
    module, parameter or buffer registration hook."""
    norm, lm_head = nn.LayerNorm(8), nn.Linear(8, 16)

    with _record_registrations() as registered_names:
        _compute_loss_grad(
            torch.randn(2, 5, 8), norm, lm_head, torch.randint(0, 16, (2, 5)), "cpu"
        )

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


@requires_cuda
@pytest.mark.parametrize("kind", ["jagged_parameter", "own_apply_tensor", "instance_apply_tensor"])
def test_collect_activation_stats_moves_back_state_beyond_plain_parameters(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """After collecting on CUDA for a tiny Llama whose first block adds to its input the values
    of a jagged Parameter, or a tensor that its own ``_apply`` moves, defined on its class or
    set on the instance, that state is on the CPU, a CPU forward runs, and the block's plain
    Parameters keep their objects and storage."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    block = model.model.layers[0]
    if kind == "jagged_parameter":
        block.extra = _JaggedScale()
    elif kind == "own_apply_tensor":
        block.extra = _OwnApplyOffset(32)
    else:
        block.extra = _Offset(32)
        block.extra._apply = MethodType(_apply_also_to_offset, block.extra)
    block.register_forward_pre_hook(_add_extra_to_block_input, with_kwargs=True)
    plain_params = {
        name: (param, param.data_ptr())
        for name, param in block.named_parameters()
        if not name.startswith("extra.")
    }

    _collect_on_cuda(model, monkeypatch)

    extra_state = block.extra.scale.values() if kind == "jagged_parameter" else block.extra.offset
    assert extra_state.device.type == "cpu"
    model(torch.randint(0, VOCAB_SIZE, (2, 8)))
    after = dict(block.named_parameters())
    assert all(after[name] is param for name, (param, _) in plain_params.items())
    assert all(after[name].data_ptr() == ptr for name, (_, ptr) in plain_params.items())


@requires_cuda
def test_collect_activation_stats_moves_back_a_child_added_in_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the curvature, which would move each block a second time, a submodule with its
    own ``_apply`` that the first block adds in its first forward pass ends up on the CPU, and a
    CPU forward runs."""
    torch.manual_seed(0)
    model = make_tiny_llama()
    block = model.model.layers[0]
    block.extra = _OffsetAddedInForward()
    block.register_forward_pre_hook(_add_extra_to_block_input, with_kwargs=True)

    _collect_on_cuda(model, monkeypatch, use_curvature_b=False)

    assert block.extra.added.offset.device.type == "cpu"
    model(torch.randint(0, VOCAB_SIZE, (2, 8)))


@requires_cuda
@pytest.mark.usefixtures("restore_module_conversion_flags")
def test_collect_activation_stats_keeps_a_tied_lm_head_when_the_norm_has_its_own_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under the overwrite flag, with a final norm that holds a submodule with its own
    ``_apply``, ``lm_head`` is still tied to the same Parameter with the same storage, and the
    submodule's tensor ends up on the CPU."""
    torch.manual_seed(0)
    model = make_tiny_llama(tie_word_embeddings=True)
    model.model.norm.extra = _OwnApplyOffset(32)
    lm_head_weight = model.lm_head.weight
    data_ptr = lm_head_weight.data_ptr()
    torch.__future__.set_overwrite_module_params_on_conversion(True)

    _collect_on_cuda(model, monkeypatch)

    assert model.lm_head.weight is lm_head_weight
    assert model.model.embed_tokens.weight is lm_head_weight
    assert lm_head_weight.data_ptr() == data_ptr
    assert model.model.norm.extra.offset.device.type == "cpu"
