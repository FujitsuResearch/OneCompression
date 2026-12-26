"""Unit tests for onecomp.utils.blockwise.

Focused on the Qwen3.6-style hybrid linear-attention / full-attention support:
``_get_block_layer_type``'s ``linear_attn`` fallback, the new
``_create_linear_attention_mask`` helper, the mask-creator dispatch added to
``_compute_per_type_attention_masks``, and end-to-end detection of hybrid
layer types in ``get_blocks_and_inputs``.

Copyright 2025-2026 Fujitsu Ltd.
"""

from collections import UserDict
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

import onecomp.utils.blockwise as blockwise_mod
from onecomp.utils.blockwise import (
    _ATTN_MASK_MAP_KEY,
    _compute_per_type_attention_masks,
    _create_linear_attention_mask,
    _get_block_layer_type,
    block_holds_tensors_unmovable_to_meta,
    blocks_share_submodules_or_tensors,
    expand_kwargs_batch,
    forward_input,
    get_blocks_and_inputs,
    move_kwargs_to_device,
    prepare_block_kwargs,
)
from tests.onecomp.fixtures.tiny_llama import LazyOffset

# ---------------------------------------------------------------------------
# _get_block_layer_type
# ---------------------------------------------------------------------------


def test_get_block_layer_type_from_top_level_layer_type():
    block = nn.Module()
    block.layer_type = "full_attention"
    assert _get_block_layer_type(block) == "full_attention"


def test_get_block_layer_type_from_block_type():
    block = nn.Module()
    block.block_type = "sliding_attention"
    assert _get_block_layer_type(block) == "sliding_attention"


def test_get_block_layer_type_from_self_attn():
    block = nn.Module()
    block.self_attn = nn.Module()
    block.self_attn.layer_type = "full_attention"
    assert _get_block_layer_type(block) == "full_attention"


def test_get_block_layer_type_from_linear_attn():
    """Qwen3.6-style hybrid blocks expose their linear-attention sub-module as
    ``linear_attn`` rather than ``self_attn``."""
    block = nn.Module()
    block.linear_attn = nn.Module()
    block.linear_attn.layer_type = "linear_attention"
    assert _get_block_layer_type(block) == "linear_attention"


def test_get_block_layer_type_none_when_nothing_set():
    block = nn.Module()
    assert _get_block_layer_type(block) is None


def test_get_block_layer_type_priority_order():
    """layer_type > block_type > self_attn.layer_type > linear_attn.layer_type."""
    block = nn.Module()
    block.linear_attn = nn.Module()
    block.linear_attn.layer_type = "linear_attention"
    block.self_attn = nn.Module()
    block.self_attn.layer_type = "full_attention"
    block.block_type = "block_type_value"
    block.layer_type = "layer_type_value"

    assert _get_block_layer_type(block) == "layer_type_value"

    del block.layer_type
    assert _get_block_layer_type(block) == "block_type_value"

    del block.block_type
    assert _get_block_layer_type(block) == "full_attention"


# ---------------------------------------------------------------------------
# _create_linear_attention_mask
# ---------------------------------------------------------------------------


def test_create_linear_attention_mask_none_attention_mask():
    assert (
        _create_linear_attention_mask(
            config=MagicMock(),
            inputs_embeds=torch.zeros(1, 4, 8),
            attention_mask=None,
        )
        is None
    )


def test_create_linear_attention_mask_with_previous_state_returns_none():
    past_key_values = MagicMock()
    past_key_values.has_previous_state.return_value = True

    result = _create_linear_attention_mask(
        config=MagicMock(),
        inputs_embeds=torch.zeros(1, 4, 8),
        attention_mask=torch.zeros(1, 4, dtype=torch.long),
        past_key_values=past_key_values,
    )
    assert result is None


def test_create_linear_attention_mask_all_attended_returns_none():
    """No padding present (all-ones mask) => no explicit mask needed."""
    result = _create_linear_attention_mask(
        config=MagicMock(),
        inputs_embeds=torch.zeros(1, 4, 8),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
    )
    assert result is None


def test_create_linear_attention_mask_with_padding_returns_bool_mask():
    attention_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)

    result = _create_linear_attention_mask(
        config=MagicMock(),
        inputs_embeds=torch.zeros(1, 4, 8),
        attention_mask=attention_mask,
    )

    assert result is not None
    assert result.dtype == torch.bool
    assert torch.equal(result, attention_mask.bool())


# ---------------------------------------------------------------------------
# _compute_per_type_attention_masks
# ---------------------------------------------------------------------------


def _blocks_parent(hidden_size=8):
    parent = nn.Module()
    parent.config = MagicMock(hidden_size=hidden_size)
    parent.dummy_param = nn.Parameter(torch.zeros(1))
    return parent


def test_compute_per_type_attention_masks_returns_none_without_position_ids():
    parent = _blocks_parent()
    result = _compute_per_type_attention_masks(parent, {}, {"full_attention", "sliding_attention"})
    assert result is None


def test_compute_per_type_attention_masks_returns_none_for_single_type():
    parent = _blocks_parent()
    kwargs = {"position_ids": torch.arange(4).unsqueeze(0)}
    result = _compute_per_type_attention_masks(parent, kwargs, {"full_attention"})
    assert result is None


def test_compute_per_type_attention_masks_gemma_like_dispatch():
    """Regression guard: full_attention/sliding_attention models keep using
    create_causal_mask / create_sliding_window_causal_mask."""
    parent = _blocks_parent()
    kwargs = {"position_ids": torch.arange(4).unsqueeze(0)}
    full_sentinel = object()
    sliding_sentinel = object()

    with (
        patch(
            "transformers.masking_utils.create_causal_mask", return_value=full_sentinel
        ) as m_full,
        patch(
            "transformers.masking_utils.create_sliding_window_causal_mask",
            return_value=sliding_sentinel,
        ) as m_sliding,
    ):
        result = _compute_per_type_attention_masks(
            parent, kwargs, {"full_attention", "sliding_attention"}
        )

    assert result == {"full_attention": full_sentinel, "sliding_attention": sliding_sentinel}
    m_full.assert_called_once()
    m_sliding.assert_called_once()


def test_compute_per_type_attention_masks_qwen36_hybrid_dispatch():
    """The Qwen3.6-style hybrid branch must route 'linear_attention' through
    _create_linear_attention_mask and 'full_attention' through create_causal_mask,
    instead of the Gemma-style full/sliding pair."""
    parent = _blocks_parent()
    kwargs = {"position_ids": torch.arange(4).unsqueeze(0)}
    full_sentinel = object()
    linear_sentinel = object()

    with (
        patch(
            "transformers.masking_utils.create_causal_mask", return_value=full_sentinel
        ) as m_full,
        patch(
            "onecomp.utils.blockwise._create_linear_attention_mask",
            return_value=linear_sentinel,
        ) as m_linear,
        patch("transformers.masking_utils.create_sliding_window_causal_mask") as m_sliding,
    ):
        result = _compute_per_type_attention_masks(
            parent, kwargs, {"linear_attention", "full_attention"}
        )

    assert result == {"full_attention": full_sentinel, "linear_attention": linear_sentinel}
    m_full.assert_called_once()
    m_linear.assert_called_once()
    m_sliding.assert_not_called()


def test_compute_per_type_attention_masks_unknown_type_is_skipped():
    parent = _blocks_parent()
    kwargs = {"position_ids": torch.arange(4).unsqueeze(0)}
    full_sentinel = object()

    with (
        patch("transformers.masking_utils.create_causal_mask", return_value=full_sentinel),
        patch("transformers.masking_utils.create_sliding_window_causal_mask"),
    ):
        result = _compute_per_type_attention_masks(
            parent, kwargs, {"full_attention", "some_unknown_type"}
        )

    assert result is None  # only one recognized entry => len(mask_map) <= 1


# ---------------------------------------------------------------------------
# get_blocks_and_inputs: end-to-end hybrid-layer-type detection
# ---------------------------------------------------------------------------


class _FakeSubAttn(nn.Module):
    def __init__(self, layer_type: str):
        super().__init__()
        self.layer_type = layer_type


class _FakeDecoderLayer(GradientCheckpointingLayer):
    """Minimal stand-in for a Qwen3.6-style hybrid decoder layer.

    Linear-attention layers expose their sub-module as ``linear_attn``;
    full-attention layers expose it as ``self_attn`` (mirrors
    onecomp/pre_process/quant_models.py's real wrappers).
    """

    def __init__(self, hidden_size: int, layer_type: str):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        if layer_type == "linear_attention":
            self.linear_attn = _FakeSubAttn(layer_type)
        else:
            self.self_attn = _FakeSubAttn(layer_type)

    def forward(self, hidden_states, *args, **kwargs):
        return (self.proj(hidden_states),)


class _FakeInnerModel(nn.Module):
    def __init__(self, config, blocks: nn.ModuleList):
        super().__init__()
        self.config = config
        self.layers = blocks


class _FakeCausalLM(nn.Module):
    def __init__(self, layer_types, hidden_size=8, vocab_size=16):
        super().__init__()
        config = MagicMock(layer_types=layer_types, hidden_size=hidden_size)
        blocks = nn.ModuleList([_FakeDecoderLayer(hidden_size, lt) for lt in layer_types])
        self.model = _FakeInnerModel(config, blocks)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids, **kwargs):
        hidden = self.embed_tokens(input_ids)
        for layer in self.model.layers:
            out = layer(hidden, **kwargs)
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden


class _RecordingFakeCausalLM(_FakeCausalLM):
    def __init__(self, layer_types, hidden_size=8, vocab_size=16):
        super().__init__(layer_types, hidden_size=hidden_size, vocab_size=vocab_size)
        self.forward_shapes = []

    def forward(self, input_ids, **kwargs):
        self.forward_shapes.append(
            {
                "input_ids": tuple(input_ids.shape),
                **{k: tuple(v.shape) for k, v in kwargs.items() if isinstance(v, torch.Tensor)},
            }
        )
        return super().forward(input_ids, **kwargs)


def _make_model_and_inputs(layer_types, hidden_size=8, batch=2, seq_len=5, vocab_size=16):
    model = _FakeCausalLM(layer_types, hidden_size=hidden_size, vocab_size=vocab_size)
    model.eval()
    input_ids = torch.randint(0, vocab_size, (batch, seq_len))
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, seq_len)
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)
    model_inputs = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
    }
    return model, model_inputs


def test_get_blocks_and_inputs_detects_qwen36_linear_full_hybrid():
    model, model_inputs = _make_model_and_inputs(["full_attention", "linear_attention"])
    full_sentinel = object()

    with patch("transformers.masking_utils.create_causal_mask", return_value=full_sentinel):
        blocks, inps, kwargs = get_blocks_and_inputs(model, model_inputs, batch_size=2)

    assert len(blocks) == 2
    assert inps.shape == (2, 5, 8)

    mask_map = kwargs[_ATTN_MASK_MAP_KEY]
    assert mask_map["full_attention"] is full_sentinel
    # The internal dummy padding mask fed to _create_linear_attention_mask is
    # always all-ones, so this always resolves to "no explicit mask needed"
    # regardless of the caller's real attention_mask.
    assert mask_map["linear_attention"] is None


def test_get_blocks_and_inputs_single_layer_type_has_no_mask_map():
    """Non-hybrid models (single layer type) must be unaffected by the new
    hybrid-detection branch: no attention-mask map should be computed."""
    model, model_inputs = _make_model_and_inputs(["full_attention", "full_attention"])

    blocks, inps, kwargs = get_blocks_and_inputs(model, model_inputs, batch_size=2)

    assert len(blocks) == 2
    assert _ATTN_MASK_MAP_KEY not in kwargs


def test_get_blocks_and_inputs_slices_model_kwargs_for_input_capture():
    model = _RecordingFakeCausalLM(["full_attention", "full_attention"])
    _, model_inputs = _make_model_and_inputs(
        ["full_attention", "full_attention"], batch=5, seq_len=4
    )
    model_inputs["mm_token_type_ids"] = torch.zeros_like(model_inputs["input_ids"])

    _, inps, _ = get_blocks_and_inputs(model, model_inputs, batch_size=2)

    assert inps.shape == (5, 4, 8)
    # call 0 captures batch-independent kwargs with a single sample.
    assert model.forward_shapes[1]["input_ids"] == (2, 4)
    assert model.forward_shapes[1]["attention_mask"] == (2, 4)
    assert model.forward_shapes[1]["position_ids"] == (2, 4)
    assert model.forward_shapes[1]["mm_token_type_ids"] == (2, 4)
    assert model.forward_shapes[3]["input_ids"] == (1, 4)
    assert model.forward_shapes[3]["attention_mask"] == (1, 4)
    assert model.forward_shapes[3]["position_ids"] == (1, 4)
    assert model.forward_shapes[3]["mm_token_type_ids"] == (1, 4)


# ---------------------------------------------------------------------------
# UserDict kwargs
# ---------------------------------------------------------------------------


def test_expand_kwargs_batch_expands_nested_user_dict():
    shared_kv_states = UserDict(
        {
            "key": torch.zeros(1, 2, 4),
            "value": torch.ones(1, 2, 4),
        }
    )

    result = expand_kwargs_batch({"shared_kv_states": shared_kv_states}, batch_size=3)

    assert result["shared_kv_states"] is shared_kv_states
    assert result["shared_kv_states"]["key"].shape == (3, 2, 4)
    assert result["shared_kv_states"]["value"].shape == (3, 2, 4)


def test_expand_kwargs_batch_preserves_user_dict_updates_between_blocks():
    shared_kv_states = UserDict()
    provider_kwargs = expand_kwargs_batch({"shared_kv_states": shared_kv_states}, batch_size=2)

    provider_kwargs["shared_kv_states"]["full_attention"] = torch.zeros(1, 2, 4)
    consumer_kwargs = expand_kwargs_batch({"shared_kv_states": shared_kv_states}, batch_size=2)

    assert provider_kwargs["shared_kv_states"] is shared_kv_states
    assert consumer_kwargs["shared_kv_states"] is shared_kv_states
    assert consumer_kwargs["shared_kv_states"]["full_attention"].shape == (2, 2, 4)


def test_move_kwargs_to_device_moves_nested_user_dict():
    shared_kv_states = UserDict({"key": torch.zeros(1, 2, 4)})

    result = move_kwargs_to_device(shared_kv_states, torch.device("meta"))

    assert result is shared_kv_states
    assert result["key"].device == torch.device("meta")


def test_prepare_block_kwargs_slices_shared_kv_for_consumer_block():
    block = nn.Module()
    block.self_attn = nn.Module()
    block.self_attn.layer_type = "full_attention"
    block.self_attn.is_kv_shared_layer = True
    key_states = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    value_states = key_states + 100
    shared_kv_states = UserDict({"full_attention": (key_states, value_states)})

    result = prepare_block_kwargs(
        {"shared_kv_states": shared_kv_states},
        block,
        pli=None,
        offset=1,
        batch_size=2,
        device=torch.device("cpu"),
    )

    assert result["shared_kv_states"] is not shared_kv_states
    sliced_key, sliced_value = result["shared_kv_states"]["full_attention"]
    assert torch.equal(sliced_key, key_states[1:3])
    assert torch.equal(sliced_value, value_states[1:3])


def test_prepare_block_kwargs_uses_fresh_shared_kv_for_provider_block():
    block = nn.Module()
    block.self_attn = nn.Module()
    block.self_attn.store_full_length_kv = True
    shared_kv_states = UserDict({"full_attention": (torch.zeros(4, 2, 3), torch.ones(4, 2, 3))})

    result = prepare_block_kwargs(
        {"shared_kv_states": shared_kv_states},
        block,
        pli=None,
        offset=0,
        batch_size=2,
        device=torch.device("cpu"),
    )

    assert result["shared_kv_states"] is not shared_kv_states
    assert result["shared_kv_states"] == {}


class _SharedKvProviderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.store_full_length_kv = True

    def forward(self, hidden_states, *, shared_kv_states):
        key_states = hidden_states[..., :3].clone()
        value_states = key_states + 100
        shared_kv_states["full_attention"] = (key_states, value_states)
        return hidden_states + 1


class _SharedKvConsumerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.layer_type = "full_attention"
        self.self_attn.is_kv_shared_layer = True
        self.seen_key_batches = []
        self.seen_value_batches = []

    def forward(self, hidden_states, *, shared_kv_states):
        key_states, value_states = shared_kv_states["full_attention"]
        self.seen_key_batches.append(key_states.detach().cpu())
        self.seen_value_batches.append(value_states.detach().cpu())
        return hidden_states + key_states.sum(dim=-1, keepdim=True)


def test_forward_input_carries_shared_kv_from_provider_to_consumer_by_batch_slice():
    inps = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(5, 4, 6)
    kwargs = {"shared_kv_states": UserDict()}

    provider_out = forward_input(
        inps,
        _SharedKvProviderBlock(),
        kwargs,
        batch_size=2,
        device=torch.device("cpu"),
    )
    consumer = _SharedKvConsumerBlock()
    consumer_out = forward_input(
        provider_out,
        consumer,
        kwargs,
        batch_size=2,
        device=torch.device("cpu"),
    )

    stored_key, stored_value = kwargs["shared_kv_states"]["full_attention"]
    assert torch.equal(stored_key, inps[..., :3])
    assert torch.equal(stored_value, inps[..., :3] + 100)
    assert [tuple(batch.shape) for batch in consumer.seen_key_batches] == [
        (2, 4, 3),
        (2, 4, 3),
        (1, 4, 3),
    ]
    assert torch.equal(consumer.seen_key_batches[0], inps[:2, :, :3])
    assert torch.equal(consumer.seen_key_batches[1], inps[2:4, :, :3])
    assert torch.equal(consumer.seen_key_batches[2], inps[4:5, :, :3])
    assert torch.equal(consumer.seen_value_batches[2], inps[4:5, :, :3] + 100)
    assert consumer_out.shape == provider_out.shape


class _AffineBlock(nn.Module):
    def __init__(
        self, out_dtype: torch.dtype | None = None, out_features: int | None = None
    ) -> None:
        super().__init__()
        self.out_dtype = out_dtype
        self.out_features = out_features

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = hidden_states * 2 + 1
        if self.out_features is not None:
            out = out[..., : self.out_features]
        return out if self.out_dtype is None else out.to(self.out_dtype)


class _LastBatchChangesBlock(nn.Module):
    def __init__(self, full_batch_size: int, changed_attribute: str) -> None:
        super().__init__()
        self.full_batch_size = full_batch_size
        self.changed_attribute = changed_attribute

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = hidden_states * 2 + 1
        if hidden_states.shape[0] == self.full_batch_size:
            return out
        if self.changed_attribute == "dtype":
            return out.float() + 1e-4
        return out[:, :1]


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_forward_input_inplace_writes_the_default_output_into_inps(device: str) -> None:
    """The in-place path returns ``inps`` itself, holding the default path's output."""
    block_device = torch.device(device)
    inps = torch.arange(5 * 4 * 6, dtype=torch.float16).reshape(5, 4, 6)
    expected = forward_input(inps.clone(), _AffineBlock(), {}, batch_size=2, device=block_device)

    out = forward_input(inps, _AffineBlock(), {}, batch_size=2, device=block_device, inplace=True)

    assert out is inps
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_forward_input_inplace_returns_inps_on_the_gpu_when_every_batch_is_written() -> None:
    """``inps`` on the GPU, overwritten by every batch, comes back on the GPU with the
    default path's values, which the default path returns on the CPU."""
    gpu = torch.device("cuda")
    inps = torch.arange(5 * 4 * 6, dtype=torch.float16, device=gpu).reshape(5, 4, 6)
    expected = forward_input(inps.clone(), _AffineBlock(), {}, batch_size=2, device=gpu)

    out = forward_input(inps, _AffineBlock(), {}, batch_size=2, device=gpu, inplace=True)

    assert out is inps
    assert out.device.type == "cuda"
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize(
    "out_dtype, out_features", [(torch.float32, None), (None, 3)], ids=["dtype", "shape"]
)
def test_forward_input_inplace_returns_a_new_tensor_when_the_block_changes_dtype_or_shape(
    out_dtype: torch.dtype | None, out_features: int | None
) -> None:
    """A block that returns float32 or fewer features gets a new tensor; ``inps`` is intact."""
    inps = torch.arange(5 * 4 * 6, dtype=torch.float16).reshape(5, 4, 6)
    original = inps.clone()
    block = _AffineBlock(out_dtype=out_dtype, out_features=out_features)
    expected = forward_input(original, block, {}, batch_size=2, device=torch.device("cpu"))

    out = forward_input(inps, block, {}, batch_size=2, device=torch.device("cpu"), inplace=True)

    assert out is not inps
    assert torch.equal(inps, original)
    assert out.dtype == expected.dtype
    assert torch.equal(out, expected)


class _InputViewBlock(nn.Module):
    def __init__(self, returns_transposed_view: bool) -> None:
        super().__init__()
        self.returns_transposed_view = returns_transposed_view

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.transpose(1, 2) if self.returns_transposed_view else hidden_states


@pytest.mark.parametrize(
    "returns_transposed_view", [True, False], ids=["transposed_view", "input_itself"]
)
def test_forward_input_inplace_returns_a_new_tensor_when_the_output_shares_the_input_memory(
    returns_transposed_view: bool,
) -> None:
    """A block that returns its input or a view of it gets a new tensor; ``inps`` is intact."""
    cpu = torch.device("cpu")
    inps = torch.arange(5 * 4 * 4, dtype=torch.float16).reshape(5, 4, 4)
    original = inps.clone()
    block = _InputViewBlock(returns_transposed_view)
    expected = forward_input(original, block, {}, batch_size=2, device=cpu)

    out = forward_input(inps, block, {}, batch_size=2, device=cpu, inplace=True)

    assert out is not inps
    assert torch.equal(inps, original)
    assert torch.equal(out, expected)


class _SparseOutputBlock(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return (hidden_states * 2 + 1).to_sparse()


def test_forward_input_inplace_returns_a_new_tensor_when_the_block_returns_a_sparse_tensor() -> (
    None
):
    """A sparse COO output of the input's dtype and shape gets a new sparse tensor, as by
    default; ``inps`` is intact."""
    cpu = torch.device("cpu")
    inps = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(5, 4, 6)
    original = inps.clone()
    expected = forward_input(original, _SparseOutputBlock(), {}, batch_size=2, device=cpu)

    out = forward_input(inps, _SparseOutputBlock(), {}, batch_size=2, device=cpu, inplace=True)

    assert out.layout == expected.layout == torch.sparse_coo
    assert torch.equal(inps, original)
    assert torch.equal(out.to_dense(), expected.to_dense())


@pytest.mark.parametrize("batch_size", [1, 2])
def test_forward_input_inplace_returns_a_new_tensor_when_inps_samples_share_memory(
    batch_size: int,
) -> None:
    """An expanded ``inps``, whose samples share memory, is not overwritten."""
    cpu = torch.device("cpu")
    inps = torch.arange(4 * 6, dtype=torch.float16).reshape(1, 4, 6).expand(5, -1, -1)
    original = inps.clone()
    expected = forward_input(original, _AffineBlock(), {}, batch_size=batch_size, device=cpu)

    out = forward_input(inps, _AffineBlock(), {}, batch_size=batch_size, device=cpu, inplace=True)

    assert out is not inps
    assert torch.equal(inps, original)
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "in_inference_mode", [False, True], ids=["outside_inference_mode", "in_inference_mode"]
)
def test_forward_input_inplace_overwrites_an_inference_tensor_only_in_inference_mode(
    in_inference_mode: bool,
) -> None:
    """Inference tensors are overwritten in inference mode; outside it, the default path runs."""
    cpu = torch.device("cpu")
    with torch.inference_mode():
        inps = torch.arange(5 * 4 * 6, dtype=torch.float16).reshape(5, 4, 6)
        expected = forward_input(inps.clone(), _AffineBlock(), {}, batch_size=2, device=cpu)

    with torch.inference_mode(in_inference_mode):
        out = forward_input(inps, _AffineBlock(), {}, batch_size=2, device=cpu, inplace=True)

    assert (out is inps) == in_inference_mode
    assert torch.equal(out, expected)


class _RequantizingBlock(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.quantize_per_tensor(hidden_states.dequantize() * 2, 0.5, 3, torch.quint8)


def test_forward_input_inplace_returns_a_new_tensor_for_quantized_inps() -> None:
    """A quint8 ``inps`` whose block returns another scale and zero point is not overwritten,
    so the outputs keep their own quantization parameters as by default."""
    cpu = torch.device("cpu")
    values = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(5, 4, 6)
    inps = torch.quantize_per_tensor(values, 1.0, 0, torch.quint8)
    expected = forward_input(inps.clone(), _RequantizingBlock(), {}, batch_size=2, device=cpu)

    out = forward_input(inps, _RequantizingBlock(), {}, batch_size=2, device=cpu, inplace=True)

    assert out is not inps
    assert torch.equal(inps.dequantize(), values)
    assert torch.equal(out.dequantize(), expected.dequantize())


def test_forward_input_inplace_returns_a_new_tensor_when_inps_requires_grad() -> None:
    """An ``inps`` that requires grad is not overwritten, so the output does not require grad,
    as by default."""
    cpu = torch.device("cpu")
    inps = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(5, 4, 6).requires_grad_()
    original = inps.detach().clone()
    expected = forward_input(original, _AffineBlock(), {}, batch_size=2, device=cpu)

    out = forward_input(inps, _AffineBlock(), {}, batch_size=2, device=cpu, inplace=True)

    assert out is not inps
    assert not out.requires_grad
    assert torch.equal(inps.detach(), original)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_forward_input_inplace_matches_the_default_when_a_later_batch_changes_dtype(
    device: str,
) -> None:
    """Only the smaller last batch comes back as float32; the result is the default's
    float32 tensor on the CPU, also when ``inps`` is on the GPU."""
    block_device = torch.device(device)
    inps = torch.arange(5 * 4 * 6, dtype=torch.float16, device=block_device).reshape(5, 4, 6)
    block = _LastBatchChangesBlock(full_batch_size=2, changed_attribute="dtype")
    expected = forward_input(inps.clone(), block, {}, batch_size=2, device=block_device)

    out = forward_input(inps, block, {}, batch_size=2, device=block_device, inplace=True)

    assert (expected.dtype, expected.device.type) == (torch.float32, "cpu")
    assert (out.dtype, out.device) == (expected.dtype, expected.device)
    assert torch.equal(out, expected)


def test_forward_input_inplace_raises_like_the_default_when_a_later_batch_changes_shape() -> None:
    """A last batch of a broadcastable shape raises, as by default, instead of being broadcast."""
    cpu = torch.device("cpu")
    inps = torch.arange(5 * 4 * 6, dtype=torch.float16).reshape(5, 4, 6)
    block = _LastBatchChangesBlock(full_batch_size=2, changed_attribute="shape")
    with pytest.raises(RuntimeError):
        forward_input(inps.clone(), block, {}, batch_size=2, device=cpu)

    with pytest.raises(RuntimeError):
        forward_input(inps, block, {}, batch_size=2, device=cpu, inplace=True)


def test_forward_input_inplace_carries_shared_kv_like_the_default() -> None:
    """Shared key and value states reach the consumer block as on the default path."""
    cpu = torch.device("cpu")
    inps = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(5, 4, 6)
    default_kwargs = {"shared_kv_states": UserDict()}
    default_out = forward_input(
        forward_input(inps.clone(), _SharedKvProviderBlock(), default_kwargs, 2, cpu),
        _SharedKvConsumerBlock(),
        default_kwargs,
        2,
        cpu,
    )
    kwargs = {"shared_kv_states": UserDict()}

    provider_out = forward_input(
        inps, _SharedKvProviderBlock(), kwargs, batch_size=2, device=cpu, inplace=True
    )
    consumer_out = forward_input(
        provider_out, _SharedKvConsumerBlock(), kwargs, batch_size=2, device=cpu, inplace=True
    )

    assert consumer_out is inps
    assert torch.equal(consumer_out, default_out)
    stored = kwargs["shared_kv_states"]["full_attention"]
    default_stored = default_kwargs["shared_kv_states"]["full_attention"]
    assert len(stored) == len(default_stored)
    for stored_tensor, default_tensor in zip(stored, default_stored):
        assert torch.equal(stored_tensor, default_tensor)


class _BlockWithBuffer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.register_buffer("scale", torch.ones(2))


def _make_two_blocks_sharing(shared: str | None) -> nn.ModuleList:
    blocks = nn.ModuleList([_BlockWithBuffer(), _BlockWithBuffer()])
    if shared == "submodule":
        blocks[1].linear = blocks[0].linear
    elif shared == "submodule_without_tensors":
        blocks[0].lazy_offset = blocks[1].lazy_offset = LazyOffset()
    elif shared == "parameter":
        blocks[1].linear.weight = blocks[0].linear.weight
    elif shared == "buffer":
        blocks[1].scale = blocks[0].scale
    return blocks


@pytest.mark.parametrize(
    "shared", ["submodule", "submodule_without_tensors", "parameter", "buffer"]
)
def test_blocks_share_submodules_or_tensors_is_true_when_two_blocks_hold_the_same_object(
    shared: str,
) -> None:
    """A submodule, also one whose buffer is still None, a parameter or a buffer held by two
    blocks counts as shared."""
    assert blocks_share_submodules_or_tensors(_make_two_blocks_sharing(shared))


def test_blocks_share_submodules_or_tensors_is_false_for_blocks_with_their_own() -> None:
    """Two blocks of the same class, each with its own submodules and tensors, share nothing."""
    assert not blocks_share_submodules_or_tensors(_make_two_blocks_sharing(None))


_UNMOVABLE_TO_META_TENSOR_FACTORIES = {
    "quantized": lambda: torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8),
    "named": lambda: torch.ones(2, names=("channel",)),
    "strided_nested": lambda: torch.nested.nested_tensor([torch.ones(1), torch.ones(2)]),
    "mkldnn": lambda: torch.ones(2).to_mkldnn(),
}


@pytest.mark.parametrize(
    "kind, registered_as",
    [
        ("quantized", "buffer"),
        ("quantized", "parameter"),
        ("named", "parameter"),
        ("strided_nested", "parameter"),
        pytest.param(
            "mkldnn",
            "buffer",
            marks=pytest.mark.skipif(
                not torch.backends.mkldnn.is_available(), reason="PyTorch built without MKLDNN"
            ),
        ),
    ],
)
def test_block_holds_tensors_unmovable_to_meta_is_true_for_quantized_named_nested_and_mkldnn(
    kind: str, registered_as: str
) -> None:
    """A qint8 tensor from ``torch.quantize_per_tensor``, registered as a buffer or as a
    parameter, a parameter with dimension names or a nested one with the strided layout, or
    an MKLDNN buffer, beside float tensors, makes the block hold tensors that cannot be moved
    to meta."""
    block = _BlockWithBuffer()
    tensor = _UNMOVABLE_TO_META_TENSOR_FACTORIES[kind]()
    if registered_as == "buffer":
        block.register_buffer("extra", tensor)
    else:
        block.extra = nn.Parameter(tensor, requires_grad=False)

    assert block_holds_tensors_unmovable_to_meta(block)


def test_block_holds_tensors_unmovable_to_meta_is_false_for_int8_and_jagged_tensors() -> None:
    """A ``torch.int8`` buffer and a nested parameter with the jagged layout, beside float
    tensors, can be moved to meta."""
    block = _BlockWithBuffer()
    block.register_buffer("int8_scale", torch.ones(2, dtype=torch.int8))
    block.jagged_scale = nn.Parameter(
        torch.nested.nested_tensor([torch.ones(1), torch.ones(2)], layout=torch.jagged),
        requires_grad=False,
    )

    assert not block_holds_tensors_unmovable_to_meta(block)
