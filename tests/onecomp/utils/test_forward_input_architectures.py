"""Tests that ``forward_input(inplace=True)`` matches the default path on supported architectures.

Copyright 2025-2026 Fujitsu Ltd.
"""

import copy
import os
from collections.abc import Iterator
from typing import Any

import pytest
import torch
import transformers

from onecomp.utils.blockwise import forward_input, get_blocks_and_inputs, move_kwargs_to_device

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

VOCAB_SIZE = 1024
TINY_TEXT_CONFIG = dict(
    vocab_size=VOCAB_SIZE,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
)
SHARED_KV_STATES_KEY = "shared_kv_states"
ARCHITECTURES = [
    "llama",
    "qwen3",
    "qwen3_moe",
    "gemma2",
    "gemma3_text",
    "gemma3_vlm",
    "gemma4_dense",
    "gemma4_moe",
    "gemma4_e_like",
    "gpt_oss",
    "qwen3_5_dense",
    "qwen3_5_moe",
]
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    ),
]


def _make_gemma4_config(architecture: str) -> transformers.Gemma4Config:
    is_moe = architecture == "gemma4_moe"
    is_e_like = architecture == "gemma4_e_like"
    num_layers = 4 if is_e_like else 2
    text_config = transformers.Gemma4TextConfig(
        **{**TINY_TEXT_CONFIG, "num_hidden_layers": num_layers},
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"] * (num_layers // 2),
        global_head_dim=32,
        num_global_key_value_heads=1,
        attention_k_eq_v=not is_e_like,
        num_kv_shared_layers=2 if is_e_like else 0,
        hidden_size_per_layer_input=16 if is_e_like else 0,
        vocab_size_per_layer_input=VOCAB_SIZE,
        enable_moe_block=is_moe,
        num_experts=4 if is_moe else None,
        top_k_experts=2 if is_moe else None,
        moe_intermediate_size=64 if is_moe else None,
        final_logit_softcapping=30.0,
    )
    vision_config = transformers.Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        patch_size=8,
        pooling_kernel_size=2,
        position_embedding_size=64,
    )
    return transformers.Gemma4Config(
        text_config=text_config.to_dict(),
        vision_config=vision_config.to_dict(),
        audio_config=None,
        boi_token_id=VOCAB_SIZE - 8,
        eoi_token_id=VOCAB_SIZE - 7,
        image_token_id=VOCAB_SIZE - 6,
        video_token_id=VOCAB_SIZE - 5,
        boa_token_id=VOCAB_SIZE - 4,
        eoa_token_index=VOCAB_SIZE - 3,
        audio_token_id=VOCAB_SIZE - 2,
        tie_word_embeddings=True,
    )


def _make_qwen3_5_config(architecture: str) -> transformers.PreTrainedConfig:
    text_kwargs = dict(
        **TINY_TEXT_CONFIG,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        tie_word_embeddings=False,
    )
    vision_kwargs = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        patch_size=8,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
    )
    token_ids = dict(
        image_token_id=VOCAB_SIZE - 4,
        video_token_id=VOCAB_SIZE - 3,
        vision_start_token_id=VOCAB_SIZE - 2,
        vision_end_token_id=VOCAB_SIZE - 1,
    )
    if architecture == "qwen3_5_moe":
        text_config = transformers.Qwen3_5MoeTextConfig(
            **text_kwargs,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        return transformers.Qwen3_5MoeConfig(
            text_config=text_config.to_dict(),
            vision_config=transformers.Qwen3_5MoeVisionConfig(**vision_kwargs).to_dict(),
            tie_word_embeddings=False,
            **token_ids,
        )
    return transformers.Qwen3_5Config(
        text_config=transformers.Qwen3_5TextConfig(**text_kwargs).to_dict(),
        vision_config=transformers.Qwen3_5VisionConfig(**vision_kwargs).to_dict(),
        tie_word_embeddings=False,
        **token_ids,
    )


def _make_tiny_model(architecture: str) -> transformers.PreTrainedModel:
    if architecture.startswith("gemma4"):
        config = _make_gemma4_config(architecture)
    elif architecture.startswith("qwen3_5"):
        config = _make_qwen3_5_config(architecture)
    elif architecture == "gemma3_vlm":
        text_config = transformers.Gemma3TextConfig(
            **TINY_TEXT_CONFIG, query_pre_attn_scalar=16, sliding_window=16
        )
        vision_config = transformers.SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=32,
            patch_size=8,
        )
        config = transformers.Gemma3Config(
            text_config=text_config.to_dict(),
            vision_config=vision_config.to_dict(),
            mm_tokens_per_image=4,
            boi_token_id=VOCAB_SIZE - 4,
            eoi_token_id=VOCAB_SIZE - 3,
            image_token_index=VOCAB_SIZE - 2,
        )
    else:
        config = {
            "llama": lambda: transformers.LlamaConfig(
                **TINY_TEXT_CONFIG, tie_word_embeddings=False
            ),
            "qwen3": lambda: transformers.Qwen3Config(**TINY_TEXT_CONFIG),
            "qwen3_moe": lambda: transformers.Qwen3MoeConfig(
                **TINY_TEXT_CONFIG, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64
            ),
            "gemma2": lambda: transformers.Gemma2Config(
                **TINY_TEXT_CONFIG, query_pre_attn_scalar=16, sliding_window=16
            ),
            "gemma3_text": lambda: transformers.Gemma3TextConfig(
                **TINY_TEXT_CONFIG, query_pre_attn_scalar=16, sliding_window=16
            ),
            "gpt_oss": lambda: transformers.GptOssConfig(
                **{**TINY_TEXT_CONFIG, "intermediate_size": 64},
                num_local_experts=4,
                num_experts_per_tok=2,
                sliding_window=16,
                layer_types=["sliding_attention", "full_attention"],
            ),
        }[architecture]()
    model_class = (
        transformers.AutoModelForImageTextToText
        if architecture.startswith("qwen3_5")
        else transformers.AutoModelForCausalLM
    )
    return model_class.from_config(config, dtype=torch.bfloat16).eval()


def _collect_shared_kv_tensors(kwargs: dict[str, Any]) -> dict[str, tuple[torch.Tensor, ...]]:
    shared_kv_states = kwargs.get(SHARED_KV_STATES_KEY) or {}
    return {
        key: value if isinstance(value, tuple) else (value,)
        for key, value in shared_kv_states.items()
    }


def _assert_same_tensor(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
    assert torch.equal(actual.cpu(), expected.cpu())


@pytest.fixture
def use_deterministic_algorithms() -> Iterator[None]:
    # torch.equal on CUDA needs both paths to run the same kernels bit for bit, and the MoE
    # layers accumulate with index_add_, which is nondeterministic by default.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.usefixtures("use_deterministic_algorithms")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_forward_input_inplace_matches_the_default_for_every_block(
    architecture: str, device: str
) -> None:
    """Every block of a small model of each supported architecture gives the same
    outputs and shared key and value states on both paths, without switching to a new tensor."""
    torch.manual_seed(0)
    model = _make_tiny_model(architecture)
    # Text tokens only: the configs put the special tokens of the multimodal models at the
    # end of the vocabulary, from VOCAB_SIZE - 8 on.
    input_ids = torch.randint(0, VOCAB_SIZE - 8, (5, 24))
    model_inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    blocks, inps, kwargs = get_blocks_and_inputs(model, model_inputs, batch_size=2)
    block_device = torch.device(device)
    kwargs = move_kwargs_to_device(kwargs, block_device)

    for block in blocks:
        # Each path gets its own copy of the block and the keyword arguments: a forward may
        # update module state, and forward_input stores the shared key and value states in
        # the keyword arguments.
        default_kwargs, inplace_kwargs = copy.deepcopy(kwargs), copy.deepcopy(kwargs)
        default_out = forward_input(
            inps.clone(), copy.deepcopy(block).to(block_device), default_kwargs, 2, block_device
        )
        inplace_inps = inps.clone()
        inplace_out = forward_input(
            inplace_inps,
            copy.deepcopy(block).to(block_device),
            inplace_kwargs,
            2,
            block_device,
            inplace=True,
        )

        # A switch to the default path inside forward_input would make the comparison vacuous.
        assert inplace_out is inplace_inps
        _assert_same_tensor(inplace_out, default_out)
        default_kv = _collect_shared_kv_tensors(default_kwargs)
        inplace_kv = _collect_shared_kv_tensors(inplace_kwargs)
        assert inplace_kv.keys() == default_kv.keys()
        for key, default_tensors in default_kv.items():
            assert len(inplace_kv[key]) == len(default_tensors)
            for inplace_tensor, default_tensor in zip(inplace_kv[key], default_tensors):
                _assert_same_tensor(inplace_tensor, default_tensor)
        inps, kwargs = default_out, default_kwargs
