"""Tiny randomly initialized Llama, the stand-ins that run block-wise quantization
on it without downloads (model config and calibration inputs), and a probe of when
its first block is released.

Copyright 2025-2026 Fujitsu Ltd.
"""

from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

VOCAB_SIZE = 64


def make_tiny_llama(
    dtype: torch.dtype = torch.float32, tie_word_embeddings: bool = False
) -> LlamaForCausalLM:
    """Return a 2-layer Llama with hidden size 32 on the CPU, in eval mode.

    Args:
        dtype (torch.dtype): Dtype of the parameters.
        tie_word_embeddings (bool): Share ``lm_head.weight`` with the input embeddings.

    Returns:
        LlamaForCausalLM: The model.
    """
    config = LlamaConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=32,
        vocab_size=VOCAB_SIZE,
        tie_word_embeddings=tie_word_embeddings,
    )
    return LlamaForCausalLM(config).to(dtype).eval()


def make_random_calibration_inputs(**_kwargs: object) -> dict[str, torch.Tensor]:
    """Stand-in for ``prepare_calibration_dataset``: 4 random sequences of 8 tokens."""
    return {"input_ids": torch.randint(0, VOCAB_SIZE, (4, 8))}


def make_fake_model_config(model: torch.nn.Module) -> SimpleNamespace:
    """Stand-in for ``ModelConfig`` whose ``load_model`` returns ``model`` itself."""
    return SimpleNamespace(load_model=lambda device_map=None: model, load_tokenizer=lambda: None)


def record_first_block_on_meta_when_second_block_runs(layers: torch.nn.ModuleList) -> list[bool]:
    """Record whether the first block is on meta when the second block first runs.

    Args:
        layers (torch.nn.ModuleList): Transformer blocks, at least two.

    Returns:
        list[bool]: Empty until ``layers[1]`` first runs, then one entry that is True if
        every parameter and buffer of ``layers[0]`` was on the meta device at that moment.
    """
    first_block_on_meta: list[bool] = []

    def record_first_block_state(module: torch.nn.Module, _args: object) -> None:
        # Block-wise quantization also runs a deepcopy of each block as the full-precision
        # reference, and the copy carries this hook too.
        if module is layers[1] and not first_block_on_meta:
            first_block_on_meta.append(
                all(t.is_meta for t in [*layers[0].parameters(), *layers[0].buffers()])
            )

    layers[1].register_forward_pre_hook(record_first_block_state)
    return first_block_on_meta
