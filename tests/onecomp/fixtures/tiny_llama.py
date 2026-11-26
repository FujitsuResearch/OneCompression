"""Tiny randomly initialized Llama and the stand-ins that run block-wise
quantization on it without downloads (model config and calibration inputs).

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
