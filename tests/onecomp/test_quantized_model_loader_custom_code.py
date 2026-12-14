"""Regression tests for loading saved models with custom auto_map classes."""

from unittest.mock import patch

import pytest
import torch

from onecomp.quantized_model_loader import QuantizedModelLoader


@pytest.fixture
def custom_checkpoint(tmp_path):
    (tmp_path / "modeling_tiny.py").write_text(
        "from torch import nn\n"
        "from transformers import PretrainedConfig, PreTrainedModel\n"
        "class TinyConfig(PretrainedConfig):\n"
        "    model_type = 'onecomp_custom_test'\n"
        "    def __init__(self, hidden_size=4, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.hidden_size = hidden_size\n"
        "class TinyLM(PreTrainedModel):\n"
        "    config_class = TinyConfig\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.proj = nn.Linear(config.hidden_size, config.hidden_size)\n"
        "        self.post_init()\n"
    )
    config = {
        "model_type": "onecomp_custom_test",
        "hidden_size": 8,
        "dtype": "bfloat16",
        "auto_map": {
            "AutoConfig": "modeling_tiny.TinyConfig",
            "AutoModelForCausalLM": "modeling_tiny.TinyLM",
        },
        "quantization_config": {"quant_method": "mixed_gptq"},
    }
    return str(tmp_path), config


@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_build_custom_model_from_local_code(custom_checkpoint, dtype):
    directory, config = custom_checkpoint
    model = QuantizedModelLoader._build_empty_model_from_config(
        config,
        dtype,
        save_directory=directory,
        trust_remote_code=True,
        local_files_only=True,
    )

    assert type(model).__name__ == "TinyLM"
    assert model.proj.weight.shape == (8, 8)
    assert model.proj.weight.dtype == (dtype if dtype is not None else torch.bfloat16)
    assert model.config.name_or_path == directory
    assert not hasattr(model.config, "quantization_config")
    assert config["quantization_config"] == {"quant_method": "mixed_gptq"}


def test_custom_model_requires_trust_before_import(custom_checkpoint):
    directory, config = custom_checkpoint
    with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module") as resolve:
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            QuantizedModelLoader._build_empty_model_from_config(
                config, save_directory=directory, trust_remote_code=False
            )
    resolve.assert_not_called()


def test_custom_model_respects_local_files_only(custom_checkpoint):
    directory, config = custom_checkpoint
    config["auto_map"]["AutoModelForCausalLM"] = "missing.TinyLM"
    with pytest.raises(OSError, match="missing.py"):
        QuantizedModelLoader._build_empty_model_from_config(
            config,
            save_directory=directory,
            trust_remote_code=True,
            local_files_only=True,
        )


def test_unknown_model_without_auto_map_still_fails():
    with pytest.raises(ValueError, match="not in CONFIG_MAPPING"):
        QuantizedModelLoader._build_empty_model_from_config({"model_type": "unknown_test"})
