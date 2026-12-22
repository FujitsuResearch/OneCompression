"""Opt-in vLLM CPU backend for standard GPTQ4 checkpoints."""

import os
from types import SimpleNamespace

import torch
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.gptq import GPTQConfig, GPTQLinearMethod
from vllm.model_executor.layers.quantization.utils.gptq_utils import get_linear_quant_method

logger = init_logger(__name__)


class OneCompBLASGPTQMethod(GPTQLinearMethod):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        config = self.quant_config
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("onecompBLAS GPTQ requires tensor_parallel_size=1")
        if config.weight_bits != 4 or config.desc_act or config.group_size <= 0:
            raise ValueError(
                "onecompBLAS GPTQ requires 4 bits, positive group size and no actorder"
            )
        if config.checkpoint_format not in ("", "gptq", "gptq_v2"):
            raise ValueError(f"unsupported GPTQ checkpoint format: {config.checkpoint_format}")
        # Preserve checkpoint scales when vLLM requests BF16 activations.
        return super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            torch.float32,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer):
        from onecomp.cpu.onecompblas import OneCompBLASGPTQLinear, load_library

        source_names = ("qweight", "qzeros", "scales", "g_idx")
        if hasattr(layer, "onecompblas_gptq"):
            if any(hasattr(layer, name) for name in source_names):
                raise RuntimeError("onecompBLAS GPTQ does not support weight reloading")
            return

        path = os.environ.get("ONECOMPBLAS_TORCH_LIBRARY")
        if not path:
            raise ValueError("ONECOMPBLAS_TORCH_LIBRARY must name the PyTorch operator library")
        load_library(path)
        source = SimpleNamespace(
            in_features=layer.qweight.shape[0] * 8,
            out_features=layer.qweight.shape[1],
            wbits=self.quant_config.weight_bits,
            groupsize=self.quant_config.group_size,
            _weight_is_packed=True,
            checkpoint_format=self.quant_config.checkpoint_format or "gptq",
            qweight=layer.qweight,
            qzeros=layer.qzeros,
            scales=layer.scales,
            g_idx=layer.g_idx,
            bias=None,
        )
        layer.onecompblas_gptq = OneCompBLASGPTQLinear(source)
        for name in source_names:
            delattr(layer, name)

    def apply(self, layer, x, bias=None):
        logger.info_once("Executing GPTQ4 with the onecompBLAS CPU operator")
        if bias is not None and bias.dtype != x.dtype:
            raise ValueError("onecompBLAS GPTQ bias must have the same dtype as the input")
        return layer.onecompblas_gptq(x, bias.detach() if bias is not None else None)


class OneCompBLASGPTQConfig(GPTQConfig):
    @classmethod
    def get_name(cls):
        return "onecomp_gptq"

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @classmethod
    def from_config(cls, config):
        if config.get("rotated", False):
            raise ValueError("onecompBLAS GPTQ does not support rotated checkpoints")
        return super().from_config(config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if user_quant == cls.get_name() and hf_quant_cfg.get("quant_method") == "gptq":
            return cls.get_name()
        return None

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, FusedMoE):
            raise ValueError("onecompBLAS GPTQ does not support fused MoE layers")
        return get_linear_quant_method(self, layer, prefix, OneCompBLASGPTQMethod)


def register_vllm_plugin():
    register_quantization_config("onecomp_gptq")(OneCompBLASGPTQConfig)
