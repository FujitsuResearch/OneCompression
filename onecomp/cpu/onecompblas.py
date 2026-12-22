"""Opt-in CPU inference for packed DBF and GPTQ4 layers.

Load the separately built custom operator with :func:`load_library` before
using these modules. The converted modules own frozen copies of their weights.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_library(path: str | Path) -> None:
    """Load the onecompBLAS PyTorch custom operator shared library."""
    torch.ops.load_library(str(path))


def _copy_cpu(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise ValueError("onecompBLAS requires CPU-resident layer tensors")
    return tensor.detach().clone().contiguous()


def _check_input(x: torch.Tensor, in_features: int) -> torch.Tensor:
    if x.device.type != "cpu" or x.ndim == 0 or x.shape[-1] != in_features:
        raise ValueError("input must be a CPU tensor with the expected last dimension")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("input dtype must be float32, float16 or bfloat16")
    if x.requires_grad:
        raise ValueError("onecompBLAS supports inference only")
    return x.contiguous()


def _prepare_dbf_factors(
    bp1: torch.Tensor, bp3: torch.Tensor, in_features: int, mid: int, out_features: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if in_features <= 0 or in_features % 8 or mid <= 0 or out_features <= 0:
        raise ValueError(
            "DBF input must be a positive multiple of 8 and dimensions must be positive"
        )
    bp1, bp3 = _copy_cpu(bp1).flatten(), _copy_cpu(bp3).flatten()
    if (
        bp1.dtype != torch.uint8
        or bp3.dtype != torch.uint8
        or bp1.numel() != (mid * in_features + 7) // 8
        or bp3.numel() != (out_features * mid + 7) // 8
    ):
        raise ValueError("invalid DBF packed factor sizes or dtype")
    padded_mid = (mid + 7) // 8 * 8
    bp1 = bp1.view(mid, in_features // 8)
    if padded_mid == mid:
        return bp1, bp3.view(out_features, mid // 8), padded_mid

    source = F.pad(bp3, (0, 1))
    row_bits = torch.arange(out_features, dtype=torch.int64).unsqueeze(1) * mid
    offsets = row_bits // 8 + torch.arange(padded_mid // 8, dtype=torch.int64)
    shifts = row_bits % 8
    bp3 = ((source[offsets] << shifts) | (source[offsets + 1] >> (8 - shifts))).to(torch.uint8)
    return bp1, bp3.contiguous(), padded_mid


class OneCompBLASDBFLinear(nn.Module):
    """Frozen CPU copy of a DoubleBinaryLinear layer."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.in_features = int(layer.in_features)
        self.out_features = int(layer.out_features)
        mid = int(layer.scaling2.numel())
        if tuple(layer._bp1_shape) != (mid, self.in_features) or tuple(layer._bp3_shape) != (
            self.out_features,
            mid,
        ):
            raise ValueError("invalid DBF factor shapes")
        bp1, bp3, padded_mid = _prepare_dbf_factors(
            layer.bp1, layer.bp3, self.in_features, mid, self.out_features
        )
        self.register_buffer("bp1", bp1)
        self.register_buffer("bp3", bp3)
        self.mid_padding = padded_mid - mid
        self.register_buffer("scaling0", _copy_cpu(layer.scaling0))
        self.register_buffer("scaling2", _copy_cpu(layer.scaling2))
        self.register_buffer("scaling4", _copy_cpu(layer.scaling4))
        self.register_buffer("bias", _copy_cpu(layer.bias) if layer.bias is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _check_input(x, self.in_features)
        x = (x * self.scaling0.to(x.dtype)).contiguous()
        x = torch.ops.onecompblas.quantized_linear(
            x, self.bp1, 0, None, None, 0, self.bp1.shape[0]
        )
        x = (x * self.scaling2.to(x.dtype)).contiguous()
        if self.mid_padding:
            x = F.pad(x, (0, self.mid_padding))
        x = torch.ops.onecompblas.quantized_linear(
            x, self.bp3, 0, None, None, 0, self.out_features
        )
        x = x * self.scaling4.to(x.dtype)
        if self.bias is not None:
            x = x + self.bias.to(x.dtype)
        return x


class OneCompBLASGPTQLinear(nn.Module):
    """Frozen CPU copy of a packed, non-actorder GPTQ4 layer."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.in_features = int(layer.in_features)
        self.out_features = int(layer.out_features)
        if (
            int(layer.wbits) != 4
            or not layer._weight_is_packed
            or self.in_features <= 0
            or self.in_features % 8
            or self.out_features <= 0
            or self.out_features % 8
        ):
            raise ValueError("GPTQ requires packed 4-bit weights and dimensions divisible by 8")
        self.group_size = self.in_features if layer.groupsize == -1 else int(layer.groupsize)
        if self.group_size <= 0:
            raise ValueError("GPTQ group size must be positive or -1")
        groups = (self.in_features + self.group_size - 1) // self.group_size
        g_idx = _copy_cpu(layer.g_idx)
        expected = torch.arange(self.in_features, dtype=g_idx.dtype) // self.group_size
        if not torch.equal(g_idx, expected):
            raise ValueError("GPTQ actorder / nonstandard group indices are not yet supported")
        weight = _copy_cpu(layer.qweight)
        scales = _copy_cpu(layer.scales).to(torch.float32)
        qzeros = _copy_cpu(layer.qzeros)
        if (
            weight.dtype != torch.int32
            or tuple(weight.shape) != (self.in_features // 8, self.out_features)
            or tuple(scales.shape) != (groups, self.out_features)
            or qzeros.dtype != torch.int32
            or tuple(qzeros.shape) != (groups, self.out_features // 8)
        ):
            raise ValueError("invalid GPTQ4 packed weight or parameter shapes")
        indices = torch.arange(self.out_features)
        zeros = (qzeros[:, indices // 8] >> (4 * (indices % 8))) & 15
        checkpoint_format = getattr(layer, "checkpoint_format", "gptq")
        if checkpoint_format == "gptq":
            zeros = (zeros + 1) & 15
        elif checkpoint_format != "gptq_v2":
            raise ValueError(f"unsupported GPTQ checkpoint format: {checkpoint_format}")
        self.register_buffer("weight", weight)
        self.register_buffer("scales", scales.contiguous())
        self.register_buffer("zeros", zeros.to(torch.uint8).contiguous())
        self.register_buffer("bias", _copy_cpu(layer.bias) if layer.bias is not None else None)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        x = _check_input(x, self.in_features)
        if bias is not None and self.bias is not None:
            raise ValueError("cannot supply bias when the GPTQ layer already has one")
        bias = self.bias if bias is None else bias
        if bias is not None:
            if bias.device.type != "cpu" or bias.requires_grad:
                raise ValueError("onecompBLAS bias must be a CPU tensor without gradients")
            bias = bias.to(x.dtype).to(torch.float32).contiguous()
        y = torch.ops.onecompblas.quantized_linear(
            x,
            self.weight,
            1,
            self.scales.to(torch.float32),
            self.zeros,
            self.group_size,
            self.out_features,
            bias,
        )
        return y


def convert_model(model: nn.Module) -> nn.Module:
    """Replace supported OneComp linear layers in a CPU model in place."""
    from onecomp.quantizer.dbf.dbf_layer import DoubleBinaryLinear
    from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

    layer_types = (DoubleBinaryLinear, GPTQLinear)
    if isinstance(model, layer_types):
        raise ValueError("convert_model expects a model containing quantized layers, not a layer")
    layers = [
        (name, layer)
        for name, layer in model.named_modules(remove_duplicate=False)
        if isinstance(layer, layer_types)
    ]
    if not layers:
        raise ValueError("model contains no supported OneComp DBF or GPTQ layers")

    for name, layer in layers:
        if (
            layer._forward_pre_hooks
            or layer._forward_hooks
            or layer._backward_pre_hooks
            or layer._backward_hooks
            or layer._state_dict_pre_hooks
            or layer._state_dict_hooks
            or layer._load_state_dict_pre_hooks
            or layer._load_state_dict_post_hooks
        ):
            raise ValueError(f"cannot convert {name}: layer hooks would be lost")

    replacements = {}
    for name, layer in layers:
        if id(layer) not in replacements:
            if isinstance(layer, DoubleBinaryLinear):
                replacement = OneCompBLASDBFLinear(layer)
            else:
                replacement = OneCompBLASGPTQLinear(layer)
            replacement.train(layer.training)
            replacements[id(layer)] = replacement
    for name, layer in layers:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        parent._modules[child_name] = replacements[id(layer)]
    return model
