#include "onecompblas/onecompblas.h"

#include <ATen/ATen.h>
#include <torch/library.h>

#include <optional>
#include <vector>

namespace {
at::Tensor quantized_linear(const at::Tensor &x, const at::Tensor &weight,
                            int64_t format, const std::optional<at::Tensor> &scales,
                            const std::optional<at::Tensor> &zeros, int64_t group_size,
                            int64_t out_features, const std::optional<at::Tensor> &bias) {
    TORCH_CHECK(x.device().is_cpu() && x.is_contiguous() && x.dim() >= 1,
                "onecompBLAS input must be a contiguous CPU tensor");
    TORCH_CHECK(weight.device().is_cpu() && weight.is_contiguous(),
                "onecompBLAS weight must be a contiguous CPU tensor");
    TORCH_CHECK(out_features > 0 && x.size(-1) > 0 && x.size(-1) % 8 == 0,
                "onecompBLAS requires positive dimensions and K divisible by 8");
    TORCH_CHECK(!bias || (bias->device().is_cpu() && bias->is_contiguous() &&
                bias->scalar_type() == at::kFloat && bias->dim() == 1 &&
                bias->size(0) == out_features),
                "onecompBLAS bias must be contiguous float32 [out_features] on CPU");
    TORCH_CHECK(format == ONECOMPBLAS_WEIGHT_SIGN1 || format == ONECOMPBLAS_WEIGHT_GPTQ4,
                "unsupported onecompBLAS weight format");
    const int64_t k = x.size(-1);
    if (format == ONECOMPBLAS_WEIGHT_SIGN1) {
        TORCH_CHECK(weight.scalar_type() == at::kByte && weight.dim() == 2 &&
                    weight.size(0) == out_features && weight.size(1) == k / 8,
                    "SIGN1 weight must be uint8 [out_features, K/8]");
    } else {
        TORCH_CHECK(weight.scalar_type() == at::kInt && weight.dim() == 2 &&
                    weight.size(0) == k / 8 && weight.size(1) == out_features,
                    "GPTQ4 weight must be int32 [K/8, out_features]");
        TORCH_CHECK(group_size > 0 && scales && zeros, "GPTQ4 needs scales, zeros and group size");
        const int64_t groups = 1 + (k - 1) / group_size;
        TORCH_CHECK(scales->device().is_cpu() && scales->is_contiguous() &&
                    scales->scalar_type() == at::kFloat && scales->dim() == 2 &&
                    scales->size(0) == groups && scales->size(1) == out_features,
                    "GPTQ4 scales must be contiguous float32 [groups, out_features]");
        TORCH_CHECK(zeros->device().is_cpu() && zeros->is_contiguous() &&
                    zeros->scalar_type() == at::kByte && zeros->sizes() == scales->sizes(),
                    "GPTQ4 zeros must be contiguous uint8 [groups, out_features]");
    }
    onecompblasDataType_t dtype;
    switch (x.scalar_type()) {
        case at::kFloat: dtype = ONECOMPBLAS_R_32F; break;
        case at::kHalf: dtype = ONECOMPBLAS_R_16F; break;
        case at::kBFloat16: dtype = ONECOMPBLAS_R_16BF; break;
        default: TORCH_CHECK(false, "onecompBLAS supports float32, float16 and bfloat16");
    }
    TORCH_CHECK(!x.requires_grad() && (!scales || !scales->requires_grad()) &&
                (!bias || !bias->requires_grad()),
                "onecompBLAS is an inference-only operator");
    auto shape = x.sizes().vec();
    shape.back() = out_features;
    at::Tensor output = at::empty(shape, x.options());
    const auto status = onecompblasQuantizedLinearBias(
        static_cast<onecompblasQuantizedWeightType_t>(format), out_features, x.numel() / k, k,
        weight.const_data_ptr(), static_cast<uint64_t>(weight.nbytes()),
        scales ? scales->const_data_ptr<float>() : nullptr,
        zeros ? zeros->const_data_ptr<uint8_t>() : nullptr, group_size,
        scales ? static_cast<uint64_t>(scales->numel()) : 0,
        x.const_data_ptr(), output.mutable_data_ptr(), dtype,
        bias ? bias->const_data_ptr<float>() : nullptr);
    TORCH_CHECK(status == ONECOMPBLAS_SUCCESS, "onecompBLAS quantized linear failed: status ", status);
    return output;
}
}

TORCH_LIBRARY(onecompblas, m) {
    m.def("quantized_linear(Tensor x, Tensor weight, int format, Tensor? scales, "
          "Tensor? zeros, int group_size, int out_features, Tensor? bias=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(onecompblas, CPU, m) {
    m.impl("quantized_linear", quantized_linear);
}
