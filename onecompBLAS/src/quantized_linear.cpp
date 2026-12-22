#include "onecompblas/onecompblas.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <omp.h>

#if defined(ONECOMPBLAS_USE_X86) || (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2))
#include "kernels.hpp"
#endif
#if defined(ONECOMPBLAS_USE_X86)
#include "GemmCore/fp16_fp32_x86.hpp"
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
#include "BCopy/fp16_fp32_sve2_pack.hpp"
#include "GemmCore/fp16_fp32_sve2.hpp"
#endif

namespace {
using Index = int64_t;
constexpr Index block_m = ONECOMPBLAS_BLOCK_M;
constexpr Index block_k = ONECOMPBLAS_BLOCK_K;
// Reuse each expanded weight tile across multiple microkernel column blocks.
constexpr Index block_n = 128;

struct Workspace {
    std::vector<float> a, c;
#ifdef ONECOMPBLAS_USE_X86
    std::vector<float> b;
#ifdef ONECOMPBLAS_AVX512_BF16
    std::vector<uint32_t> bf16_pairs;
#endif
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
    std::vector<_Float16> half_a, half_b;
    std::vector<float> bf_a, bf_b;
#endif
};

float weight_value(onecompblasQuantizedWeightType_t format, const uint8_t *weight,
                   const float *scales, const uint8_t *zeros, Index group_size,
                   Index m, Index k, Index row, Index p) {
    if (format == ONECOMPBLAS_WEIGHT_SIGN1) {
        const uint8_t byte = weight[row * (k / 8) + p / 8];
        return (byte & (0x80u >> (p % 8))) ? 1.0f : -1.0f;
    }
    uint32_t word;
    std::memcpy(&word, weight + (p / 8 * m + row) * sizeof(word), sizeof(word));
    const unsigned q = (word >> (4 * (p % 8))) & 15u;
    const Index parameter = (p / group_size) * m + row;
    return scales[parameter] * (static_cast<float>(q) - zeros[parameter]);
}

#if defined(ONECOMPBLAS_USE_X86) || (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2))
uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

template<typename Input>
Input convert_weight(float value) {
    if constexpr (std::is_same_v<Input, uint16_t>) return float_to_bf16(value);
    else return static_cast<Input>(value);
}
#endif

#if defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
template<int Pair, typename Input>
inline void store_sign_pair(svbool_t active32, svbool_t active16, svuint32_t inverse,
                            Input *dest) {
    constexpr uint32_t one = std::is_same_v<Input, uint16_t> ? 0x3f803f80u : 0x3c003c00u;
    const auto first = svand_n_u32_x(active32, svlsl_n_u32_x(active32, inverse, 8 + 2 * Pair),
                                    0x00008000u);
    const auto second = svand_n_u32_x(active32, svlsl_n_u32_x(active32, inverse, 25 + 2 * Pair),
                                     0x80000000u);
    const auto values = svorr_n_u32_x(active32, svorr_u32_x(active32, first, second), one);
    svst1_u16(active16, reinterpret_cast<uint16_t *>(dest), svreinterpret_u16_u32(values));
}

template<typename Input>
void pack_sign_tile(const uint8_t *weight, Index k, Index row, Index mc,
                    Index inner, Index kc, Input *packed) {
    const Index lanes = svcntw();
    const Index panel_rows = 4 * lanes;
    const Index stride = k / 8;
    const auto offsets = svindex_u32(0, static_cast<uint32_t>(stride));
    for (Index r = 0; r < mc; r += panel_rows) {
        const Index height = std::min(panel_rows, mc - r);
        Input *panel = packed + r * kc;
        for (Index p = 0; p < kc; p += 8) {
            for (Index i = 0; i < height; i += lanes) {
                const Index count = std::min(lanes, height - i);
                const auto active32 = svwhilelt_b32(uint64_t{0}, static_cast<uint64_t>(count));
                const auto active16 = svwhilelt_b16(uint64_t{0}, static_cast<uint64_t>(2 * count));
                const uint8_t *source = weight + (row + r + i) * stride + (inner + p) / 8;
                const auto bits = svld1ub_gather_u32offset_u32(active32, source, offsets);
                const auto inverse = svnot_u32_x(active32, bits);
                store_sign_pair<0>(active32, active16, inverse, panel + p * height + 2 * i);
                store_sign_pair<1>(active32, active16, inverse, panel + (p + 2) * height + 2 * i);
                store_sign_pair<2>(active32, active16, inverse, panel + (p + 4) * height + 2 * i);
                store_sign_pair<3>(active32, active16, inverse, panel + (p + 6) * height + 2 * i);
            }
        }
    }
}

template<typename Input>
void low16_tile(onecompblasQuantizedWeightType_t format, const uint8_t *weight,
                const float *scales, const uint8_t *zeros, Index group_size,
                Index m, Index k, Index row, Index mc, Index col, Index nc,
                const Input *x, Input *y, const float *bias, Workspace &ws) {
    std::fill_n(ws.c.data(), mc * nc, 0.0f);
    const Index panel_rows = 4 * svcntw();
    for (Index inner = 0; inner < k; inner += block_k) {
        const Index kc = std::min(block_k, k - inner);
        const Index padded_k = kc + (kc & 1);
        Input *packed_a;
        Input *packed_b;
        if constexpr (std::is_same_v<Input, uint16_t>) {
            packed_a = reinterpret_cast<Input *>(ws.bf_a.data());
            packed_b = reinterpret_cast<Input *>(ws.bf_b.data());
        } else {
            packed_a = ws.half_a.data();
            packed_b = ws.half_b.data();
        }
        const bool vector_sign = format == ONECOMPBLAS_WEIGHT_SIGN1 && inner % 8 == 0 &&
            kc % 8 == 0 && static_cast<uint64_t>(k / 8) <=
                std::numeric_limits<uint32_t>::max() / (svcntw() - 1)
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
            && false
#endif
            ;
        if (vector_sign) {
            pack_sign_tile(weight, k, row, mc, inner, kc, packed_a);
        } else for (Index r = 0; r < mc; r += panel_rows) {
            const Index height = std::min(panel_rows, mc - r);
            Input *panel = packed_a + r * padded_k;
            for (Index p = 0; p < kc; p += 2) {
                for (Index i = 0; i < height; ++i) {
                    panel[p * height + 2 * i] = convert_weight<Input>(weight_value(
                        format, weight, scales, zeros, group_size, m, k, row + r + i, inner + p));
                    panel[p * height + 2 * i + 1] = p + 1 < kc
                        ? convert_weight<Input>(weight_value(format, weight, scales, zeros,
                            group_size, m, k, row + r + i, inner + p + 1))
                        : Input{0};
                }
            }
        }
        onecompblas::fp16_fp32_pack_b(kc, nc, ONECOMPBLAS_OP_N,
                                       x + col * k + inner, k, packed_b);
#if defined(ONECOMPBLAS_BF16_INLINE_ASM) && defined(__ARM_FEATURE_SVE_BF16)
        if constexpr (std::is_same_v<Input, uint16_t>) {
            onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, float, Input, float>(
                mc, nc, kc / 2, 1.0f, ws.bf_a.data(), ws.bf_b.data(), kc / 2, ws.c.data(), mc);
        } else
#endif
        {
            onecompblas::fp16_fp32_kernel(mc, nc, kc, 1.0f, packed_a, packed_b, ws.c.data(), mc);
        }
    }
    for (Index j = 0; j < nc; ++j)
        for (Index i = 0; i < mc; ++i)
            y[(col + j) * m + row + i] = convert_weight<Input>(
                bias ? ws.c[j * mc + i] + bias[row + i] : ws.c[j * mc + i]);
}
#endif

#ifdef ONECOMPBLAS_AVX512_BF16
uint32_t bf16_pair(const uint16_t *x) {
    uint32_t bits;
    std::memcpy(&bits, x, sizeof(bits));
    return bits;
}

template<int Columns>
void bf16_panel(Index height, Index kc, Index count, Index k, const uint32_t *packed,
                 const uint16_t *x, Index ldc, float *c) {
    const auto mask = static_cast<__mmask16>((1u << height) - 1);
    for (Index j = 0; j < count; j += Columns) {
        const uint16_t *b = x + j * k;
        float *out = c + j * ldc;
        __m512 sum[Columns];
        for (int col = 0; col < Columns; ++col)
            sum[col] = _mm512_maskz_loadu_ps(mask, out + col * ldc);
        for (Index p = 0; p < kc; p += 2) {
            const auto a = (__m512bh)_mm512_maskz_loadu_epi32(mask, packed + (p / 2) * height);
            for (int col = 0; col < Columns; ++col) {
                const auto pair = (__m512bh)_mm512_set1_epi32(bf16_pair(b + col * k + p));
                sum[col] = _mm512_dpbf16_ps(sum[col], a, pair);
            }
        }
        for (int col = 0; col < Columns; ++col)
            _mm512_mask_storeu_ps(out + col * ldc, mask, sum[col]);
    }
}

void x86_bf16_tile(onecompblasQuantizedWeightType_t format, const uint8_t *weight,
                   const float *scales, const uint8_t *zeros, Index group_size,
                   Index m, Index k, Index row, Index mc, Index col, Index nc,
                   const uint16_t *x, uint16_t *y, const float *bias, Workspace &ws) {
    constexpr Index lanes = 16;
    const Index stride = k / 8;
    std::fill_n(ws.c.data(), mc * nc, 0.0f);
    // Both K and the configured K block are even, so each tile contains whole pairs.
    for (Index inner = 0; inner < k; inner += block_k) {
        const Index kc = std::min(block_k, k - inner);
        for (Index r = 0; r < mc; r += lanes) {
            const Index height = std::min(lanes, mc - r);
            auto *packed = ws.bf16_pairs.data();
            for (Index p = 0; p < kc; p += 2) {
                const Index bit = inner + p;
                uint32_t *dest = packed + (p / 2) * height;
                if (format == ONECOMPBLAS_WEIGHT_SIGN1) {
                    const unsigned shift = 6 - bit % 8;
                    const uint8_t *src = weight + (row + r) * stride + bit / 8;
                    for (Index i = 0; i < height; ++i) {
                        const uint32_t signs = ((src[i * stride] >> shift) & 3u) ^ 3u;
                        dest[i] = 0x3f803f80u | ((signs & 2u) << 14) | ((signs & 1u) << 31);
                    }
                } else {
                    for (Index i = 0; i < height; ++i) {
                        const auto lo = float_to_bf16(weight_value(format, weight, scales, zeros,
                            group_size, m, k, row + r + i, bit));
                        const auto hi = float_to_bf16(weight_value(format, weight, scales, zeros,
                            group_size, m, k, row + r + i, bit + 1));
                        dest[i] = lo | (static_cast<uint32_t>(hi) << 16);
                    }
                }
            }
            const Index full = nc - nc % 4;
            const uint16_t *b = x + col * k + inner;
            float *c = ws.c.data() + r;
            bf16_panel<4>(height, kc, full, k, packed, b, mc, c);
            if (full < nc)
                bf16_panel<1>(height, kc, nc - full, k, packed, b + full * k, mc, c + full * mc);
        }
    }
    for (Index j = 0; j < nc; ++j)
        for (Index i = 0; i < mc; ++i)
            y[(col + j) * m + row + i] = float_to_bf16(
                bias ? ws.c[j * mc + i] + bias[row + i] : ws.c[j * mc + i]);
}
#endif

#ifdef ONECOMPBLAS_USE_X86
template<typename Input>
void x86_low16_tile(onecompblasQuantizedWeightType_t format, const uint8_t *weight,
                    const float *scales, const uint8_t *zeros, Index group_size,
                    Index m, Index k, Index row, Index mc, Index col, Index nc,
                    const Input *x, Input *y, const float *bias, Workspace &ws) {
    using namespace onecompBLAS::cpu::utils;
    const Index panel_rows = COMPUTE_SIMDROW_NUM_IN_GEMM *
        onecompblasGemmBatchedEx_SIMDLENGTH<Index, float>();
    const Index stride = k / 8;
    std::fill_n(ws.c.data(), mc * nc, 0.0f);
    for (Index inner = 0; inner < k; inner += block_k) {
        const Index kc = std::min(block_k, k - inner);
        for (Index r = 0; r < mc; r += panel_rows) {
            const Index height = std::min(panel_rows, mc - r);
            float *panel = ws.a.data() + r * kc;
            for (Index p = 0; p < kc; ++p) {
                const Index bit = inner + p;
                float *dest = panel + p * height;
                if (format == ONECOMPBLAS_WEIGHT_SIGN1) {
                    const unsigned mask = 0x80u >> (bit % 8);
                    const uint8_t *src = weight + (row + r) * stride + bit / 8;
                    for (Index i = 0; i < height; ++i)
                        dest[i] = (src[i * stride] & mask) ? 1.0f : -1.0f;
                } else {
                    for (Index i = 0; i < height; ++i)
                        dest[i] = onecompblas::low16_to_float(convert_weight<Input>(weight_value(
                            format, weight, scales, zeros, group_size, m, k, row + r + i, bit)));
                }
            }
        }
        onecompblas::x86_low16_pack_b(kc, nc, ONECOMPBLAS_OP_N,
                                     x + col * k + inner, k, ws.b.data());
        onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, float, float, float>(
            mc, nc, kc, 1.0f, ws.a.data(), ws.b.data(), kc, ws.c.data(), mc);
    }
    for (Index j = 0; j < nc; ++j)
        for (Index i = 0; i < mc; ++i)
            y[(col + j) * m + row + i] = convert_weight<Input>(
                bias ? ws.c[j * mc + i] + bias[row + i] : ws.c[j * mc + i]);
}
#endif

void float_tile(onecompblasQuantizedWeightType_t format, const uint8_t *weight,
                const float *scales, const uint8_t *zeros, Index group_size,
                Index m, Index k, Index row, Index mc, Index col, Index nc,
                const float *x, float *y, const float *bias, Workspace &ws) {
    std::fill_n(ws.c.data(), mc * nc, 0.0f);
    for (Index inner = 0; inner < k; inner += block_k) {
        const Index kc = std::min(block_k, k - inner);
        for (Index p = 0; p < kc; ++p)
            for (Index i = 0; i < mc; ++i)
                ws.a[p * mc + i] = weight_value(
                    format, weight, scales, zeros, group_size, m, k, row + i, inner + p);
        for (Index j = 0; j < nc; ++j)
            for (Index p = 0; p < kc; ++p)
                for (Index i = 0; i < mc; ++i)
                    ws.c[j * mc + i] += ws.a[p * mc + i] * x[(col + j) * k + inner + p];
    }
    for (Index j = 0; j < nc; ++j)
        for (Index i = 0; i < mc; ++i)
            y[(col + j) * m + row + i] =
                bias ? ws.c[j * mc + i] + bias[row + i] : ws.c[j * mc + i];
}
}

extern "C" onecompblasStatus_t onecompblasQuantizedLinearBias(
    onecompblasQuantizedWeightType_t format, Index m, Index tokens, Index k,
    const void *weight, uint64_t weight_bytes,
    const float *scales, const uint8_t *zeros, Index group_size,
    uint64_t parameter_count, const void *x, void *y, onecompblasDataType_t type,
    const float *bias) {
    if ((format != ONECOMPBLAS_WEIGHT_SIGN1 && format != ONECOMPBLAS_WEIGHT_GPTQ4) ||
        m <= 0 || tokens < 0 || k <= 0 || k % 8 != 0)
        return ONECOMPBLAS_INVALID_VALUE;
    if (type != ONECOMPBLAS_R_32F
#if defined(ONECOMPBLAS_USE_X86)
        && type != ONECOMPBLAS_R_16F && type != ONECOMPBLAS_R_16BF
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
        && type != ONECOMPBLAS_R_16F
#if defined(__ARM_FEATURE_SVE_BF16)
        && type != ONECOMPBLAS_R_16BF
#endif
#endif
        ) return ONECOMPBLAS_NOT_SUPPORTED;

    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<Index>::max());
    const uint64_t um = static_cast<uint64_t>(m), uk = static_cast<uint64_t>(k);
    const uint64_t utokens = static_cast<uint64_t>(tokens);
    if (um > limit / uk || (utokens && (um > limit / utokens || uk > limit / utokens)))
        return ONECOMPBLAS_INVALID_VALUE;
    const uint64_t required = um * (uk / 8) *
        (format == ONECOMPBLAS_WEIGHT_GPTQ4 ? sizeof(uint32_t) : 1);
    if (weight_bytes < required) return ONECOMPBLAS_INVALID_VALUE;
    if (format == ONECOMPBLAS_WEIGHT_GPTQ4) {
        if (group_size <= 0) return ONECOMPBLAS_INVALID_VALUE;
        const uint64_t groups = 1 + (uk - 1) / static_cast<uint64_t>(group_size);
        if (groups > limit / um || parameter_count < groups * um || !scales || !zeros)
            return ONECOMPBLAS_INVALID_VALUE;
    }
    if (!tokens) return ONECOMPBLAS_SUCCESS;
    if (!weight || !x || !y) return ONECOMPBLAS_INVALID_VALUE;

    const Index col_tiles = 1 + (tokens - 1) / block_n;
    const int max_workers = omp_in_parallel() ? 1 : omp_get_max_threads();
    const Index row_tiles = std::min<Index>(m, std::max(
        1 + (m - 1) / block_m, 1 + (max_workers - 1) / col_tiles));
    if (row_tiles > std::numeric_limits<Index>::max() / col_tiles)
        return ONECOMPBLAS_INVALID_VALUE;
    const Index jobs = row_tiles * col_tiles;
    const int workers = static_cast<int>(std::min<Index>(jobs, max_workers));
    try {
        std::vector<Workspace> workspaces(workers);
        const Index mc = 1 + (m - 1) / row_tiles, nc = std::min(tokens, block_n);
        const Index kc = std::min(k, block_k);
        for (auto &ws : workspaces) {
            ws.c.resize(static_cast<size_t>(mc * nc));
            if (type == ONECOMPBLAS_R_32F)
                ws.a.resize(static_cast<size_t>(mc * kc));
#if defined(ONECOMPBLAS_USE_X86)
#ifdef ONECOMPBLAS_AVX512_BF16
            else if (type == ONECOMPBLAS_R_16BF) {
                ws.bf16_pairs.resize(static_cast<size_t>(std::min<Index>(mc, 16) * (kc / 2)));
            }
#endif
            else {
                ws.a.resize(static_cast<size_t>(mc * kc));
                ws.b.resize(static_cast<size_t>(nc * kc));
            }
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
            else if (type == ONECOMPBLAS_R_16F) {
                ws.half_a.resize(static_cast<size_t>(mc * (kc + (kc & 1))));
                ws.half_b.resize(static_cast<size_t>(nc * (kc + (kc & 1))));
            } else {
                ws.bf_a.resize(static_cast<size_t>(mc * (kc + (kc & 1)) / 2));
                ws.bf_b.resize(static_cast<size_t>(nc * (kc + (kc & 1)) / 2));
            }
#endif
        }
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) if(workers > 1)
        for (Index job = 0; job < jobs; ++job) {
            const Index row_tile = job % row_tiles;
            const Index row = row_tile * (m / row_tiles) + std::min(row_tile, m % row_tiles);
            const Index col = (job / row_tiles) * block_n;
            const Index rows = m / row_tiles + (row_tile < m % row_tiles);
            const Index cols = std::min(block_n, tokens - col);
            auto &ws = workspaces[omp_get_thread_num()];
            if (type == ONECOMPBLAS_R_32F) {
                float_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const float *>(x), static_cast<float *>(y), bias, ws);
            }
#if defined(ONECOMPBLAS_USE_X86)
            else if (type == ONECOMPBLAS_R_16F) {
                x86_low16_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const _Float16 *>(x), static_cast<_Float16 *>(y), bias, ws);
            } else {
#ifdef ONECOMPBLAS_AVX512_BF16
                x86_bf16_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const uint16_t *>(x), static_cast<uint16_t *>(y), bias, ws);
#else
                x86_low16_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const uint16_t *>(x), static_cast<uint16_t *>(y), bias, ws);
#endif
            }
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
            else if (type == ONECOMPBLAS_R_16F) {
                low16_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const _Float16 *>(x), static_cast<_Float16 *>(y), bias, ws);
            }
#if defined(__ARM_FEATURE_SVE_BF16)
            else {
                low16_tile(format, static_cast<const uint8_t *>(weight), scales, zeros,
                    group_size, m, k, row, rows, col, cols,
                    static_cast<const uint16_t *>(x), static_cast<uint16_t *>(y), bias, ws);
            }
#endif
#endif
        }
    } catch (const std::bad_alloc &) {
        return ONECOMPBLAS_ALLOC_FAILED;
    } catch (const std::length_error &) {
        return ONECOMPBLAS_ALLOC_FAILED;
    }
    return ONECOMPBLAS_SUCCESS;
}

extern "C" onecompblasStatus_t onecompblasQuantizedLinear(
    onecompblasQuantizedWeightType_t format, Index m, Index tokens, Index k,
    const void *weight, uint64_t weight_bytes,
    const float *scales, const uint8_t *zeros, Index group_size,
    uint64_t parameter_count, const void *x, void *y, onecompblasDataType_t type) {
    return onecompblasQuantizedLinearBias(format, m, tokens, k, weight, weight_bytes,
        scales, zeros, group_size, parameter_count, x, y, type, nullptr);
}
