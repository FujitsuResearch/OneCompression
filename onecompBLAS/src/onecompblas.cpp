#include "kernels.hpp"
#include "thread_partition.hpp"
#include "bf16_auto.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <new>
#include <omp.h>
#include <stdexcept>
#include <vector>
#ifdef ONECOMPBLAS_BF16_AUTO
#include <asm/hwcap.h>
#include <cstdio>
#include <sched.h>
#include <sys/auxv.h>
#endif
#if defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
#include "ACopy/fp16_fp32_sve2_pack.hpp"
#include "BCopy/fp16_fp32_sve2_pack.hpp"
#include "GemmCore/fp16_fp32_sve2.hpp"
#endif
#ifdef ONECOMPBLAS_USE_X86
#include "GemmCore/fp16_fp32_x86.hpp"
#endif
#if defined(ONECOMPBLAS_SVE2_INLINE_ASM) && !defined(__ARM_FEATURE_SVE2)
#error "ONECOMPBLAS_SVE2_INLINE_ASM requires an SVE2 target"
#endif
#if defined(ONECOMPBLAS_BF16_USE_BFMMLA) && (!defined(__ARM_FEATURE_SVE2) || !defined(__ARM_FEATURE_SVE_BF16))
#error "BFMMLA requires an SVE2 target with SVE BF16"
#endif
#ifdef ONECOMPBLAS_USE_NUMA
#include <numa.h>
#ifdef ONECOMPBLAS_USE_SVE
#include <cstdio>
#include <utility>
#endif
#endif

namespace {
using Index = int64_t;
constexpr Index block_m = ONECOMPBLAS_BLOCK_M;
constexpr Index block_n = ONECOMPBLAS_BLOCK_N;
constexpr Index block_k = ONECOMPBLAS_BLOCK_K;

#ifdef ONECOMPBLAS_BF16_AUTO
uint64_t current_l2_size() {
    static thread_local int cached_cpu = -2;
    static thread_local uint64_t cached_size = 0;
    const int cpu = sched_getcpu();
    if (cpu == cached_cpu) return cached_size;
    cached_cpu = cpu;
    cached_size = 0;
    char path[128];
    if (cpu >= 0) {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index2/level", cpu);
        std::FILE *level_file = std::fopen(path, "r");
        int level = 0;
        if (level_file) {
            const int count = std::fscanf(level_file, "%d", &level);
            std::fclose(level_file);
            if (count != 1) level = 0;
        }
        char type[16] = {};
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index2/type", cpu);
        std::FILE *type_file = std::fopen(path, "r");
        if (type_file) {
            if (std::fscanf(type_file, "%15s", type) != 1) type[0] = '\0';
            std::fclose(type_file);
        }
        if (level == 2 && (std::strcmp(type, "Unified") == 0 || std::strcmp(type, "Data") == 0)) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index2/size", cpu);
            std::FILE *size_file = std::fopen(path, "r");
            unsigned long long size = 0;
            char unit = 0;
            if (size_file) {
                const int count = std::fscanf(size_file, "%llu%c", &size, &unit);
                std::fclose(size_file);
                if (count == 2 && unit == 'K' && size <= UINT64_MAX / 1024)
                    cached_size = size * 1024;
                else if (count == 2 && unit == 'M' && size <= UINT64_MAX / (1024 * 1024))
                    cached_size = size * 1024 * 1024;
            }
        }
    }
    if (!cached_size)
        std::fprintf(stderr, "onecompBLAS: unable to determine CPU %d L2 cache size; using configured blocks\n", cpu);
    return cached_size;
}

bool has_sve_bf16() {
    return (getauxval(AT_HWCAP) & HWCAP_SVE) &&
           (getauxval(AT_HWCAP2) & HWCAP2_SVE2) &&
           (getauxval(AT_HWCAP2) & HWCAP2_SVEBF16);
}
#endif

template<typename Input, typename Output>
constexpr bool fp16_fp32 = false;
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_USE_X86)
template<>
constexpr bool fp16_fp32<_Float16, float> = true;
#if defined(__ARM_FEATURE_SVE_BF16) || defined(ONECOMPBLAS_USE_X86)
template<>
constexpr bool fp16_fp32<uint16_t, float> = true;
#endif
#endif

#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_BF16)) || defined(ONECOMPBLAS_USE_X86)
float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}
#endif

bool valid_operation(onecompblasOperation_t op) {
    return op == ONECOMPBLAS_OP_N || op == ONECOMPBLAS_OP_T || op == ONECOMPBLAS_OP_C;
}

bool valid_extent(Index rows, Index cols, Index ld) {
    if (rows == 0 || cols == 0) return true;
    return cols - 1 <= (std::numeric_limits<Index>::max() - (rows - 1)) / ld;
}

#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
void bfmmla_pack_c(Index m, Index n, const float *c, Index ldc, float *packed) {
    const Index virtual_rows = ((m + 1) / 2) * 4;
    const Index lanes = svcntw();
    for (Index col = 0; col < n; col += 2) {
        for (Index row = 0; row < m; row += lanes) {
            const Index count = std::min(lanes, m - row);
            const auto valid = svwhilelt_b32(uint64_t{0}, static_cast<uint64_t>(count));
            const auto first = svld1_f32(valid, c + row + col * ldc);
            const auto second = col + 1 < n ? svld1_f32(valid, c + row + (col + 1) * ldc)
                                             : svdup_n_f32(0);
            const uint64_t output = static_cast<uint64_t>(((count + 1) / 2) * 4);
            float *dest = packed + (col / 2) * virtual_rows + row * 2;
            svst1_f32(svwhilelt_b32(uint64_t{0}, output), dest, svzip1_f32(first, second));
            if (output > static_cast<uint64_t>(lanes))
                svst1_f32(svwhilelt_b32(static_cast<uint64_t>(lanes), output), dest + lanes,
                           svzip2_f32(first, second));
        }
    }
}

void bfmmla_unpack_c(Index m, Index n, const float *packed, float *c, Index ldc) {
    const Index virtual_rows = ((m + 1) / 2) * 4;
    const Index lanes = svcntw();
    for (Index col = 0; col < n; col += 2) {
        for (Index row = 0; row < m; row += lanes) {
            const Index count = std::min(lanes, m - row);
            const uint64_t input = static_cast<uint64_t>(((count + 1) / 2) * 4);
            const float *source = packed + (col / 2) * virtual_rows + row * 2;
            const auto first = svld1_f32(svwhilelt_b32(uint64_t{0}, input), source);
            const auto second = input > static_cast<uint64_t>(lanes)
                ? svld1_f32(svwhilelt_b32(static_cast<uint64_t>(lanes), input), source + lanes)
                : svdup_n_f32(0);
            const auto valid = svwhilelt_b32(uint64_t{0}, static_cast<uint64_t>(count));
            svst1_f32(valid, c + row + col * ldc, svuzp1_f32(first, second));
            if (col + 1 < n)
                svst1_f32(valid, c + row + (col + 1) * ldc, svuzp2_f32(first, second));
        }
    }
}
#endif

template<typename Input, typename Output>
void gemm_range(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, Output alpha,
    const Input *a, Index lda, const Input *b, Index ldb,
    Output beta, Output *c, Index ldc,
    std::vector<Output> &packed_a, std::vector<Output> &packed_b,
    std::vector<Output> &packed_c, const onecompblas::Bf16Plan &plan) {
    const Index block_m = plan.block_m, block_n = plan.block_n, block_k = plan.block_k;
    using Packed = std::conditional_t<fp16_fp32<Input, Output>, Input, Output>;
    using ScaleInput = std::conditional_t<fp16_fp32<Input, Output>, Output, Input>;
    constexpr Index pack = sizeof(Packed) / sizeof(Input);
    if (!k || alpha == 0) {
        onecompBLAS::cpu::xgemm::simd::Cscale::Xgemm_CScale<Index, Output, ScaleInput, Output>(
            m, n, beta, c, ldc);
        return;
    }
    for (Index col = 0; col < n;) {
        const Index nc = std::min(block_n, n - col);
        for (Index inner = 0; inner < k;) {
            const Index kc = std::min(block_k, k - inner);
            const Index packed_k = (kc + pack - 1) / pack;
            const Input *b_tile = b + (tb == ONECOMPBLAS_OP_N
                ? inner + col * ldb : col + inner * ldb);
#if defined(ONECOMPBLAS_USE_X86)
            if constexpr (fp16_fp32<Input, Output>) {
                onecompblas::x86_low16_pack_b(kc, nc, tb, b_tile, ldb, packed_b.data());
            } else
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
            if constexpr (fp16_fp32<Input, Output>) {
#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
                if constexpr (std::is_same_v<Input, uint16_t>) {
                    if (plan.kernel == onecompblas::Bf16Kernel::bfmmla)
                        onecompblas::bfmmla_pack_b(kc, nc, tb, b_tile, ldb,
                                                   reinterpret_cast<uint16_t *>(packed_b.data()));
                    else
                        onecompblas::fp16_fp32_pack_b(kc, nc, tb, b_tile, ldb,
                                                      reinterpret_cast<Input *>(packed_b.data()));
                } else
#endif
                onecompblas::fp16_fp32_pack_b(
                    kc, nc, tb, b_tile, ldb, reinterpret_cast<Input *>(packed_b.data()));
            } else
#endif
            {
                onecompBLAS::cpu::xgemm::simd::Bcopy::Xgemm_BCopy<Index, Output, Input, Packed>(
                    kc, nc, tb, b_tile, ldb, reinterpret_cast<Input *>(packed_b.data()), packed_k);
            }
            for (Index row = 0; row < m;) {
                const Index mc = std::min(block_m, m - row);
                Output *c_tile = c + row + col * ldc;
                if (inner == 0) {
                    onecompBLAS::cpu::xgemm::simd::Cscale::Xgemm_CScale<Index, Output, ScaleInput, Output>(
                        mc, nc, beta, c_tile, ldc);
                }
                const Input *a_tile = a + (ta == ONECOMPBLAS_OP_N
                    ? row + inner * lda : inner + row * lda);
#if defined(ONECOMPBLAS_USE_X86)
                if constexpr (fp16_fp32<Input, Output>) {
                    onecompblas::x86_low16_pack_a(kc, mc, ta, a_tile, lda, packed_a.data());
                    onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, float, float, float>(
                        mc, nc, kc, alpha, packed_a.data(), packed_b.data(), kc, c_tile, ldc);
                } else
#elif defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)
                if constexpr (fp16_fp32<Input, Output>) {
#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
                    if constexpr (std::is_same_v<Input, uint16_t>) {
                        if (plan.kernel == onecompblas::Bf16Kernel::bfmmla) {
                            onecompblas::bfmmla_pack_a(kc, mc, ta, a_tile, lda,
                                                       reinterpret_cast<uint16_t *>(packed_a.data()));
                            // Each virtual row group and column represent a 2x2 C tile.
                            const Index virtual_rows = ((mc + 1) / 2) * 4;
                            const Index virtual_cols = (nc + 1) / 2;
                            const Index k_blocks = (kc + 3) / 4;
                            const bool retain_c =
#if defined(ONECOMPBLAS_BFMMLA_REUSE_C)
                                k > block_k;
#else
                                false;
#endif
                            const size_t tile_offset = retain_c
                                ? static_cast<size_t>(row / block_m) *
                                      static_cast<size_t>(((block_m + 1) / 2) * 4) *
                                      static_cast<size_t>(std::max<Index>(5, virtual_cols))
                                : 0;
                            Output *c_panel = packed_c.data() + tile_offset;
                            if (!retain_c || inner == 0)
                                bfmmla_pack_c(mc, nc, c_tile, ldc, c_panel);
                            onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<
                                Index, Output, onecompblas_bfmmla, Output>(
                                    virtual_rows, virtual_cols, k_blocks, alpha, packed_a.data(),
                                    packed_b.data(), k_blocks, c_panel, virtual_rows);
                            if (!retain_c || inner + kc == k)
                                bfmmla_unpack_c(mc, nc, c_panel, c_tile, ldc);
                        } else {
                            onecompblas::fp16_fp32_pack_a(
                                kc, mc, ta, a_tile, lda, reinterpret_cast<Input *>(packed_a.data()));
                            const Index pairs = kc / 2;
#ifdef ONECOMPBLAS_BF16_AUTO
                            if (plan.kernel == onecompblas::Bf16Kernel::bfmlal)
                                onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, onecompblas_bfmlal, Output>(
                                    mc, nc, pairs, alpha, packed_a.data(), packed_b.data(), (kc + 1) / 2,
                                    c_tile, ldc, (kc & 1) != 0);
                            else
#endif
                            onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, Input, Output>(
                                mc, nc, pairs, alpha, packed_a.data(), packed_b.data(), (kc + 1) / 2,
                                c_tile, ldc, (kc & 1) != 0);
                        }
                    } else
#endif
                    {
                        onecompblas::fp16_fp32_pack_a(
                            kc, mc, ta, a_tile, lda, reinterpret_cast<Input *>(packed_a.data()));
#if defined(ONECOMPBLAS_SVE2_INLINE_ASM) || defined(ONECOMPBLAS_BF16_INLINE_ASM)
                        constexpr bool use_inline_asm = false
#ifdef ONECOMPBLAS_SVE2_INLINE_ASM
                            || std::is_same_v<Input, _Float16>
#endif
#ifdef ONECOMPBLAS_BF16_INLINE_ASM
                            || std::is_same_v<Input, uint16_t>
#endif
                            ;
                        if constexpr (use_inline_asm) {
                            if constexpr (std::is_same_v<Input, uint16_t>) {
                                const Index pairs = kc / 2;
                                onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, Input, Output>(
                                    mc, nc, pairs, alpha, packed_a.data(), packed_b.data(), (kc + 1) / 2,
                                    c_tile, ldc, (kc & 1) != 0);
                            } else if ((kc & 1) == 0) {
                                const Index pairs = kc / 2;
                                onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, Input, Output>(
                                    mc, nc, pairs, alpha, packed_a.data(), packed_b.data(), pairs, c_tile, ldc);
                            } else {
                                onecompblas::fp16_fp32_kernel(mc, nc, kc, alpha,
                                    reinterpret_cast<const Input *>(packed_a.data()),
                                    reinterpret_cast<const Input *>(packed_b.data()), c_tile, ldc);
                            }
                        } else
#endif
                        {
                            onecompblas::fp16_fp32_kernel(mc, nc, kc, alpha,
                                reinterpret_cast<const Input *>(packed_a.data()),
                                reinterpret_cast<const Input *>(packed_b.data()), c_tile, ldc);
                        }
                    }
                } else
#endif
                {
#ifdef ONECOMPBLAS_USE_AVX512
                    if constexpr (std::is_same_v<Input, float> && std::is_same_v<Output, float>) {
                        if (ta == ONECOMPBLAS_OP_N && mc <= 32) {
                            for (Index p = 0; p < kc; ++p)
                                std::memcpy(packed_a.data() + p * mc, a_tile + p * lda,
                                            static_cast<size_t>(mc) * sizeof(float));
                        } else {
                            onecompBLAS::cpu::xgemm::simd::Acopy::Xgemm_ACopy<Index, Output, Input, Packed>(
                                kc, mc, ta, a_tile, lda, reinterpret_cast<Input *>(packed_a.data()));
                        }
                    } else
#endif
                    onecompBLAS::cpu::xgemm::simd::Acopy::Xgemm_ACopy<Index, Output, Input, Packed>(
                        kc, mc, ta, a_tile, lda, reinterpret_cast<Input *>(packed_a.data()));
                    onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, Input, Output>(
                        mc, nc, packed_k, alpha, packed_a.data(), packed_b.data(), packed_k, c_tile, ldc);
                }
                row += mc;
            }
            inner += kc;
        }
        col += nc;
    }
}

#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_USE_X86)
template<typename Input>
void gemm_range_fp16_output(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, float alpha,
    const Input *a, Index lda, const Input *b, Index ldb,
    float beta, Input *c, Index ldc,
    std::vector<float> &packed_a, std::vector<float> &packed_b, std::vector<float> &packed_c,
    std::vector<float> &output_tile, const onecompblas::Bf16Plan &plan) {
    const Index block_m = plan.block_m, block_n = plan.block_n;
    for (Index col = 0; col < n;) {
        const Index nc = std::min(block_n, n - col);
        for (Index row = 0; row < m;) {
            const Index mc = std::min(block_m, m - row);
            Input *c_tile = c + row + col * ldc;
            if (beta != 0) {
                for (Index j = 0; j < nc; ++j)
                    for (Index i = 0; i < mc; ++i)
                        if constexpr (std::is_same_v<Input, _Float16>)
                            output_tile[i + j * mc] = static_cast<float>(c_tile[i + j * ldc]);
#if defined(__ARM_FEATURE_SVE_BF16) || defined(ONECOMPBLAS_USE_X86)
                        else
                            output_tile[i + j * mc] = bf16_to_float(c_tile[i + j * ldc]);
#endif
            }
            const Input *a_tile = a ? a + (ta == ONECOMPBLAS_OP_N ? row : row * lda) : nullptr;
            const Input *b_tile = b ? b + (tb == ONECOMPBLAS_OP_N ? col * ldb : col) : nullptr;
            gemm_range<Input, float>(ta, tb, mc, nc, k, alpha, a_tile, lda, b_tile, ldb,
                                       beta, output_tile.data(), mc, packed_a, packed_b, packed_c, plan);
            for (Index j = 0; j < nc; ++j)
                for (Index i = 0; i < mc; ++i)
                    if constexpr (std::is_same_v<Input, _Float16>)
                        c_tile[i + j * ldc] = static_cast<_Float16>(output_tile[i + j * mc]);
#if defined(__ARM_FEATURE_SVE_BF16) || defined(ONECOMPBLAS_USE_X86)
                    else
                        c_tile[i + j * ldc] = float_to_bf16(output_tile[i + j * mc]);
#endif
            row += mc;
        }
        col += nc;
    }
}
#endif

template<typename Output>
struct Workspace {
    std::vector<Output> a;
    std::vector<Output> b;
    std::vector<Output> c;
};

Index partition_start(Index size, Index groups, Index group) {
    return group * (size / groups) + std::min(group, size % groups);
}

template<typename Input, typename Output>
void gemm_shared_a(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, Output alpha,
    const Input *a, Index lda, const Input *b, Index ldb,
    Output beta, Output *c, Index ldc, int team_size,
    const onecompblas::ThreadGroup &group,
    onecompblas::GroupWorkspace<Output> &shared, std::vector<Output> &packed_a,
    std::vector<Output> &packed_b, std::vector<Output> &packed_c,
    const onecompblas::Bf16Plan &plan) {
    constexpr Index pack = sizeof(Output) / sizeof(Input);
    const Index row_begin = partition_start(m, team_size, group.first_rank);
    const Index row_end = partition_start(m, team_size, group.first_rank + group.size);
    const Index columns_per_thread = (n / (5 * group.size)) * 5;
    const Index col_begin = columns_per_thread * group.local_rank;
    const Index col_end = col_begin + columns_per_thread;
    const Index tail_col = columns_per_thread * group.size;
    for (Index row = row_begin; row < row_end;) {
        const Index mc = std::min(block_m, row_end - row);
        for (Index inner = 0; inner < k;) {
            const Index kc = std::min(block_k, k - inner);
            const Index packed_k = (kc + pack - 1) / pack;
            const Input *a_tile = a + (ta == ONECOMPBLAS_OP_N
                ? row + inner * lda : inner + row * lda);
            onecompBLAS::cpu::xgemm::simd::Acopy::Xgemm_ACopy<Index, Output, Input, Output>(
                kc, mc, ta, a_tile, lda, reinterpret_cast<Input *>(shared.a.data()),
                static_cast<Index>(group.size), static_cast<Index>(group.local_rank));
            shared.barrier.wait(group.size);
            for (Index col = col_begin; col < col_end;) {
                Index nc = std::min(block_n, col_end - col);
                if (nc < col_end - col && nc >= 5)
                    nc -= nc % 5;
                const Input *b_tile = b + (tb == ONECOMPBLAS_OP_N
                    ? inner + col * ldb : col + inner * ldb);
                Output *c_tile = c + row + col * ldc;
                if (inner == 0) {
                    onecompBLAS::cpu::xgemm::simd::Cscale::Xgemm_CScale<Index, Output, Input, Output>(
                        mc, nc, beta, c_tile, ldc);
                }
                onecompBLAS::cpu::xgemm::simd::Bcopy::Xgemm_BCopy<Index, Output, Input, Output>(
                    kc, nc, tb, b_tile, ldb, reinterpret_cast<Input *>(packed_b.data()), packed_k);
                onecompBLAS::cpu::xgemm::simd::GemmCore::Xgemm_CoreKernel<Index, Output, Input, Output>(
                    mc, nc, packed_k, alpha, shared.a.data(), packed_b.data(), packed_k, c_tile, ldc);
                col += nc;
            }
            shared.barrier.wait(group.size);
            inner += kc;
        }
        row += mc;
    }
    if (tail_col < n) {
        const Index rows = row_end - row_begin;
        const Index first_row = row_begin + partition_start(rows, group.size, group.local_rank);
        const Index last_row = row_begin + partition_start(rows, group.size, group.local_rank + 1);
        if (first_row < last_row) {
            const Input *a_part = a + (ta == ONECOMPBLAS_OP_N ? first_row : first_row * lda);
            const Input *b_part = b + (tb == ONECOMPBLAS_OP_N ? tail_col * ldb : tail_col);
            gemm_range(ta, tb, last_row - first_row, n - tail_col, k, alpha,
                       a_part, lda, b_part, ldb, beta, c + first_row + tail_col * ldc, ldc,
                       packed_a, packed_b, packed_c, plan);
        }
    }
}

#ifdef ONECOMPBLAS_USE_NUMA
bool get_place_nodes(std::vector<int> &place_nodes) {
    if (omp_get_proc_bind() == omp_proc_bind_false) return true;
    if (numa_available() < 0) return false;
    const int places = omp_get_num_places();
    place_nodes.resize(places, -1);
    std::vector<int> cpus;
    int max_cpus = 0;
    for (int place = 0; place < places; ++place)
        max_cpus = std::max(max_cpus, omp_get_place_num_procs(place));
    cpus.reserve(max_cpus);
#ifdef ONECOMPBLAS_USE_SVE
    std::vector<std::pair<int, uint64_t>> domains;
    domains.reserve(places);
    const auto cpu_domain = [&domains](int cpu) {
        const int node = numa_node_of_cpu(cpu);
        if (node < 0) return -1;
        char path[128];
        const int length = std::snprintf(path, sizeof(path),
            "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
        if (length < 0 || static_cast<size_t>(length) >= sizeof(path)) return -1;
        std::FILE *midr_file = std::fopen(path, "r");
        if (!midr_file) return -1;
        unsigned long long midr;
        const int scanned = std::fscanf(midr_file, "%llx", &midr);
        const int closed = std::fclose(midr_file);
        if (scanned != 1 || closed != 0) return -1;
        // Ignore CPU revision/variant; retain implementer, architecture and part.
        const auto key = std::make_pair(node, static_cast<uint64_t>(midr) & uint64_t{0xff00fff0});
        const auto found = std::find(domains.begin(), domains.end(), key);
        if (found != domains.end()) return static_cast<int>(found - domains.begin());
        domains.push_back(key);
        return static_cast<int>(domains.size() - 1);
    };
#else
    const auto cpu_domain = [](int cpu) { return numa_node_of_cpu(cpu); };
#endif
    for (int place = 0; place < places; ++place) {
        const int count = omp_get_place_num_procs(place);
        cpus.resize(count);
        if (count == 0) continue;
        omp_get_place_proc_ids(place, cpus.data());
        int node = cpu_domain(cpus[0]);
        if (node < 0) return false;
        for (int i = 1; i < count; ++i) {
            const int cpu_node = cpu_domain(cpus[i]);
            if (cpu_node < 0) return false;
            if (cpu_node != node) node = -1;
        }
        place_nodes[place] = node;
    }
    return true;
}
#endif

template<typename Input, typename Output, typename Compute = Output>
onecompblasStatus_t gemm(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, const void *alpha_ptr,
    const void *const A[], Index lda, const void *const B[], Index ldb,
    const void *beta_ptr, void *const C[], Index ldc, Index batches) {
    const Compute alpha = *static_cast<const Compute *>(alpha_ptr);
    const Compute beta = *static_cast<const Compute *>(beta_ptr);
    constexpr Index pack =
#ifdef ONECOMPBLAS_USE_X86
        fp16_fp32<Input, Compute> ? 1 :
#endif
        sizeof(Compute) / sizeof(Input);
    for (Index batch = 0; batch < batches; ++batch) {
        if (!C[batch] || (k && alpha != 0 && (!A || !B || !A[batch] || !B[batch])))
            return ONECOMPBLAS_INVALID_VALUE;
    }
    onecompblas::Bf16Plan plan{block_m, block_n, block_k,
#ifdef ONECOMPBLAS_BF16_USE_BFMMLA
                               onecompblas::Bf16Kernel::bfmmla
#else
                               onecompblas::Bf16Kernel::bfdot
#endif
    };
    try {
        const int max_threads = omp_in_parallel() ? 1 : omp_get_max_threads();
        Index row_groups;
        Index col_groups;
        if (m > n) {
            row_groups = std::min<Index>(m, max_threads);
            col_groups = std::min<Index>(n, (max_threads + row_groups - 1) / row_groups);
        } else {
            col_groups = std::min<Index>(n, max_threads);
            row_groups = std::min<Index>(m, (max_threads + col_groups - 1) / col_groups);
        }
        const Index jobs = row_groups * col_groups;
        const int threads = static_cast<int>(std::min<Index>(jobs, max_threads));
#ifdef ONECOMPBLAS_BF16_AUTO
        if constexpr (std::is_same_v<Input, uint16_t> && std::is_same_v<Compute, float>) {
            if (k && alpha != 0) {
                if (!has_sve_bf16()) return ONECOMPBLAS_NOT_SUPPORTED;
                const uint64_t l2 = current_l2_size();
                const auto selected = onecompblas::bf16_plan(m, n, k, l2, row_groups, col_groups);
                if (l2) plan = selected;
                else plan.kernel = selected.kernel;
            }
        }
#endif
        const Index block_m = plan.block_m, block_n = plan.block_n, block_k = plan.block_k;
        std::vector<int> place_nodes;
#ifdef ONECOMPBLAS_USE_NUMA
        if (threads > 1 && !get_place_nodes(place_nodes))
            return ONECOMPBLAS_NOT_SUPPORTED;
#endif
        std::vector<int> nodes(threads, -1);
        std::vector<int> thread_places(threads, -1);
        std::vector<Workspace<Compute>> workspaces(threads);
        std::vector<onecompblas::GroupWorkspace<Compute>> group_workspaces(
            place_nodes.empty() ? 0 : threads);
        std::vector<std::vector<Compute>> output_tiles;
        if constexpr (!std::is_same_v<Output, Compute>) output_tiles.resize(threads);
        std::atomic<bool> allocation_failed{false};
        bool share_a = false;
#pragma omp parallel num_threads(threads) if(threads > 1)
        {
            const int thread = omp_get_thread_num();
            const int team_size = omp_get_num_threads();
            const int place = omp_get_place_num();
            thread_places[thread] = place;
            if (place >= 0 && static_cast<size_t>(place) < place_nodes.size())
                nodes[thread] = place_nodes[place];
#pragma omp barrier
#pragma omp single
            {
                int largest_group = 0;
                bool all_bound = true;
                for (int i = 0; i < team_size; ++i) {
                    if (nodes[i] < 0) {
                        all_bound = false;
                        break;
                    }
                    for (int j = 0; j < i; ++j)
                        if (thread_places[j] == thread_places[i]) all_bound = false;
                    largest_group = std::max(largest_group,
                        onecompblas::numa_group(i, team_size, nodes.data()).size);
                }
                share_a = all_bound && largest_group > 1 && m >= team_size &&
                          n / 5 >= largest_group && k && alpha != 0 &&
                          std::is_same_v<Output, Compute> && !fp16_fp32<Input, Compute>;
            }
            const auto group = onecompblas::numa_group(thread, team_size, nodes.data());
            auto &workspace = workspaces[thread];
            try {
                if constexpr (!std::is_same_v<Output, Compute>)
                    output_tiles[thread].resize(
                        static_cast<size_t>(std::min(m, block_m) * std::min(n, block_n)));
                if (k && alpha != 0) {
                    const Index max_k = (std::min(k, block_k) + pack - 1) / pack;
                    if (share_a) {
                        if (thread == group.leader)
                            group_workspaces[group.leader].a.resize(
                                static_cast<size_t>(std::min(m, block_m) * max_k));
                        if (n % (5 * group.size) != 0) {
                            const Index group_rows =
                                partition_start(m, team_size, group.first_rank + group.size) -
                                partition_start(m, team_size, group.first_rank);
                            const Index tail_rows =
                                partition_start(group_rows, group.size, group.local_rank + 1) -
                                partition_start(group_rows, group.size, group.local_rank);
                            workspace.a.resize(static_cast<size_t>(std::min(tail_rows, block_m) * max_k));
                        }
                    } else {
#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
                        if constexpr (std::is_same_v<Input, uint16_t> && std::is_same_v<Compute, float>) {
                            if (plan.kernel == onecompblas::Bf16Kernel::bfmmla) {
                                const Index rows = std::min(m, block_m);
                                const Index cols = std::min(n, block_n);
                                const Index mmla_rows = ((rows + 1) / 2) * 4;
                                const Index mmla_cols = (cols + 1) / 2;
                                const Index mmla_k = (std::min(k, block_k) + 3) / 4;
                                workspace.a.resize(static_cast<size_t>(mmla_rows * mmla_k));
                                workspace.b.resize(static_cast<size_t>(4 * mmla_cols * mmla_k));
                                Index c_rows = rows;
#if defined(ONECOMPBLAS_BFMMLA_REUSE_C)
                                if (k > block_k && std::is_same_v<Output, Compute>)
                                    c_rows = m / row_groups + (m % row_groups != 0);
#endif
                                const size_t full_rows = static_cast<size_t>(((block_m + 1) / 2) * 4);
                                const size_t full_tiles = static_cast<size_t>(c_rows / block_m);
                                const size_t tail_rows = static_cast<size_t>(((c_rows % block_m + 1) / 2) * 4);
                                const size_t cols_per_tile = static_cast<size_t>(std::max<Index>(5, mmla_cols));
                                const size_t limit = workspace.c.max_size() / cols_per_tile;
                                if (tail_rows > limit || full_tiles > (limit - tail_rows) / full_rows)
                                    throw std::length_error("BFMMLA C workspace too large");
                                workspace.c.resize((full_tiles * full_rows + tail_rows) * cols_per_tile);
                            } else {
                                workspace.a.resize(static_cast<size_t>(std::min(m, block_m) * max_k));
                                workspace.b.resize(static_cast<size_t>(std::min(n, block_n) * max_k));
                            }
                        } else
#endif
                        {
                            workspace.a.resize(static_cast<size_t>(std::min(m, block_m) * max_k));
                            workspace.b.resize(static_cast<size_t>(std::min(n, block_n) * max_k));
                        }
                    }
                    if (share_a)
                        workspace.b.resize(static_cast<size_t>(std::min(n, block_n) * max_k));
                }
            } catch (const std::bad_alloc &) {
                allocation_failed = true;
            } catch (const std::length_error &) {
                allocation_failed = true;
            }
#pragma omp barrier
            const int rank = onecompblas::numa_ordered_rank(thread, team_size, nodes.data());
            const Index first_job = partition_start(jobs, team_size, rank);
            const Index last_job = partition_start(jobs, team_size, rank + 1);
            if (!allocation_failed) {
                for (Index batch = 0; batch < batches; ++batch) {
                    auto *c = static_cast<Output *>(C[batch]);
                    const auto *a = k && alpha != 0 ? static_cast<const Input *>(A[batch]) : nullptr;
                    const auto *b = k && alpha != 0 ? static_cast<const Input *>(B[batch]) : nullptr;
                    if (share_a) {
                        if constexpr (std::is_same_v<Output, Compute> && !fp16_fp32<Input, Compute>)
                            gemm_shared_a(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
                                          team_size, group, group_workspaces[group.leader],
                                          workspace.a, workspace.b, workspace.c, plan);
                    } else {
                        for (Index job = first_job; job < last_job; ++job) {
                            const Index row_group = job % row_groups;
                            const Index col_group = job / row_groups;
                            const Index row = partition_start(m, row_groups, row_group);
                            const Index col = partition_start(n, col_groups, col_group);
                            const Index rows = partition_start(m, row_groups, row_group + 1) - row;
                            const Index cols = partition_start(n, col_groups, col_group + 1) - col;
                            const Input *a_part = a ? a + (ta == ONECOMPBLAS_OP_N ? row : row * lda) : nullptr;
                            const Input *b_part = b ? b + (tb == ONECOMPBLAS_OP_N ? col * ldb : col) : nullptr;
                            if constexpr (std::is_same_v<Output, Compute>) {
                                gemm_range(ta, tb, rows, cols, k, alpha, a_part, lda, b_part, ldb, beta,
                                           c + row + col * ldc, ldc, workspace.a, workspace.b, workspace.c, plan);
                            }
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_USE_X86)
                            else {
                                gemm_range_fp16_output(ta, tb, rows, cols, k, alpha, a_part, lda,
                                                       b_part, ldb, beta, c + row + col * ldc, ldc,
                                                       workspace.a, workspace.b, workspace.c, output_tiles[thread], plan);
                            }
#endif
                        }
                    }
#pragma omp barrier
                }
            }
        }
        if (allocation_failed) return ONECOMPBLAS_ALLOC_FAILED;
    } catch (const std::bad_alloc &) {
        return ONECOMPBLAS_ALLOC_FAILED;
    } catch (const std::length_error &) {
        return ONECOMPBLAS_ALLOC_FAILED;
    }
    return ONECOMPBLAS_SUCCESS;
}

onecompblasStatus_t gemm_dispatch(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, const void *alpha,
    const void *const A[], onecompblasDataType_t atype, Index lda,
    const void *const B[], onecompblasDataType_t btype, Index ldb,
    const void *beta, void *const C[], onecompblasDataType_t ctype, Index ldc,
    Index batches, onecompblasDataType_t compute_type) {
    if (!valid_operation(ta) || !valid_operation(tb) || m < 0 || n < 0 || k < 0 || batches < 0)
        return ONECOMPBLAS_INVALID_VALUE;
    if (lda < std::max<Index>(1, ta == ONECOMPBLAS_OP_N ? m : k) ||
        ldb < std::max<Index>(1, tb == ONECOMPBLAS_OP_N ? k : n) ||
        ldc < std::max<Index>(1, m) ||
        !valid_extent(ta == ONECOMPBLAS_OP_N ? m : k, ta == ONECOMPBLAS_OP_N ? k : m, lda) ||
        !valid_extent(tb == ONECOMPBLAS_OP_N ? k : n, tb == ONECOMPBLAS_OP_N ? n : k, ldb) ||
        !valid_extent(m, n, ldc))
        return ONECOMPBLAS_INVALID_VALUE;
    if (!((compute_type == ctype && (
          (atype == ONECOMPBLAS_R_32F && btype == atype && ctype == atype) ||
          (atype == ONECOMPBLAS_R_64F && btype == atype && ctype == atype) ||
#ifdef ONECOMPBLAS_USE_SVE
          (atype == ONECOMPBLAS_R_16F && btype == atype && ctype == atype) ||
#endif
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_USE_X86)
          (atype == ONECOMPBLAS_R_16F && btype == atype && ctype == ONECOMPBLAS_R_32F) ||
#endif
          (atype == ONECOMPBLAS_R_8I && btype == atype && ctype == ONECOMPBLAS_R_32I)))
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_USE_X86)
          || (atype == ONECOMPBLAS_R_16F && btype == atype && ctype == atype &&
              compute_type == ONECOMPBLAS_R_32F)
#endif
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_BF16)) || defined(ONECOMPBLAS_USE_X86)
          || (atype == ONECOMPBLAS_R_16BF && btype == atype &&
              (ctype == ONECOMPBLAS_R_32F || ctype == ONECOMPBLAS_R_16BF) &&
              compute_type == ONECOMPBLAS_R_32F)
#endif
          ))
        return ONECOMPBLAS_NOT_SUPPORTED;
    if (!m || !n || !batches) return ONECOMPBLAS_SUCCESS;
    if (!alpha || !beta || !C) return ONECOMPBLAS_INVALID_VALUE;
    if (ta == ONECOMPBLAS_OP_C) ta = ONECOMPBLAS_OP_T;
    if (tb == ONECOMPBLAS_OP_C) tb = ONECOMPBLAS_OP_T;
    if (atype == ONECOMPBLAS_R_32F)
        return gemm<float, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
    if (atype == ONECOMPBLAS_R_64F)
        return gemm<double, double>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
#if (defined(ONECOMPBLAS_USE_SVE) && defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_BF16)) || defined(ONECOMPBLAS_USE_X86)
    if (atype == ONECOMPBLAS_R_16BF) {
        if (ctype == ONECOMPBLAS_R_16BF)
            return gemm<uint16_t, uint16_t, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
        return gemm<uint16_t, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
    }
#endif
#ifdef ONECOMPBLAS_USE_SVE
    if (atype == ONECOMPBLAS_R_16F && ctype == ONECOMPBLAS_R_16F) {
#if defined(__ARM_FEATURE_SVE2)
        if (compute_type == ONECOMPBLAS_R_32F)
            return gemm<_Float16, _Float16, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
#endif
        return gemm<_Float16, _Float16>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
    }
#if defined(__ARM_FEATURE_SVE2)
    if (atype == ONECOMPBLAS_R_16F && ctype == ONECOMPBLAS_R_32F)
        return gemm<_Float16, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
#endif
#endif
#ifdef ONECOMPBLAS_USE_X86
    if (atype == ONECOMPBLAS_R_16F) {
        if (ctype == ONECOMPBLAS_R_16F)
            return gemm<_Float16, _Float16, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
        return gemm<_Float16, float>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
    }
#endif
    return gemm<signed char, int>(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batches);
}
}

extern "C" onecompblasStatus_t onecompblasGemmBatchedEx(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, const void *alpha,
    const void *const A[], onecompblasDataType_t atype, Index lda,
    const void *const B[], onecompblasDataType_t btype, Index ldb,
    const void *beta, void *const C[], onecompblasDataType_t ctype, Index ldc,
    Index batches) {
    return gemm_dispatch(ta, tb, m, n, k, alpha, A, atype, lda, B, btype, ldb,
                         beta, C, ctype, ldc, batches, ctype);
}

extern "C" onecompblasStatus_t onecompblasGemmBatchedExCompute(
    onecompblasOperation_t ta, onecompblasOperation_t tb,
    Index m, Index n, Index k, const void *alpha,
    const void *const A[], onecompblasDataType_t atype, Index lda,
    const void *const B[], onecompblasDataType_t btype, Index ldb,
    const void *beta, void *const C[], onecompblasDataType_t ctype, Index ldc,
    Index batches, onecompblasDataType_t compute_type) {
    return gemm_dispatch(ta, tb, m, n, k, alpha, A, atype, lda, B, btype, ldb,
                         beta, C, ctype, ldc, batches, compute_type);
}
