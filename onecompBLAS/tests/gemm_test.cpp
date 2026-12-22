#include "onecompblas/onecompblas.h"
#include "../src/thread_partition.hpp"
#ifdef ONECOMPBLAS_TEST_BF16_AUTO
#include "../src/bf16_auto.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <omp.h>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)
#include "../src/ACopy/fp16_fp32_sve2_pack.hpp"
#include "../src/BCopy/fp16_fp32_sve2_pack.hpp"
#endif

static std::atomic<bool> track_allocations{false};
static std::atomic<size_t> allocated_bytes{0};

void *operator new(std::size_t size) {
    if (track_allocations) allocated_bytes += size;
    if (void *ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}

void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }

template<typename Input, typename Output>
bool test_case(onecompblasDataType_t input_type, onecompblasDataType_t output_type,
               int64_t m, int64_t n, int64_t k,
               onecompblasOperation_t ta, onecompblasOperation_t tb, Output alpha, Output beta) {
    const int64_t lda = std::max<int64_t>(1, (ta == ONECOMPBLAS_OP_N ? m : k) + 2);
    const int64_t ldb = std::max<int64_t>(1, (tb == ONECOMPBLAS_OP_N ? k : n) + 1);
    const int64_t ldc = m + 3;
    std::vector<Input> a(lda * (ta == ONECOMPBLAS_OP_N ? k : m));
    std::vector<Input> b(ldb * (tb == ONECOMPBLAS_OP_N ? n : k));
    std::vector<Output> c(ldc * n), expected(ldc * n);
    for (size_t i = 0; i < a.size(); ++i) {
        if constexpr (std::is_integral_v<Input>) a[i] = static_cast<Input>(static_cast<int>(i % 256) - 128);
        else a[i] = static_cast<Input>((static_cast<int>(i % 17) - 8) * 0.125);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        if constexpr (std::is_integral_v<Input>) b[i] = static_cast<Input>(127 - static_cast<int>(i % 256));
        else b[i] = static_cast<Input>((static_cast<int>(i % 11) - 5) * 0.25);
    }
    for (size_t i = 0; i < c.size(); ++i) c[i] = expected[i] = static_cast<Output>(i % 3);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            Output sum = 0;
            for (int64_t p = 0; p < k; ++p) {
                const auto x = a[ta == ONECOMPBLAS_OP_N ? i + p * lda : p + i * lda];
                const auto y = b[tb == ONECOMPBLAS_OP_N ? p + j * ldb : j + p * ldb];
                sum += static_cast<Output>(x) * static_cast<Output>(y);
            }
            expected[i + j * ldc] = alpha * sum + beta * expected[i + j * ldc];
        }
    }
    const void *ap[] = {a.data(), a.data()};
    const void *bp[] = {b.data(), b.data()};
    std::vector<Output> second = c;
    void *cp[] = {c.data(), second.data()};
    allocated_bytes = 0;
    track_allocations = true;
    auto status = onecompblasGemmBatchedEx(ta, tb, m, n, k, &alpha, ap, input_type, lda,
                                           bp, input_type, ldb, &beta, cp, output_type, ldc, 2);
    track_allocations = false;
    constexpr int64_t pack =
#ifdef ONECOMPBLAS_TEST_X86
        std::is_same_v<Input, _Float16> && std::is_same_v<Output, float> ? 1 :
#endif
        sizeof(Output) / sizeof(Input);
    const int64_t packed_k = (std::min<int64_t>(k, ONECOMPBLAS_BLOCK_K) + pack - 1) / pack;
    const size_t max_per_thread = static_cast<size_t>(
        (std::min<int64_t>(m, ONECOMPBLAS_BLOCK_M) +
         std::min<int64_t>(n, ONECOMPBLAS_BLOCK_N)) * packed_k) * sizeof(Output) +
         2 * sizeof(std::vector<Output>);
    int max_place_cpus = 0;
    for (int place = 0; place < omp_get_num_places(); ++place)
        max_place_cpus = std::max(max_place_cpus, omp_get_place_num_procs(place));
    const size_t metadata = sizeof(int) * (2 * omp_get_max_threads() + omp_get_num_places() + max_place_cpus) +
        sizeof(onecompblas::GroupWorkspace<Output>) * omp_get_max_threads();
    size_t max_packed = max_per_thread * omp_get_max_threads() + metadata;
#ifdef ONECOMPBLAS_TEST_SVE_SHARED_A
    max_packed += sizeof(std::pair<int, uint64_t>) * omp_get_num_places();
#endif
#if defined(ONECOMPBLAS_TEST_AVX512) || defined(ONECOMPBLAS_TEST_SVE_SHARED_A)
    if (omp_get_proc_bind() != omp_proc_bind_false)
        max_packed += static_cast<size_t>(std::min<int64_t>(m, ONECOMPBLAS_BLOCK_M) *
                                         packed_k) * sizeof(Output) * omp_get_max_threads();
#endif
    if (allocated_bytes.load() > max_packed) {
        std::fprintf(stderr, "workspace allocation %zu exceeds block limit %zu\n",
                     allocated_bytes.load(), max_packed);
        return false;
    }
    if (status != ONECOMPBLAS_SUCCESS) {
        std::fprintf(stderr, "status=%d\n", status);
        return false;
    }
    for (size_t i = 0; i < c.size(); ++i) {
        const double tolerance = std::is_same_v<Output, float> ? 1e-4 : 1e-10;
        if (std::abs(static_cast<double>(c[i]) - expected[i]) > tolerance || c[i] != second[i]) {
            std::fprintf(stderr, "type=%d m=%ld n=%ld k=%ld ta=%d tb=%d i=%zu actual=%g expected=%g\n",
                         input_type, long(m), long(n), long(k), ta, tb, i,
                         double(c[i]), double(expected[i]));
            return false;
        }
    }
    return true;
}

#if (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)) || defined(ONECOMPBLAS_TEST_X86)
bool test_fp16_output_fp32_compute(int64_t m, int64_t n, int64_t k,
                                   onecompblasOperation_t ta, onecompblasOperation_t tb) {
    const int64_t lda = (ta == ONECOMPBLAS_OP_N ? m : k) + 2;
    const int64_t ldb = (tb == ONECOMPBLAS_OP_N ? k : n) + 2;
    const int64_t ldc = m + 3;
    std::vector<_Float16> a(lda * (ta == ONECOMPBLAS_OP_N ? k : m));
    std::vector<_Float16> b(ldb * (tb == ONECOMPBLAS_OP_N ? n : k));
    std::vector<_Float16> c(ldc * n), expected(ldc * n);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = static_cast<_Float16>((static_cast<int>(i % 23) - 11) * 0.1);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = static_cast<_Float16>((static_cast<int>(i % 19) - 9) * 0.07);
    for (size_t i = 0; i < c.size(); ++i)
        c[i] = expected[i] = static_cast<_Float16>((static_cast<int>(i % 13) - 6) * 0.13);
    const float alpha = 0.7f, beta = 0.75f;
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            float value = beta * static_cast<float>(c[i + j * ldc]);
            for (int64_t start = 0; start < k; start += ONECOMPBLAS_BLOCK_K) {
                float sum = 0;
                for (int64_t p = start; p < std::min(k, start + ONECOMPBLAS_BLOCK_K); ++p) {
                    const auto av = a[ta == ONECOMPBLAS_OP_N ? i + p * lda : p + i * lda];
                    const auto bv = b[tb == ONECOMPBLAS_OP_N ? p + j * ldb : j + p * ldb];
                    sum = std::fma(static_cast<float>(av), static_cast<float>(bv), sum);
                }
                value = std::fma(alpha, sum, value);
            }
            expected[i + j * ldc] = static_cast<_Float16>(value);
        }
    }
    const void *ap[] = {a.data(), a.data()}, *bp[] = {b.data(), b.data()};
    std::vector<_Float16> second = c;
    void *cp[] = {c.data(), second.data()};
    if (onecompblasGemmBatchedExCompute(ta, tb, m, n, k, &alpha,
            ap, ONECOMPBLAS_R_16F, lda, bp, ONECOMPBLAS_R_16F, ldb,
            &beta, cp, ONECOMPBLAS_R_16F, ldc, 2, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS)
        return false;
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i] != expected[i] || second[i] != expected[i]) {
            std::fprintf(stderr, "FP16 output FP32 compute m=%ld n=%ld k=%ld ta=%d tb=%d i=%zu actual=%g expected=%g\n",
                         long(m), long(n), long(k), ta, tb, i, double(c[i]), double(expected[i]));
            return false;
        }
    }
    return true;
}
#endif

#if (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_BF16)) || defined(ONECOMPBLAS_TEST_X86)
float bf16_value(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t bf16_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return static_cast<uint16_t>((bits >> 16) | 0x40u);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

#if defined(ONECOMPBLAS_TEST_BFMMLA)
float bfmmla_expected(const uint16_t *a, const uint16_t *b, int k) {
    auto sum = svdup_n_f32(0);
    for (int p = 0; p < k; p += 4) {
        uint16_t aa[8]{}, bb[8]{};
        for (int q = 0; q < 4 && p + q < k; ++q) {
            aa[q] = aa[q + 4] = a[p + q];
            bb[q] = bb[q + 4] = b[p + q];
        }
        const auto av = svreinterpret_bf16_u16(svld1rq_u16(svptrue_b16(), aa));
        const auto bv = svreinterpret_bf16_u16(svld1rq_u16(svptrue_b16(), bb));
        sum = svbfmmla_f32(sum, av, bv);
    }
    return svlastb_f32(svptrue_b32(), sum);
}

bool test_bfmmla_c_layout() {
    constexpr int m = 3, n = 3, k = 5, ldc = 5;
    uint16_t a[m * k], b[k * n];
    for (int p = 0; p < k; ++p) {
        for (int row = 0; row < m; ++row)
            a[row + p * m] = bf16_bits(static_cast<float>(row + p + 1));
        for (int col = 0; col < n; ++col)
            b[p + col * k] = bf16_bits(static_cast<float>(p - col + 1));
    }
    float c[ldc * n], initial[ldc * n];
    for (int col = 0; col < n; ++col)
        for (int row = 0; row < ldc; ++row)
            c[row + col * ldc] = initial[row + col * ldc] =
                row < m ? static_cast<float>(row + 4 * col) + 0.5f : -99.0f;
    const void *ap[] = {a}, *bp[] = {b};
    void *cp[] = {c};
    const float alpha = 0.5f, beta = -0.25f;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, m, n, k,
            &alpha, ap, ONECOMPBLAS_R_16BF, m, bp, ONECOMPBLAS_R_16BF, k,
            &beta, cp, ONECOMPBLAS_R_32F, ldc, 1) != ONECOMPBLAS_SUCCESS)
        return false;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < ldc; ++row) {
            float expected = initial[row + col * ldc];
            if (row < m) {
                float sum = 0;
                for (int p = 0; p < k; ++p)
                    sum += bf16_value(a[row + p * m]) * bf16_value(b[p + col * k]);
                expected = std::fma(alpha, sum, beta * expected);
            }
            if (c[row + col * ldc] != expected) {
                std::fprintf(stderr, "BFMMLA C layout mismatch row=%d col=%d actual=%g expected=%g\n",
                             row, col, c[row + col * ldc], expected);
                return false;
            }
        }
    }
    return true;
}

bool test_bfmmla_rounding_layout(int k) {
    constexpr int m = 3, n = 3;
    const uint16_t values[] = {0x3f80, 0x3280, 0xbf80, 0xb280, 0x3b80};
    std::vector<uint16_t> a(m * k), b(k * n);
    for (int p = 0; p < k; ++p) {
        for (int row = 0; row < m; ++row)
            a[row + p * m] = values[(p + 2 * row) % 5];
        for (int col = 0; col < n; ++col)
            b[p + col * k] = values[(2 * p + col) % 5];
    }
    float c[m * n], initial[m * n];
    for (int i = 0; i < m * n; ++i) c[i] = initial[i] = (i - 4) * 0.125f;
    const void *ap[] = {a.data()}, *bp[] = {b.data()};
    void *cp[] = {c};
    const float alpha = 0.75f, beta = 0.5f;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, m, n, k,
            &alpha, ap, ONECOMPBLAS_R_16BF, m, bp, ONECOMPBLAS_R_16BF, k,
            &beta, cp, ONECOMPBLAS_R_32F, m, 1) != ONECOMPBLAS_SUCCESS)
        return false;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            std::vector<uint16_t> aa(k), bb(k);
            for (int p = 0; p < k; ++p) {
                aa[p] = a[row + p * m];
                bb[p] = b[p + col * k];
            }
            float expected = beta * initial[row + col * m];
            for (int start = 0; start < k; start += ONECOMPBLAS_BLOCK_K)
                expected = std::fma(alpha, bfmmla_expected(aa.data() + start, bb.data() + start,
                                    std::min(k - start, ONECOMPBLAS_BLOCK_K)), expected);
            if (c[row + col * m] != expected) {
                std::fprintf(stderr, "BFMMLA rounding mismatch row=%d col=%d actual=%.9g expected=%.9g\n",
                             row, col, double(c[row + col * m]), double(expected));
                return false;
            }
        }
    }
    return true;
}
#endif

bool test_bf16(onecompblasOperation_t ta, onecompblasOperation_t tb, int64_t m, int64_t k,
               int64_t n = 7) {
    const int64_t lda = (ta == ONECOMPBLAS_OP_N ? m : k) + 2;
    const int64_t ldb = (tb == ONECOMPBLAS_OP_N ? k : n) + 2;
    const int64_t ldc = m + 3;
    std::vector<uint16_t> a(lda * (ta == ONECOMPBLAS_OP_N ? k : m));
    std::vector<uint16_t> b(ldb * (tb == ONECOMPBLAS_OP_N ? n : k));
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = bf16_bits((static_cast<int>(i % 9) - 4) * 0.125f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = bf16_bits((static_cast<int>(i % 7) - 3) * 0.25f);
    const void *ap[] = {a.data(), a.data()}, *bp[] = {b.data(), b.data()};
    const float alpha = 0.75f, beta = -0.5f;
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<float> out32(ldc * n, 0.5f), second32 = out32;
        std::vector<uint16_t> out16(ldc * n, bf16_bits(0.5f)), second16 = out16;
        void *cp[] = {mode == 0 ? static_cast<void *>(out32.data()) : static_cast<void *>(out16.data()),
                      mode == 0 ? static_cast<void *>(second32.data()) : static_cast<void *>(second16.data())};
        const auto status = onecompblasGemmBatchedExCompute(ta, tb, m, n, k,
            &alpha,
            ap, ONECOMPBLAS_R_16BF, lda, bp, ONECOMPBLAS_R_16BF, ldb,
            &beta,
            cp, mode == 0 ? ONECOMPBLAS_R_32F : ONECOMPBLAS_R_16BF, ldc, 2,
            ONECOMPBLAS_R_32F);
        if (status != ONECOMPBLAS_SUCCESS) {
            std::fprintf(stderr, "BF16 status=%d mode=%d m=%ld k=%ld ta=%d tb=%d\n",
                         status, mode, long(m), long(k), ta, tb);
            return false;
        }
        for (int64_t col = 0; col < n; ++col) {
            for (int64_t row = 0; row < m; ++row) {
                float value = beta * 0.5f;
                for (int64_t start = 0; start < k; start += ONECOMPBLAS_BLOCK_K) {
                    float sum = 0;
                    for (int64_t p = start; p < std::min(k, start + ONECOMPBLAS_BLOCK_K); ++p) {
                        const float av = bf16_value(a[ta == ONECOMPBLAS_OP_N ? row + p * lda : p + row * lda]);
                        const float bv = bf16_value(b[tb == ONECOMPBLAS_OP_N ? p + col * ldb : col + p * ldb]);
                        sum = std::fma(av, bv, sum);
                    }
                    value = std::fma(alpha, sum, value);
                }
                const auto index = row + col * ldc;
                if ((mode == 0 && (out32[index] != value || second32[index] != value)) ||
                    (mode != 0 && (out16[index] != bf16_bits(value) || second16[index] != bf16_bits(value)))) {
                    std::fprintf(stderr, "BF16 mismatch mode=%d m=%ld k=%ld ta=%d tb=%d row=%ld col=%ld\n",
                                 mode, long(m), long(k), ta, tb, long(row), long(col));
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_bf16_edges() {
    const uint16_t one = 0x3f80, inf = 0x7f80, nan = 0x7fc0;
    const float one32 = 1, zero32 = 0;
    const void *ap[] = {&inf}, *bp[] = {&one};
    uint16_t out = nan;
    void *cp[] = {&out};
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            &one32, ap, ONECOMPBLAS_R_16BF, 1, bp, ONECOMPBLAS_R_16BF, 1,
            &zero32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
        out != inf) return false;
    out = one;
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            &zero32, nullptr, ONECOMPBLAS_R_16BF, 1, nullptr, ONECOMPBLAS_R_16BF, 1,
            &one32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_32F) !=
            ONECOMPBLAS_SUCCESS || out != one) return false;
    for (const auto rounding : {std::pair<float, uint16_t>{1.00390625f, 0x3f80},
                                {1.01171875f, 0x3f82}}) {
        out = 0;
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &rounding.first, bp, ONECOMPBLAS_R_16BF, 1, bp, ONECOMPBLAS_R_16BF, 1,
                &zero32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
            out != rounding.second) {
            std::fprintf(stderr, "BF16 rounding: actual=%04x expected=%04x\n", out, rounding.second);
            return false;
        }
    }
#if defined(ONECOMPBLAS_TEST_SVE)
    const uint16_t pair_a[] = {one, 0x3280}, pair_b[] = {one, one};
    const void *pair_ap[] = {pair_a}, *pair_bp[] = {pair_b};
    float result = 0;
    void *resultp[] = {&result};
#if defined(ONECOMPBLAS_TEST_BFMMLA)
    const float expected_value = bfmmla_expected(pair_a, pair_b, 2);
#else
    // GCC 13 can miscompile constant BF16 reinterpretation as an FP16 immediate.
    volatile uint32_t a_bits = 0x32803f80, b_bits = 0x3f803f80;
    const auto av = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(a_bits)));
    const auto bv = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(b_bits)));
    auto expected = svdup_n_f32(0);
#if defined(ONECOMPBLAS_TEST_BFDOT)
    expected = svbfdot_f32(expected, av, bv);
#else
    expected = svbfmlalb_f32(expected, av, bv);
    expected = svbfmlalt_f32(expected, av, bv);
#endif
    const float expected_value = svlastb_f32(svptrue_b32(), expected);
#endif
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 2,
            &one32, pair_ap, ONECOMPBLAS_R_16BF, 1, pair_bp, ONECOMPBLAS_R_16BF, 2,
            &zero32, resultp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
        result != expected_value) {
        std::fprintf(stderr, "BF16 instruction result: actual=%.9g expected=%.9g\n",
                     double(result), double(expected_value));
        return false;
    }
    const uint16_t odd_a[] = {one, 0x3280, one}, odd_b[] = {one, one, 0x3280};
    const void *odd_ap[] = {odd_a}, *odd_bp[] = {odd_b};
#if defined(ONECOMPBLAS_TEST_BFMMLA)
    const float odd_sum = bfmmla_expected(odd_a, odd_b, 3);
#else
    volatile uint32_t tail_a_bits = 0x00003f80, tail_b_bits = 0x00003280;
    const auto tail_a = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(tail_a_bits)));
    const auto tail_b = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(tail_b_bits)));
    const float odd_sum = svlastb_f32(svptrue_b32(), svbfmlalb_f32(expected, tail_a, tail_b));
#endif
    const float odd_alpha = 0.75f, odd_beta = 0.5f;
    result = 0.375f;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 3,
            &odd_alpha, odd_ap, ONECOMPBLAS_R_16BF, 1, odd_bp, ONECOMPBLAS_R_16BF, 3,
            &odd_beta, resultp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
        result != std::fma(odd_alpha, odd_sum, odd_beta * 0.375f)) {
        std::fprintf(stderr, "BF16 odd-tail accumulation mismatch: actual=%.9g\n", double(result));
        return false;
    }
    const uint16_t inf_a[] = {one, one, inf}, inf_b[] = {one, one, one};
    const void *inf_ap[] = {inf_a}, *inf_bp[] = {inf_b};
    for (int swapped = 0; swapped < 2; ++swapped) {
        result = 0;
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 3,
                &one32, swapped ? inf_bp : inf_ap, ONECOMPBLAS_R_16BF, 1,
                swapped ? inf_ap : inf_bp, ONECOMPBLAS_R_16BF, 3,
                &zero32, resultp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
            !std::isinf(result) || result < 0) {
            std::fprintf(stderr, "BF16 odd-tail infinity mismatch: actual=%.9g\n", double(result));
            return false;
        }
    }
    const uint16_t a8[] = {one, 0x3280, one, 0xb280, 0x0001, one, 0x3b80, one};
    const uint16_t b8[] = {one, one, 0x3b80, one, one, 0x3b80, one, 0xbb80};
    const void *a8p[] = {a8}, *b8p[] = {b8};
#if defined(ONECOMPBLAS_TEST_BFMMLA)
    float expected8 = 0;
    for (int start = 0; start < 8; start += ONECOMPBLAS_BLOCK_K)
        expected8 = std::fma(1.0f, bfmmla_expected(a8 + start, b8 + start,
                            std::min(8 - start, ONECOMPBLAS_BLOCK_K)), expected8);
#else
    expected = svdup_n_f32(0);
    for (int p = 0; p < 8; p += 2) {
        uint32_t abits, bbits;
        std::memcpy(&abits, a8 + p, sizeof(abits));
        std::memcpy(&bbits, b8 + p, sizeof(bbits));
        volatile uint32_t runtime_a = abits, runtime_b = bbits;
        const auto va = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(runtime_a)));
        const auto vb = svreinterpret_bf16_u16(svreinterpret_u16_u32(svdup_n_u32(runtime_b)));
#if defined(ONECOMPBLAS_TEST_BFDOT) || defined(ONECOMPBLAS_TEST_BF16_AUTO)
        expected = svbfdot_f32(expected, va, vb);
#else
        expected = svbfmlalb_f32(expected, va, vb);
        expected = svbfmlalt_f32(expected, va, vb);
#endif
    }
    const float expected8 = svlastb_f32(svptrue_b32(), expected);
#endif
    result = 0;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 8,
            &one32, a8p, ONECOMPBLAS_R_16BF, 1, b8p, ONECOMPBLAS_R_16BF, 8,
            &zero32, resultp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
        result != expected8) {
        std::fprintf(stderr, "BF16 unrolled instruction result: actual=%.9g expected=%.9g\n",
                     double(result), double(expected8));
        return false;
    }
#endif
    const uint16_t a3[] = {one, one, one}, b3[] = {one, 0x3b80, 0x3b80};
    const void *a3p[] = {a3}, *b3p[] = {b3};
    out = 0;
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 3,
            &one32, a3p, ONECOMPBLAS_R_16BF, 1, b3p, ONECOMPBLAS_R_16BF, 3,
            &zero32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
        out != 0x3f81) {
        std::fprintf(stderr, "BF16 FP32 accumulation: actual=%04x expected=3f81\n", out);
        return false;
    }
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            &one32, nullptr, ONECOMPBLAS_R_16BF, 1, bp, ONECOMPBLAS_R_16BF, 1,
            &zero32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_INVALID_VALUE)
        return false;
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            &one32, bp, ONECOMPBLAS_R_16BF, 1, bp, ONECOMPBLAS_R_16BF, 1,
            &zero32, cp, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_64F) != ONECOMPBLAS_NOT_SUPPORTED)
        return false;
    return true;
}

#endif

int main() {
    {
        const uint16_t one = 0x3f80, zero = 0;
        uint16_t result = one;
        const void *input[] = {&one};
        void *output[] = {&result};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &one, input, ONECOMPBLAS_R_16BF, 1, input, ONECOMPBLAS_R_16BF, 1,
                &zero, output, ONECOMPBLAS_R_16BF, 1, 1) != ONECOMPBLAS_NOT_SUPPORTED ||
            onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 0,
                &one, nullptr, ONECOMPBLAS_R_16BF, 1, nullptr, ONECOMPBLAS_R_16BF, 1,
                &zero, output, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_16BF) !=
                ONECOMPBLAS_NOT_SUPPORTED ||
            onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &one, input, ONECOMPBLAS_R_16BF, 1, input, ONECOMPBLAS_R_16BF, 1,
                &zero, output, ONECOMPBLAS_R_16BF, 1, 1, ONECOMPBLAS_R_16BF) !=
                ONECOMPBLAS_NOT_SUPPORTED || result != one)
            return 1;
    }
#if (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_BF16)) || defined(ONECOMPBLAS_TEST_X86)
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C})
            for (auto m : {1, 17, 67})
                for (auto k : {0, 1, 2, 3, 4, 6, 8, 65, 129, 130})
                    if (!test_bf16(ta, tb, m, k)) return 1;
    if (!test_bf16_edges()) {
        std::fprintf(stderr, "BF16 edge test failed\n");
        return 1;
    }
#if defined(ONECOMPBLAS_TEST_BF16_AUTO)
    {
        const auto vector = onecompblas::bf16_plan(67, 1, 1027, 1024 * 1024, 1, 1);
        const auto matrix = onecompblas::bf16_plan(67, 33, 1027, 1024 * 1024, 1, 1);
        const auto larger_cache = onecompblas::bf16_plan(67, 33, 1027, 2 * 1024 * 1024, 1, 1);
        const auto split = onecompblas::bf16_plan(67, 33, 1027, 1024 * 1024, 10, 1);
        const auto short_k = onecompblas::bf16_plan(67, 33, 3, 1024 * 1024, 1, 1);
        if (vector.kernel != onecompblas::Bf16Kernel::bfdot ||
            matrix.kernel != onecompblas::Bf16Kernel::bfmmla ||
            split.kernel != onecompblas::Bf16Kernel::bfdot ||
            short_k.kernel != onecompblas::Bf16Kernel::bfmlal ||
            matrix.block_n >= larger_cache.block_n || matrix.block_k <= 0 || matrix.block_k % 4 != 0) {
            std::fprintf(stderr, "BF16 automatic selection failed\n");
            return 1;
        }
        for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
                for (auto n : {1, 33})
                    if (!test_bf16(ta, tb, 67, 1027, n)) return 1;
        const int threads = omp_get_max_threads();
        omp_set_num_threads(1);
        const bool ok = test_bf16(ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 67, 1027, 33);
        omp_set_num_threads(threads);
        if (!ok) return 1;
    }
#endif
#if defined(ONECOMPBLAS_TEST_BFMMLA)
    if (!test_bfmmla_c_layout() || !test_bfmmla_rounding_layout(9) ||
        !test_bfmmla_rounding_layout(ONECOMPBLAS_BLOCK_K + 5)) return 1;
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            if (!test_bf16(ta, tb, ONECOMPBLAS_BLOCK_M + 3,
                           ONECOMPBLAS_BLOCK_K + 5, 11)) return 1;
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            for (auto m : {1, 2, 3, 7, 8, 9, 31, 32, 33, 65})
                for (auto n : {1, 2, 3, 9, 10, 11})
                    for (auto k : {1, 2, 3, 4, 5, 7, 8, 9, 65})
                        if (!test_bf16(ta, tb, m, k, n)) return 1;
#endif
#else
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            nullptr, nullptr, ONECOMPBLAS_R_16BF, 1, nullptr, ONECOMPBLAS_R_16BF, 1,
            nullptr, nullptr, ONECOMPBLAS_R_16BF, 1, 1) != ONECOMPBLAS_NOT_SUPPORTED)
        return 1;
#endif
#ifdef ONECOMPBLAS_TEST_AVX2
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            for (auto m : {31, 32, 33, 127, 128, 129}) {
                if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                        m, 6, 129, ta, tb, 0.5f, 0.25f) ||
                    !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                        m, 6, 129, ta, tb, 0.5, 0.25) ||
                    !test_case<int8_t, int32_t>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                        m, 6, 129, ta, tb, 1, 1) ||
                    !test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                        m, 6, 129, ta, tb, 0.5f, 0.25f) ||
                    !test_fp16_output_fp32_compute(m, 6, 129, ta, tb) ||
                    !test_bf16(ta, tb, m, 129, 6))
                    return 1;
            }
#endif
#ifdef ONECOMPBLAS_TEST_AVX512
    for (auto k : {1, 2, 3, 513}) {
        if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                129, 21, k, ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, 0.5f, 0.25f) ||
            !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                65, 21, k, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 0.5, 0.25))
            return 1;
    }
    for (auto n : {119, 120, 121}) {
        for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
                if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                        67, n, 67, ta, tb, 0.5f, 0.25f) ||
                    !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                        67, n, 67, ta, tb, 0.5, 0.25) ||
                    !test_case<int8_t, int32_t>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                        67, n, 67, ta, tb, 1, 1))
                    return 1;
            }
        }
    }
    for (auto n : {79, 80, 81, 127, 128, 129, 255, 256, 257, 511, 512, 513}) {
        if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                33, n, 65, ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 0.5f, 0.25f) ||
            !test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                33, n, 65, ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 0.5f, 0.25f) ||
            !test_fp16_output_fp32_compute(33, n, 65, ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N) ||
            !test_bf16(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 33, 65, n))
            return 1;
    }
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
        for (auto k : {255, 256, 257, 511, 512, 513}) {
            const int m = k < 511 ? 257 : k;
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                    m, 7, k, ta, ONECOMPBLAS_OP_N, 0.5f, 0.25f) ||
                !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                    m, 7, k, ta, ONECOMPBLAS_OP_N, 0.5, 0.25) ||
                !test_case<int8_t, int32_t>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                    m, 7, k, ta, ONECOMPBLAS_OP_N, 1, 1) ||
                !test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                    m, 7, k, ta, ONECOMPBLAS_OP_N, 0.5f, 0.25f) ||
                !test_fp16_output_fp32_compute(m, 7, k, ta, ONECOMPBLAS_OP_N) ||
                !test_bf16(ta, ONECOMPBLAS_OP_N, m, k))
                return 1;
        }
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C})
            for (auto m : {1, 15, 16, 17, 63, 64, 65, 131})
                for (auto k : {0, 1, 2, 3, 63, 64, 65, 129}) {
                    if (!test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                            m, 7, k, ta, tb, 0.5f, 0.25f))
                        return 1;
                    if (!test_fp16_output_fp32_compute(m, 7, k, ta, tb)) {
                        std::fprintf(stderr, "FP16 output test failed m=%d k=%d ta=%d tb=%d\n",
                                     m, k, ta, tb);
                        return 1;
                    }
                }
    {
        const _Float16 a[] = {2048, 1, 1, 1, 1, 1, 1, 1, 1};
        const _Float16 b[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        const void *ap[] = {a}, *bp[] = {b};
        float result = std::numeric_limits<float>::quiet_NaN(), alpha = 1, beta = 0;
        void *cp[] = {&result};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 9,
                &alpha, ap, ONECOMPBLAS_R_16F, 1, bp, ONECOMPBLAS_R_16F, 9,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
            result != 2056)
            return 1;
        alpha = 0;
        beta = 2;
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 9,
                &alpha, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 9,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
            result != 4112)
            return 1;
    }
#endif
    const int nodes[] = {1, 0, 1, 2, 0};
    const int ranks[] = {2, 0, 3, 4, 1};
    const int mixed_nodes[] = {1, -1, 0};
    for (int i = 0; i < 5; ++i)
        if (onecompblas::numa_ordered_rank(i, 5, nodes) != ranks[i]) return 1;
    for (int i = 0; i < 3; ++i)
        if (onecompblas::numa_ordered_rank(i, 3, mixed_nodes) != i) return 1;
    const auto group = onecompblas::numa_group(2, 5, nodes);
    if constexpr (onecompblas::max_numa_group_size == 1) {
        if (group.leader != 2 || group.size != 1 || group.local_rank != 0 || group.first_rank != 3)
            return 1;
    } else {
        if (group.leader != 0 || group.size != 2 || group.local_rank != 1 || group.first_rank != 2)
            return 1;
    }
    if constexpr (onecompblas::max_numa_group_size == 8) {
        const int large_node[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const auto subgroup = onecompblas::numa_group(12, 17, large_node);
        if (subgroup.leader != 12 || subgroup.size != 5 ||
            subgroup.local_rank != 0 || subgroup.first_rank != 12) return 1;
    }
#ifdef ONECOMPBLAS_TEST_SVE
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C}) {
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            for (auto m : {1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 131}) {
                for (auto k : {0, 1, 2, 3, 63, 64, 65, 129}) {
                    if (!test_case<_Float16, _Float16>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_16F,
                            m, 7, k, ta, tb, 2, -1)) return 1;
                }
            }
        }
    }
    {
        _Float16 a[] = {2048, 1, 1, 1, 1, 1, 1, 1, 1};
        _Float16 b[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        _Float16 c = 7, alpha = 1, beta = 0;
        const void *ap[] = {a}, *bp[] = {b};
        void *cp[] = {&c};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 9,
                &alpha, ap, ONECOMPBLAS_R_16F, 1, bp, ONECOMPBLAS_R_16F, 9,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1) != ONECOMPBLAS_SUCCESS || c != 2048)
            return 1;
        alpha = 0;
        beta = 2;
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &alpha, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1) != ONECOMPBLAS_SUCCESS || c != 4096)
            return 1;
        alpha = 1;
        beta = 0;
        c = static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &alpha, ap, ONECOMPBLAS_R_16F, 1, bp, ONECOMPBLAS_R_16F, 1,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1) != ONECOMPBLAS_SUCCESS || c != 2048)
            return 1;
    }
    {
        constexpr int m = 67, n = 7, k = ONECOMPBLAS_BLOCK_K + 3;
        std::vector<_Float16> a(m * k), b(k * n), c(m * n), expected(m * n);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = static_cast<_Float16>((static_cast<int>(i % 23) - 11) * 0.1);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = static_cast<_Float16>((static_cast<int>(i % 19) - 9) * 0.07);
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = static_cast<_Float16>((static_cast<int>(i % 13) - 6) * 0.13);
        const _Float16 alpha = static_cast<_Float16>(0.7), beta = static_cast<_Float16>(0.75);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                _Float16 value = static_cast<_Float16>(static_cast<double>(beta) * c[i + j * m]);
                for (int start = 0; start < k; start += ONECOMPBLAS_BLOCK_K) {
                    _Float16 sum = 0;
                    for (int p = start; p < std::min(k, start + ONECOMPBLAS_BLOCK_K); ++p)
                        sum = static_cast<_Float16>(std::fma(static_cast<double>(a[i + p * m]),
                            static_cast<double>(b[p + j * k]), static_cast<double>(sum)));
                    value = static_cast<_Float16>(std::fma(static_cast<double>(alpha),
                        static_cast<double>(sum), static_cast<double>(value)));
                }
                expected[i + j * m] = value;
            }
        }
        const void *ap[] = {a.data()}, *bp[] = {b.data()};
        void *cp[] = {c.data()};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, m, n, k,
                &alpha, ap, ONECOMPBLAS_R_16F, m, bp, ONECOMPBLAS_R_16F, k,
                &beta, cp, ONECOMPBLAS_R_16F, m, 1) != ONECOMPBLAS_SUCCESS)
            return 1;
        for (size_t i = 0; i < c.size(); ++i) {
            if (c[i] != expected[i]) {
                std::fprintf(stderr, "FP16 rounding mismatch at %zu: %g != %g\n",
                             i, double(c[i]), double(expected[i]));
                return 1;
            }
        }
    }
#else
    {
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                nullptr, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
                nullptr, nullptr, ONECOMPBLAS_R_16F, 1, 1) != ONECOMPBLAS_NOT_SUPPORTED)
            return 1;
    }
#endif
#if defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C})
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            for (auto shape : {std::pair<int, int>{1, 1}, {17, 7}, {131, 13}})
                for (auto k : {0, 1, 2, ONECOMPBLAS_BLOCK_K - 1, ONECOMPBLAS_BLOCK_K,
                               ONECOMPBLAS_BLOCK_K + 1, 2 * ONECOMPBLAS_BLOCK_K + 3})
                    if (!test_fp16_output_fp32_compute(shape.first, shape.second, k, ta, tb))
                        return 1;
    if (!test_fp16_output_fp32_compute(std::min(ONECOMPBLAS_BLOCK_M, 256) + 1,
                                       std::min(ONECOMPBLAS_BLOCK_N, 200) + 1,
                                       3, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N))
        return 1;
    {
        constexpr int k = 2 * ONECOMPBLAS_BLOCK_K + 1;
        std::vector<_Float16> a(k, 0), b(k, 1);
        a[0] = a[1] = 65504;
        a[ONECOMPBLAS_BLOCK_K] = a[ONECOMPBLAS_BLOCK_K + 1] = -65504;
        a[2 * ONECOMPBLAS_BLOCK_K] = 1;
        _Float16 c = static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
        float alpha = 1, beta = 0;
        const void *ap[] = {a.data()}, *bp[] = {b.data()};
        void *cp[] = {&c};
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, k,
                &alpha, ap, ONECOMPBLAS_R_16F, 1, bp, ONECOMPBLAS_R_16F, k,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
                c != 1)
            return 1;
        alpha = 0;
        beta = 2;
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, k,
                &alpha, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, k,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
                c != 2)
            return 1;
        beta = 0;
        c = static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 0,
                &alpha, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
                &beta, cp, ONECOMPBLAS_R_16F, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
                c != 0)
            return 1;
    }
    {
        std::vector<_Float16> a(80, 1), c(81, 0);
        const _Float16 b = 1;
        const float alpha = 1, beta = 1;
        const void *ap[] = {a.data(), a.data()}, *bp[] = {&b, &b};
        void *cp[] = {c.data(), c.data() + 1};
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 80, 1, 1,
                &alpha, ap, ONECOMPBLAS_R_16F, 80, bp, ONECOMPBLAS_R_16F, 1,
                &beta, cp, ONECOMPBLAS_R_16F, 80, 2, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS)
            return 1;
        for (size_t i = 0; i < c.size(); ++i)
            if (c[i] != (i == 0 || i == 80 ? 1 : 2)) return 1;
    }
    {
        const int64_t panel_rows = static_cast<int64_t>(4 * svcntw());
        const int64_t m = panel_rows + 3, n = 3, k = 5, padded_k = 6;
        for (auto trans : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C}) {
            const int64_t lda = (trans == ONECOMPBLAS_OP_N ? m : k) + 2;
            const int64_t ldb = (trans == ONECOMPBLAS_OP_N ? k : n) + 2;
            std::vector<_Float16> a(lda * (trans == ONECOMPBLAS_OP_N ? k : m));
            std::vector<_Float16> b(ldb * (trans == ONECOMPBLAS_OP_N ? n : k));
            for (int64_t row = 0; row < m; ++row)
                for (int64_t p = 0; p < k; ++p)
                    a[trans == ONECOMPBLAS_OP_N ? row + p * lda : p + row * lda] =
                        static_cast<_Float16>(row * 8 + p + 1);
            for (int64_t col = 0; col < n; ++col)
                for (int64_t p = 0; p < k; ++p)
                    b[trans == ONECOMPBLAS_OP_N ? p + col * ldb : col + p * ldb] =
                        static_cast<_Float16>(col * 8 + p + 1);
            std::vector<_Float16> packed_a(m * padded_k + 1, -1), packed_b(n * padded_k + 1, -1);
            onecompblas::fp16_fp32_pack_a(k, m, trans, a.data(), lda, packed_a.data());
            onecompblas::fp16_fp32_pack_b(k, n, trans, b.data(), ldb, packed_b.data());
            for (int64_t row = 0; row < m; row += panel_rows) {
                const int64_t height = std::min(panel_rows, m - row);
                for (int64_t p = 0; p < padded_k; p += 2)
                    for (int64_t i = 0; i < height; ++i)
                        for (int64_t part = 0; part < 2; ++part) {
                            const _Float16 expected = p + part < k
                                ? static_cast<_Float16>((row + i) * 8 + p + part + 1) : _Float16{0};
                            if (packed_a[row * padded_k + p * height + 2 * i + part] != expected)
                                return 1;
                        }
            }
            for (int64_t col = 0; col < n; ++col)
                for (int64_t p = 0; p < padded_k; ++p) {
                    const _Float16 expected = p < k ? static_cast<_Float16>(col * 8 + p + 1) : _Float16{0};
                    if (packed_b[col * padded_k + p] != expected) return 1;
                }
            if (packed_a.back() != -1 || packed_b.back() != -1) return 1;
        }
    }
    for (auto n : {1, 2, 3, 4, 5, 6, 9, 13}) {
        if (!test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                67, n, 65, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 0.5f, 0.25f))
            return 1;
        for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
            for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T})
                for (auto k : {2, 4, 6, 128, 130})
                    if (!test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                            67, n, k, ta, tb, 0.5f, 0.25f)) return 1;
    }
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C}) {
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            for (auto m : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131}) {
                for (auto k : {0, 1, 2, 3, 63, 64, 65, 129}) {
                    if (!test_case<_Float16, float>(ONECOMPBLAS_R_16F, ONECOMPBLAS_R_32F,
                            m, 7, k, ta, tb, 2, -1)) return 1;
                }
            }
        }
    }
    {
        _Float16 a[] = {2048, 1, 1, 1, 1, 1, 1, 1, 1};
        _Float16 b[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        float c = std::numeric_limits<float>::quiet_NaN(), alpha = 1, beta = 0;
        const void *ap[] = {a}, *bp[] = {b};
        void *cp[] = {&c};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 9,
                &alpha, ap, ONECOMPBLAS_R_16F, 1, bp, ONECOMPBLAS_R_16F, 9,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS || c != 2056)
            return 1;
        alpha = 0;
        beta = 2;
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &alpha, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS || c != 4112)
            return 1;
    }
    {
        constexpr int m = 41, n = 6, k = ONECOMPBLAS_BLOCK_K + 3;
        std::vector<_Float16> a(m * k), b(k * n);
        std::vector<float> c(m * n), expected(m * n);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = static_cast<_Float16>((static_cast<int>(i % 23) - 11) * 0.1);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = static_cast<_Float16>((static_cast<int>(i % 19) - 9) * 0.07);
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = static_cast<float>((static_cast<int>(i % 13) - 6) * 0.13);
        const float alpha = 0.7f, beta = 0.75f;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                float value = beta * c[i + j * m];
                for (int start = 0; start < k; start += ONECOMPBLAS_BLOCK_K) {
                    float sum = 0;
                    for (int p = start; p < std::min(k, start + ONECOMPBLAS_BLOCK_K); ++p)
                        sum = std::fma(static_cast<float>(a[i + p * m]),
                                       static_cast<float>(b[p + j * k]), sum);
                    value = std::fma(alpha, sum, value);
                }
                expected[i + j * m] = value;
            }
        }
        const void *ap[] = {a.data()}, *bp[] = {b.data()};
        void *cp[] = {c.data()};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, m, n, k,
                &alpha, ap, ONECOMPBLAS_R_16F, m, bp, ONECOMPBLAS_R_16F, k,
                &beta, cp, ONECOMPBLAS_R_32F, m, 1) != ONECOMPBLAS_SUCCESS)
            return 1;
        for (size_t i = 0; i < c.size(); ++i) {
            if (c[i] != expected[i]) {
                std::fprintf(stderr, "FP16 to FP32 mismatch at %zu: %.9g != %.9g\n",
                             i, double(c[i]), double(expected[i]));
                return 1;
            }
        }
    }
#elif !defined(ONECOMPBLAS_TEST_X86)
    if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            nullptr, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
            nullptr, nullptr, ONECOMPBLAS_R_16F, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_NOT_SUPPORTED)
        return 1;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
            nullptr, nullptr, ONECOMPBLAS_R_16F, 1, nullptr, ONECOMPBLAS_R_16F, 1,
            nullptr, nullptr, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_NOT_SUPPORTED)
        return 1;
#endif
    {
        const float a = 2, b = 3, alpha = 1, beta = 1;
        float c = 4;
        const void *ap[] = {&a}, *bp[] = {&b};
        void *cp[] = {&c};
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &alpha, ap, ONECOMPBLAS_R_32F, 1, bp, ONECOMPBLAS_R_32F, 1,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1, ONECOMPBLAS_R_32F) != ONECOMPBLAS_SUCCESS ||
                c != 10)
            return 1;
        if (onecompblasGemmBatchedExCompute(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                &alpha, ap, ONECOMPBLAS_R_32F, 1, bp, ONECOMPBLAS_R_32F, 1,
                &beta, cp, ONECOMPBLAS_R_32F, 1, 1, ONECOMPBLAS_R_64F) != ONECOMPBLAS_NOT_SUPPORTED)
            return 1;
    }
    {
        int interleaved[25];
        for (int i = 0; i < 25; ++i) interleaved[i] = i % 2;
        for (int i = 0; i < 25; ++i) {
            const auto part = onecompblas::numa_group(i, 25, interleaved);
            if (part.size > onecompblas::max_numa_group_size || part.local_rank >= part.size ||
                interleaved[part.leader] != interleaved[i] ||
                onecompblas::numa_ordered_rank(i, 25, interleaved) != part.first_rank + part.local_rank)
                return 1;
            const auto leader = onecompblas::numa_group(part.leader, 25, interleaved);
            if (leader.local_rank != 0 || leader.size != part.size ||
                leader.first_rank != part.first_rank) return 1;
        }
    }
    for (int n : {49, 50, 51}) {
        for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
                if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                             513, n, 129, ta, tb, 2, -1))
                    return 1;
            }
        }
    }
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                         131, 257, 129, ta, tb, 2, -1) ||
                !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                           131, 257, 129, ta, tb, 2, -1) ||
                !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                             131, 257, 129, ta, tb, 2, -1))
                return 1;
        }
    }
    if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                 257, 21, 129, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 2, -1) ||
        !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                   257, 21, 129, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 2, -1) ||
        !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                     257, 21, 129, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_N, 2, -1))
        return 1;
    {
        constexpr int m = 160, n = 40;
        std::vector<float> a(m, 1), b(n, 1), c(m * n + 1, 0);
        const float alpha = 1, beta = 1;
        const void *ap[] = {a.data(), a.data()}, *bp[] = {b.data(), b.data()};
        void *cp[] = {c.data(), c.data() + 1};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, m, n, 1,
                                     &alpha, ap, ONECOMPBLAS_R_32F, m, bp, ONECOMPBLAS_R_32F, 1,
                                     &beta, cp, ONECOMPBLAS_R_32F, m, 2) != ONECOMPBLAS_SUCCESS)
            return 1;
        for (size_t i = 0; i < c.size(); ++i)
            if (c[i] != (i == 0 || i + 1 == c.size() ? 1 : 2)) return 1;
    }
    {
        std::vector<float> a(80, 1), c(81, 0);
        const float b = 1, alpha = 1, beta = 1;
        const void *ap[] = {a.data(), a.data()}, *bp[] = {&b, &b};
        void *cp[] = {c.data(), c.data() + 1};
        if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 80, 1, 1,
                                     &alpha, ap, ONECOMPBLAS_R_32F, 80, bp, ONECOMPBLAS_R_32F, 1,
                                     &beta, cp, ONECOMPBLAS_R_32F, 80, 2) != ONECOMPBLAS_SUCCESS)
            return 1;
        for (size_t i = 0; i < c.size(); ++i)
            if (c[i] != (i == 0 || i == 80 ? 1 : 2)) return 1;
    }
    for (const auto shape : {std::pair<int, int>{31, 4}, {33, 3}, {63, 5}, {65, 6}}) {
        if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                     shape.first, shape.second, 129,
                                     ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 2, -1) ||
            !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                       shape.first, shape.second, 129,
                                       ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 2, -1) ||
            !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                         shape.first, shape.second, 129,
                                         ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 2, -1))
            return 1;
    }
    for (auto ta : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C}) {
        for (auto tb : {ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_T}) {
            for (auto m : {1, 7, 17, 67}) {
                for (auto k : {0, 1, 3, 4, 9, 64, 65, 129}) {
                    if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                                  m, 7, k, ta, tb, 2, -1) ||
                        !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                                    m, 7, k, ta, tb, 2, -1) ||
                        !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                                      m, 7, k, ta, tb, 2, -1))
                        return 1;
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                                 1, 41, 65, ta, tb, 2, -1) ||
                        !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                                   1, 41, 65, ta, tb, 2, -1) ||
                        !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                                     1, 41, 65, ta, tb, 2, -1))
                        return 1;
                }
            }
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                         1, 41, 65, ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 0, -1))
                return 1;
            std::atomic<int> nested_errors{0};
#pragma omp parallel num_threads(4)
            {
                float na[] = {1, 2, 3, 4}, nb[] = {2, 3}, nc[] = {0, 0};
                const float na_scale = 1, nb_scale = 0;
                const void *nap[] = {na}, *nbp[] = {nb};
                void *ncp[] = {nc};
                const auto status = onecompblasGemmBatchedEx(
                    ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 2, 1, 2,
                    &na_scale, nap, ONECOMPBLAS_R_32F, 2, nbp, ONECOMPBLAS_R_32F, 2,
                    &nb_scale, ncp, ONECOMPBLAS_R_32F, 2, 1);
                if (status != ONECOMPBLAS_SUCCESS || nc[0] != 11 || nc[1] != 16)
                    ++nested_errors;
            }
            if (nested_errors != 0) return 1;
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F,
                                         131, 13, 257, ta, tb, 2, -1) ||
                !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F,
                                           131, 13, 257, ta, tb, 2, -1) ||
                !test_case<signed char, int>(ONECOMPBLAS_R_8I, ONECOMPBLAS_R_32I,
                                             131, 13, 257, ta, tb, 2, -1))
                return 1;
            if (!test_case<float, float>(ONECOMPBLAS_R_32F, ONECOMPBLAS_R_32F, 19, 1, 21,
                                        ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C, 0.5f, 0.25f) ||
                !test_case<double, double>(ONECOMPBLAS_R_64F, ONECOMPBLAS_R_64F, 19, 1, 21,
                                          ONECOMPBLAS_OP_T, ONECOMPBLAS_OP_C, 0.5, 0.25))
                return 1;
        }
    }
    float alpha = 1, beta = 0, c = std::numeric_limits<float>::quiet_NaN(), a = 2, b = 3;
    const void *ap[] = {&a}, *bp[] = {&b};
    void *cp[] = {&c};
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                                 &alpha, ap, ONECOMPBLAS_R_32F, 1, bp, ONECOMPBLAS_R_32F, 1,
                                 &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
        c != 6) return 1;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, -1, 1, 1,
                                 &alpha, ap, ONECOMPBLAS_R_32F, 1, bp, ONECOMPBLAS_R_32F, 1,
                                 &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_INVALID_VALUE)
        return 1;
    alpha = 0;
    beta = 2;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                                 &alpha, nullptr, ONECOMPBLAS_R_32F, 1, nullptr, ONECOMPBLAS_R_32F, 1,
                                 &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_SUCCESS ||
        c != 12) return 1;
    if (onecompblasGemmBatchedEx(ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 1,
                                 &alpha, ap, ONECOMPBLAS_R_32F, 1, bp, ONECOMPBLAS_R_64F, 1,
                                 &beta, cp, ONECOMPBLAS_R_32F, 1, 1) != ONECOMPBLAS_NOT_SUPPORTED)
        return 1;
    return 0;
}
