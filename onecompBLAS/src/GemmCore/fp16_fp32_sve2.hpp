#ifndef ONECOMPBLAS_FP16_FP32_SVE2_HPP
#define ONECOMPBLAS_FP16_FP32_SVE2_HPP

#include <arm_sve.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace onecompblas {

template<typename Input>
inline svfloat32_t low16_multiply(svfloat32_t sum, svuint16_t a, svuint16_t b, bool second) {
#if defined(__ARM_FEATURE_SVE_BF16)
    if constexpr (std::is_same_v<Input, uint16_t>) {
        const auto av = svreinterpret_bf16_u16(a);
        const auto bv = svreinterpret_bf16_u16(b);
#if defined(ONECOMPBLAS_BF16_USE_BFDOT)
        if (second) return svbfdot_f32(sum, av, bv);
#endif
        sum = svbfmlalb_f32(sum, av, bv);
        if (second) sum = svbfmlalt_f32(sum, av, bv);
        return sum;
    } else
#endif
    {
        const auto av = svreinterpret_f16_u16(a);
        const auto bv = svreinterpret_f16_u16(b);
        sum = svmlalb_f32(sum, av, bv);
        if (second) sum = svmlalt_f32(sum, av, bv);
        return sum;
    }
}

template<typename Input, int Rows, int Columns>
void fp16_fp32_kernel_tile(int64_t height, int64_t k, float alpha,
                           const Input *a, const Input *b,
                           float *c, int64_t ldc) {
    const int64_t lanes = svcntw();
    const uint64_t predicate_lanes = static_cast<uint64_t>(lanes);
    const uint64_t predicate_height = static_cast<uint64_t>(height);
    const int64_t padded_k = k + (k & 1);
    const svbool_t pg0 = svwhilelt_b32(uint64_t{0}, predicate_height);
    const svbool_t pg1 = svwhilelt_b32(predicate_lanes, predicate_height);
    const svbool_t pg2 = svwhilelt_b32(2 * predicate_lanes, predicate_height);
    const svbool_t pg3 = svwhilelt_b32(3 * predicate_lanes, predicate_height);
    const svbool_t ph0 = svwhilelt_b16(uint64_t{0}, 2 * predicate_height);
    const svbool_t ph1 = svwhilelt_b16(2 * predicate_lanes, 2 * predicate_height);
    const svbool_t ph2 = svwhilelt_b16(4 * predicate_lanes, 2 * predicate_height);
    const svbool_t ph3 = svwhilelt_b16(6 * predicate_lanes, 2 * predicate_height);

#define ONECOMPBLAS_ACCUMULATORS(COL) \
    svfloat32_t c##COL##0 = svdup_n_f32(0), c##COL##1 = svdup_n_f32(0); \
    svfloat32_t c##COL##2 = svdup_n_f32(0), c##COL##3 = svdup_n_f32(0)
    ONECOMPBLAS_ACCUMULATORS(0);
    ONECOMPBLAS_ACCUMULATORS(1);
    ONECOMPBLAS_ACCUMULATORS(2);
    ONECOMPBLAS_ACCUMULATORS(3);
    ONECOMPBLAS_ACCUMULATORS(4);
#undef ONECOMPBLAS_ACCUMULATORS

    for (int64_t p = 0; p < k; p += 2) {
        const Input *ap = a + p * height;
        const auto a0 = svld1_u16(ph0, reinterpret_cast<const uint16_t *>(ap));
        svuint16_t a1 = svdup_n_u16(0), a2 = svdup_n_u16(0), a3 = svdup_n_u16(0);
        if constexpr (Rows > 1)
            a1 = svld1_u16(ph1, reinterpret_cast<const uint16_t *>(ap + 2 * lanes));
        if constexpr (Rows > 2)
            a2 = svld1_u16(ph2, reinterpret_cast<const uint16_t *>(ap + 4 * lanes));
        if constexpr (Rows > 3)
            a3 = svld1_u16(ph3, reinterpret_cast<const uint16_t *>(ap + 6 * lanes));

#define ONECOMPBLAS_MULTIPLY(COL) \
        { \
            uint32_t bits; \
            std::memcpy(&bits, b + COL * padded_k + p, sizeof(bits)); \
            const auto bv = svreinterpret_u16_u32(svdup_n_u32(bits)); \
            c##COL##0 = low16_multiply<Input>(c##COL##0, a0, bv, p + 1 < k); \
            if constexpr (Rows > 1) { \
                c##COL##1 = low16_multiply<Input>(c##COL##1, a1, bv, p + 1 < k); \
            } \
            if constexpr (Rows > 2) { \
                c##COL##2 = low16_multiply<Input>(c##COL##2, a2, bv, p + 1 < k); \
            } \
            if constexpr (Rows > 3) { \
                c##COL##3 = low16_multiply<Input>(c##COL##3, a3, bv, p + 1 < k); \
            } \
        }
        ONECOMPBLAS_MULTIPLY(0);
        if constexpr (Columns > 1) ONECOMPBLAS_MULTIPLY(1);
        if constexpr (Columns > 2) ONECOMPBLAS_MULTIPLY(2);
        if constexpr (Columns > 3) ONECOMPBLAS_MULTIPLY(3);
        if constexpr (Columns > 4) ONECOMPBLAS_MULTIPLY(4);
#undef ONECOMPBLAS_MULTIPLY
    }

#define ONECOMPBLAS_STORE(COL, ROW, PG) \
    svst1_f32(PG, c + COL * ldc + ROW * lanes, \
        svmla_n_f32_m(PG, svld1_f32(PG, c + COL * ldc + ROW * lanes), c##COL##ROW, alpha))
#define ONECOMPBLAS_STORE_COLUMN(COL) \
    ONECOMPBLAS_STORE(COL, 0, pg0); \
    if constexpr (Rows > 1) ONECOMPBLAS_STORE(COL, 1, pg1); \
    if constexpr (Rows > 2) ONECOMPBLAS_STORE(COL, 2, pg2); \
    if constexpr (Rows > 3) ONECOMPBLAS_STORE(COL, 3, pg3)
    ONECOMPBLAS_STORE_COLUMN(0);
    if constexpr (Columns > 1) { ONECOMPBLAS_STORE_COLUMN(1); }
    if constexpr (Columns > 2) { ONECOMPBLAS_STORE_COLUMN(2); }
    if constexpr (Columns > 3) { ONECOMPBLAS_STORE_COLUMN(3); }
    if constexpr (Columns > 4) { ONECOMPBLAS_STORE_COLUMN(4); }
#undef ONECOMPBLAS_STORE_COLUMN
#undef ONECOMPBLAS_STORE
}

template<typename Input, int Rows>
void fp16_fp32_kernel_columns(int64_t height, int64_t n, int64_t k, float alpha,
                              const Input *a, const Input *b, float *c, int64_t ldc) {
    const int64_t padded_k = k + (k & 1);
    for (int64_t col = 0; col < n; col += 5) {
        const int columns = static_cast<int>(std::min<int64_t>(5, n - col));
        const auto *bp = b + col * padded_k;
        auto *cp = c + col * ldc;
        switch (columns) {
            case 1: fp16_fp32_kernel_tile<Input, Rows, 1>(height, k, alpha, a, bp, cp, ldc); break;
            case 2: fp16_fp32_kernel_tile<Input, Rows, 2>(height, k, alpha, a, bp, cp, ldc); break;
            case 3: fp16_fp32_kernel_tile<Input, Rows, 3>(height, k, alpha, a, bp, cp, ldc); break;
            case 4: fp16_fp32_kernel_tile<Input, Rows, 4>(height, k, alpha, a, bp, cp, ldc); break;
            case 5: fp16_fp32_kernel_tile<Input, Rows, 5>(height, k, alpha, a, bp, cp, ldc); break;
        }
    }
}

template<typename Input>
inline void fp16_fp32_kernel(int64_t m, int64_t n, int64_t k, float alpha,
                             const Input *a, const Input *b, float *c, int64_t ldc) {
    const int64_t lanes = svcntw();
    const int64_t panel_rows = static_cast<int64_t>(4 * svcntw());
    const int64_t padded_k = k + (k & 1);
    for (int64_t row = 0; row < m; row += panel_rows) {
        const int64_t height = std::min(panel_rows, m - row);
        const int rows = static_cast<int>((height + lanes - 1) / lanes);
        const auto *ap = a + row * padded_k;
        switch (rows) {
            case 1: fp16_fp32_kernel_columns<Input, 1>(height, n, k, alpha, ap, b, c + row, ldc); break;
            case 2: fp16_fp32_kernel_columns<Input, 2>(height, n, k, alpha, ap, b, c + row, ldc); break;
            case 3: fp16_fp32_kernel_columns<Input, 3>(height, n, k, alpha, ap, b, c + row, ldc); break;
            case 4: fp16_fp32_kernel_columns<Input, 4>(height, n, k, alpha, ap, b, c + row, ldc); break;
        }
    }
}

}
#endif
