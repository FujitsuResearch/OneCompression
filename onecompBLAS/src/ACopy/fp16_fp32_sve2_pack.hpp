#ifndef ONECOMPBLAS_FP16_FP32_SVE2_ACOPY_HPP
#define ONECOMPBLAS_FP16_FP32_SVE2_ACOPY_HPP

#include <arm_sve.h>
#include <algorithm>
#include <cstdint>

namespace onecompblas {

#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
inline void bfmmla_pack_a(int64_t k, int64_t m, onecompblasOperation_t trans,
                          const uint16_t *a, int64_t lda, uint16_t *packed) {
    const int64_t virtual_rows = ((m + 1) / 2) * 4;
    const int64_t k_blocks = (k + 3) / 4;
    const int64_t panel_rows = 4 * svcntw();
    for (int64_t row = 0; row < virtual_rows; row += panel_rows) {
        const int64_t height = std::min(panel_rows, virtual_rows - row);
        uint16_t *panel = packed + row * k_blocks * 2;
        for (int64_t p = 0; p < k_blocks; ++p) {
            uint16_t *dest = panel + p * height * 2;
            if (trans == ONECOMPBLAS_OP_N) {
                const int64_t lanes = svcnth();
                const auto input = svwhilelt_b16(uint64_t{0}, static_cast<uint64_t>(
                    std::min<int64_t>(height / 2, m - row / 2)));
                const auto a0 = svld1_u16(input, a + row / 2 + (4 * p) * lda);
                const auto a1 = 4 * p + 1 < k ? svld1_u16(input, a + row / 2 + (4 * p + 1) * lda)
                                               : svdup_n_u16(0);
                const auto a2 = 4 * p + 2 < k ? svld1_u16(input, a + row / 2 + (4 * p + 2) * lda)
                                               : svdup_n_u16(0);
                const auto a3 = 4 * p + 3 < k ? svld1_u16(input, a + row / 2 + (4 * p + 3) * lda)
                                               : svdup_n_u16(0);
                // Interleave four K columns into consecutive four-element rows.
                const auto a01l = svreinterpret_u32_u16(svzip1_u16(a0, a1));
                const auto a01h = svreinterpret_u32_u16(svzip2_u16(a0, a1));
                const auto a23l = svreinterpret_u32_u16(svzip1_u16(a2, a3));
                const auto a23h = svreinterpret_u32_u16(svzip2_u16(a2, a3));
                const uint64_t count = static_cast<uint64_t>(height * 2);
                svst1_u16(svwhilelt_b16(uint64_t{0}, count), dest,
                           svreinterpret_u16_u32(svzip1_u32(a01l, a23l)));
                if (count > static_cast<uint64_t>(lanes))
                    svst1_u16(svwhilelt_b16(static_cast<uint64_t>(lanes), count), dest + lanes,
                               svreinterpret_u16_u32(svzip2_u32(a01l, a23l)));
                if (count > static_cast<uint64_t>(2 * lanes))
                    svst1_u16(svwhilelt_b16(static_cast<uint64_t>(2 * lanes), count), dest + 2 * lanes,
                               svreinterpret_u16_u32(svzip1_u32(a01h, a23h)));
                if (count > static_cast<uint64_t>(3 * lanes))
                    svst1_u16(svwhilelt_b16(static_cast<uint64_t>(3 * lanes), count), dest + 3 * lanes,
                               svreinterpret_u16_u32(svzip2_u32(a01h, a23h)));
                continue;
            }
            for (int64_t pair = 0; pair < height / 4; ++pair) {
                for (int64_t r = 0; r < 2; ++r) {
                    const int64_t source_row = row / 2 + pair * 2 + r;
                    for (int64_t q = 0; q < 4; ++q) {
                        const int64_t source_k = p * 4 + q;
                        dest[pair * 8 + r * 4 + q] = source_row < m && source_k < k
                            ? a[source_k + source_row * lda] : 0;
                    }
                }
            }
        }
    }
}
#endif

template<typename Input>
inline void fp16_fp32_pack_a(int64_t k, int64_t m, onecompblasOperation_t trans,
                             const Input *a, int64_t lda, Input *packed) {
    const int64_t lanes = svcntw();
    const int64_t panel_rows = static_cast<int64_t>(4 * svcntw());
    const int64_t padded_k = k + (k & 1);
    for (int64_t row = 0; row < m; row += panel_rows) {
        const int64_t height = std::min(panel_rows, m - row);
        Input *panel = packed + row * padded_k;
        for (int64_t p = 0; p < k; p += 2) {
            Input *dest = panel + p * height;
            if (trans == ONECOMPBLAS_OP_N) {
                for (int64_t offset = 0; offset < height; offset += lanes) {
                    const int64_t count = std::min(lanes, height - offset);
                    const svbool_t input = svwhilelt_b16(uint64_t{0}, static_cast<uint64_t>(count));
                    const svbool_t output = svwhilelt_b16(uint64_t{0}, static_cast<uint64_t>(2 * count));
                    const auto first = svld1_u16(input,
                        reinterpret_cast<const uint16_t *>(a + row + offset + p * lda));
                    const auto second = p + 1 < k
                        ? svld1_u16(input, reinterpret_cast<const uint16_t *>(
                            a + row + offset + (p + 1) * lda))
                        : svdup_n_u16(0);
                    svst1_u16(output, reinterpret_cast<uint16_t *>(dest + 2 * offset),
                              svzip1_u16(first, second));
                }
            } else {
                for (int64_t i = 0; i < height; ++i) {
                    dest[2 * i] = a[p + (row + i) * lda];
                    dest[2 * i + 1] = p + 1 < k ? a[p + 1 + (row + i) * lda] : Input{0};
                }
            }
        }
    }
}

}
#endif
