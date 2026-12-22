#ifndef ONECOMPBLAS_FP16_FP32_SVE2_BCOPY_HPP
#define ONECOMPBLAS_FP16_FP32_SVE2_BCOPY_HPP

#include <cstdint>
#include <cstring>

namespace onecompblas {

#if defined(ONECOMPBLAS_BF16_USE_BFMMLA)
inline void bfmmla_pack_b(int64_t k, int64_t n, onecompblasOperation_t trans,
                          const uint16_t *b, int64_t ldb, uint16_t *packed) {
    const int64_t k_blocks = (k + 3) / 4;
    for (int64_t col = 0; col < n; col += 2) {
        uint16_t *panel = packed + (col / 2) * k_blocks * 8;
        for (int64_t p = 0; p < k_blocks; ++p) {
            for (int64_t c = 0; c < 2; ++c) {
                for (int64_t q = 0; q < 4; ++q) {
                    const int64_t source_k = p * 4 + q;
                    panel[p * 8 + c * 4 + q] = col + c < n && source_k < k
                        ? b[trans == ONECOMPBLAS_OP_N ? source_k + (col + c) * ldb
                                                       : col + c + source_k * ldb]
                        : 0;
                }
            }
        }
    }
}
#endif

template<typename Input>
inline void fp16_fp32_pack_b(int64_t k, int64_t n, onecompblasOperation_t trans,
                             const Input *b, int64_t ldb, Input *packed) {
    const int64_t padded_k = k + (k & 1);
    for (int64_t col = 0; col < n; ++col) {
        Input *dest = packed + col * padded_k;
        if (trans == ONECOMPBLAS_OP_N) {
            std::memcpy(dest, b + col * ldb, static_cast<size_t>(k) * sizeof(Input));
        } else {
            for (int64_t p = 0; p < k; ++p)
                dest[p] = b[col + p * ldb];
        }
        if (k & 1) dest[k] = 0;
    }
}

}
#endif
