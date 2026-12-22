#ifndef ONECOMPBLAS_FP16_FP32_X86_HPP
#define ONECOMPBLAS_FP16_FP32_X86_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

namespace onecompblas {

template<typename Input>
inline float low16_to_float(Input value) {
    uint16_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if constexpr (std::is_same_v<Input, _Float16>) {
        return _cvtsh_ss(bits);
    } else {
        const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
        float result;
        std::memcpy(&result, &expanded, sizeof(result));
        return result;
    }
}

template<typename Input>
inline void low16_to_float_contiguous(const Input *source, float *destination, int64_t count) {
    int64_t i = 0;
#ifdef ONECOMPBLAS_USE_AVX2
    for (; i + 8 <= count; i += 8) {
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(source + i));
        if constexpr (std::is_same_v<Input, _Float16>) {
            _mm256_storeu_ps(destination + i, _mm256_cvtph_ps(bits));
        } else {
            const __m256i expanded = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16);
            _mm256_storeu_ps(destination + i, _mm256_castsi256_ps(expanded));
        }
    }
#else
    for (; i + 16 <= count; i += 16) {
        const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source + i));
        if constexpr (std::is_same_v<Input, _Float16>) {
            _mm512_storeu_ps(destination + i, _mm512_cvtph_ps(bits));
        } else {
            const __m512i expanded = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16);
            _mm512_storeu_ps(destination + i, _mm512_castsi512_ps(expanded));
        }
    }
#endif
    for (; i < count; ++i) destination[i] = low16_to_float(source[i]);
}

template<typename Input>
inline void x86_low16_pack_a(int64_t k, int64_t m, onecompblasOperation_t trans,
                                const Input *a, int64_t lda, float *packed) {
    const int64_t panel_rows =
        onecompBLAS::cpu::utils::COMPUTE_SIMDROW_NUM_IN_GEMM *
        onecompBLAS::cpu::utils::onecompblasGemmBatchedEx_SIMDLENGTH<int64_t, float>();
    for (int64_t row = 0; row < m; row += panel_rows) {
        const int64_t height = std::min(panel_rows, m - row);
        float *panel = packed + row * k;
        for (int64_t p = 0; p < k; ++p) {
            float *dest = panel + p * height;
            if (trans == ONECOMPBLAS_OP_N) {
                low16_to_float_contiguous(a + row + p * lda, dest, height);
            } else {
                for (int64_t i = 0; i < height; ++i)
                    dest[i] = low16_to_float(a[p + (row + i) * lda]);
            }
        }
    }
}

template<typename Input>
inline void x86_low16_pack_b(int64_t k, int64_t n, onecompblasOperation_t trans,
                                const Input *b, int64_t ldb, float *packed) {
    for (int64_t col = 0; col < n; ++col) {
        float *dest = packed + col * k;
        if (trans == ONECOMPBLAS_OP_N) {
            low16_to_float_contiguous(b + col * ldb, dest, k);
        } else {
            for (int64_t p = 0; p < k; ++p)
                dest[p] = low16_to_float(b[col + p * ldb]);
        }
    }
}

}
#endif
