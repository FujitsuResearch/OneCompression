#ifndef ONECOMPBLAS_DEF_AVX2_ASM_H
#define ONECOMPBLAS_DEF_AVX2_ASM_H

#include "../GENERIC/def_generic_asm.h"
#include <cmath>
#include <immintrin.h>

namespace onecompBLAS::cpu::utils {

template<typename Input, typename Output>
inline void avx2_fmla(regemu &destination, maskemu &predicate, regemu &left, regemu &right) {
    if constexpr (std::is_same_v<Input, Output> &&
                  (std::is_same_v<Output, float> || std::is_same_v<Output, double>)) {
        constexpr int lanes = 32 / sizeof(Output);
        auto *acc = reinterpret_cast<Output *>(destination.get());
        const auto *a = reinterpret_cast<const Output *>(left.get());
        const auto *b = reinterpret_cast<const Output *>(right.get());
        bool full = true;
        for (int i = 0; i < lanes; ++i)
            full = full && predicate.get()[i * sizeof(Output)] != 0;
        if (full) {
            if constexpr (std::is_same_v<Output, float>)
                _mm256_storeu_ps(acc, _mm256_fmadd_ps(
                    _mm256_loadu_ps(a), _mm256_loadu_ps(b), _mm256_loadu_ps(acc)));
            else
                _mm256_storeu_pd(acc, _mm256_fmadd_pd(
                    _mm256_loadu_pd(a), _mm256_loadu_pd(b), _mm256_loadu_pd(acc)));
        } else {
            for (int i = 0; i < lanes; ++i)
                if (predicate.get()[i * sizeof(Output)] != 0)
                    acc[i] = std::fma(a[i], b[i], acc[i]);
        }
    } else {
        genericfmla_dot<Input, Output>(destination, predicate, left, right);
    }
}

template<typename Output>
inline void avx2_fmad(regemu &destination, maskemu &predicate, regemu &right, regemu &addend) {
    if constexpr (std::is_same_v<Output, float> || std::is_same_v<Output, double>) {
        constexpr int lanes = 32 / sizeof(Output);
        auto *a = reinterpret_cast<Output *>(destination.get());
        const auto *b = reinterpret_cast<const Output *>(right.get());
        const auto *c = reinterpret_cast<const Output *>(addend.get());
        for (int i = 0; i < lanes; ++i)
            if (predicate.get()[i * sizeof(Output)] != 0)
                a[i] = std::fma(a[i], b[i], c[i]);
    } else {
        genericfmad<Output>(destination, predicate, right, addend);
    }
}

}

#undef FMLA_ZSP
#undef FMLA_ZSP_base
#define FMLA_ZSP(acc, pg, a, b) avx2_fmla<DEF_DOUBLE_AB, DEF_DOUBLE_C>(acc, pg, a, b)
#define FMLA_ZSP_base(acc, pg, a, b) FMLA_ZSP(acc, pg, a, b)
#undef FMAD_ZSP
#undef FMAD_ZSP_base
#define FMAD_ZSP(acc, pg, b, c) avx2_fmad<DEF_DOUBLE_C>(acc, pg, b, c)
#define FMAD_ZSP_base(acc, pg, b, c) FMAD_ZSP(acc, pg, b, c)

#endif
