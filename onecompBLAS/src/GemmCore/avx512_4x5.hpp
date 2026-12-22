#ifndef ONECOMPBLAS_AVX512_4X5_HPP
#define ONECOMPBLAS_AVX512_4X5_HPP

#include <cstdint>

#define ONECOMPBLAS_AVX512_ZERO(z) \
    "vpxord %[" #z "], %[" #z "], %[" #z "]\n\t"

#define ONECOMPBLAS_AVX512_FMA_ROW(fma, a, c0, c1, c2, c3, c4) \
    fma " %%zmm22, %%zmm" #a ", %[" #c0 "]\n\t" \
    fma " %%zmm23, %%zmm" #a ", %[" #c1 "]\n\t" \
    fma " %%zmm24, %%zmm" #a ", %[" #c2 "]\n\t" \
    fma " %%zmm25, %%zmm" #a ", %[" #c3 "]\n\t" \
    fma " %%zmm26, %%zmm" #a ", %[" #c4 "]\n\t"

#define ONECOMPBLAS_AVX512_K_STEP(fma, broadcast, scale) \
    "vmovups 0(%[a]), %%zmm0\n\t" \
    "vmovups 64(%[a]), %%zmm1\n\t" \
    "vmovups 128(%[a]), %%zmm27\n\t" \
    "vmovups 192(%[a]), %%zmm28\n\t" \
    broadcast " (%[b0],%[p]," #scale "), %%zmm22\n\t" \
    broadcast " (%[b1],%[p]," #scale "), %%zmm23\n\t" \
    broadcast " (%[b2],%[p]," #scale "), %%zmm24\n\t" \
    broadcast " (%[b3],%[p]," #scale "), %%zmm25\n\t" \
    broadcast " (%[b4],%[p]," #scale "), %%zmm26\n\t" \
    ONECOMPBLAS_AVX512_FMA_ROW(fma, 0, z2, z3, z4, z5, z6) \
    ONECOMPBLAS_AVX512_FMA_ROW(fma, 1, z7, z8, z9, z10, z11) \
    ONECOMPBLAS_AVX512_FMA_ROW(fma, 27, z12, z13, z14, z15, z16) \
    ONECOMPBLAS_AVX512_FMA_ROW(fma, 28, z17, z18, z19, z20, z21) \
    "add $256, %[a]\n\t" \
    "inc %[p]\n\t"

#define ONECOMPBLAS_AVX512_OUT(z) [z] "=&v"(z)

// Early-clobber vector outputs keep the accumulators in ZMMs across all K steps.
#define ONECOMPBLAS_AVX512_4X5(fma, broadcast, scale) \
    { \
        auto remaining = k; \
        std::uintptr_t offset; \
        __asm__( \
            ONECOMPBLAS_AVX512_ZERO(z2) ONECOMPBLAS_AVX512_ZERO(z3) \
            ONECOMPBLAS_AVX512_ZERO(z4) ONECOMPBLAS_AVX512_ZERO(z5) \
            ONECOMPBLAS_AVX512_ZERO(z6) ONECOMPBLAS_AVX512_ZERO(z7) \
            ONECOMPBLAS_AVX512_ZERO(z8) ONECOMPBLAS_AVX512_ZERO(z9) \
            ONECOMPBLAS_AVX512_ZERO(z10) ONECOMPBLAS_AVX512_ZERO(z11) \
            ONECOMPBLAS_AVX512_ZERO(z12) ONECOMPBLAS_AVX512_ZERO(z13) \
            ONECOMPBLAS_AVX512_ZERO(z14) ONECOMPBLAS_AVX512_ZERO(z15) \
            ONECOMPBLAS_AVX512_ZERO(z16) ONECOMPBLAS_AVX512_ZERO(z17) \
            ONECOMPBLAS_AVX512_ZERO(z18) ONECOMPBLAS_AVX512_ZERO(z19) \
            ONECOMPBLAS_AVX512_ZERO(z20) ONECOMPBLAS_AVX512_ZERO(z21) \
            "xor %[p], %[p]\n\t" \
            "cmp $2, %[k]\n\t" \
            "jb 2f\n\t" \
            "1:\n\t" \
            ".rept 2\n\t" \
            ONECOMPBLAS_AVX512_K_STEP(fma, broadcast, scale) \
            ".endr\n\t" \
            "sub $2, %[k]\n\t" \
            "cmp $2, %[k]\n\t" \
            "jae 1b\n\t" \
            "2:\n\t" \
            "test %[k], %[k]\n\t" \
            "jz 3f\n\t" \
            ONECOMPBLAS_AVX512_K_STEP(fma, broadcast, scale) \
            "3:" \
            : [a] "+&r"(aa), [k] "+&r"(remaining), [p] "=&r"(offset), \
              ONECOMPBLAS_AVX512_OUT(z2), ONECOMPBLAS_AVX512_OUT(z3), \
              ONECOMPBLAS_AVX512_OUT(z4), ONECOMPBLAS_AVX512_OUT(z5), \
              ONECOMPBLAS_AVX512_OUT(z6), ONECOMPBLAS_AVX512_OUT(z7), \
              ONECOMPBLAS_AVX512_OUT(z8), ONECOMPBLAS_AVX512_OUT(z9), \
              ONECOMPBLAS_AVX512_OUT(z10), ONECOMPBLAS_AVX512_OUT(z11), \
              ONECOMPBLAS_AVX512_OUT(z12), ONECOMPBLAS_AVX512_OUT(z13), \
              ONECOMPBLAS_AVX512_OUT(z14), ONECOMPBLAS_AVX512_OUT(z15), \
              ONECOMPBLAS_AVX512_OUT(z16), ONECOMPBLAS_AVX512_OUT(z17), \
              ONECOMPBLAS_AVX512_OUT(z18), ONECOMPBLAS_AVX512_OUT(z19), \
              ONECOMPBLAS_AVX512_OUT(z20), ONECOMPBLAS_AVX512_OUT(z21) \
            : [b0] "r"(bs0), [b1] "r"(bs1), [b2] "r"(bs2), [b3] "r"(bs3), [b4] "r"(bs4) \
            : "cc", "memory", "zmm0", "zmm1", "zmm22", "zmm23", "zmm24", \
              "zmm25", "zmm26", "zmm27", "zmm28"); \
    }

#endif
