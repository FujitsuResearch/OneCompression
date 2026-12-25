#ifndef ONECOMPBLAS_KERNELS_HPP
#define ONECOMPBLAS_KERNELS_HPP

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "onecompblas/onecompblas.h"

using ONECOMPBLAS_SCHAR = signed char;
using ONECOMPBLAS_UCHAR = unsigned char;
struct onecompblaschar4 { signed char x, y, z, w; };
struct onecompblas_bfmmla {};
struct onecompblas_bfmlal {};

template<typename T>
constexpr bool onecompblas_float_input = std::is_same_v<T, float> || std::is_same_v<T, double>
#ifdef ONECOMPBLAS_USE_SVE
    || std::is_same_v<T, _Float16>
#endif
    ;

#include "asm/def_asm.h"

namespace onecompBLAS::cpu::utils {
constexpr int COMPUTE_SIMDROW_NUM_IN_GEMM = 4;

template<typename Index, typename T>
Index onecompblasGemmBatchedEx_SIMDLENGTH() {
    Index length;
    if constexpr (sizeof(T) == 1) { CNT_1B(length); }
#ifdef ONECOMPBLAS_USE_SVE
    else if constexpr (sizeof(T) == 2) { CNT_2B(length); }
#endif
    else if constexpr (sizeof(T) == 4) { CNT_4B(length); }
    else { CNT_8B(length); }
    return length;
}
}

#include "ACopy/Xgemm_ACopy_selector.hpp"
#include "BCopy/Xgemm_BCopy_selector.hpp"
#include "CScale/Xgemm_CScale_selector.hpp"
#include "GemmCore/Xgemm_CoreKernel_selector.hpp"

#endif
