#ifndef DEF_ASM_HPP
#define DEF_ASM_HPP


#if defined(ONECOMPBLAS_USE_SVE)
#include"./SVE/def_sve_asm.h"

#elif defined(ONECOMPBLAS_USE_AVX512)
#include"./AVX512/def_avx512_asm.h"

#elif defined(ONECOMPBLAS_USE_AVX2)
#include "./AVX2/def_avx2_asm.h"

#else
#include"./GENERIC/def_generic_asm.h"
#endif

#endif