#ifndef __DEF_AVX512_ASM_INLINE
#define __DEF_AVX512_ASM_INLINE

#include "../GENERIC/def_generic_asm.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace onecompBLAS {
namespace cpu {
namespace utils {

template<typename DEF_DOUBLE_C>
inline std::uint64_t avx512_mask_bits(maskemu& predicate)
{
    const int* lanes = predicate.get();
    constexpr int lane_count = 64 / sizeof(DEF_DOUBLE_C);
    std::uint64_t mask = 0;
    for (int lane = 0; lane < lane_count; ++lane) {
        if (lanes[lane * sizeof(DEF_DOUBLE_C)] != 0) {
            mask |= std::uint64_t{1} << lane;
        }
    }
    return mask;
}

template<typename DEF_DOUBLE_C>
inline void avx512_dup(regemu& destination, int value)
{
    if constexpr (std::is_same_v<DEF_DOUBLE_C, float>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(_mm512_set1_ps(static_cast<float>(value))));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_C, double>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(_mm512_set1_pd(static_cast<double>(value))));
    } else {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_set1_epi32(value));
    }
}

template<typename DEF_DOUBLE_C>
inline void avx512_load(regemu& destination, maskemu& predicate, const DEF_DOUBLE_C* source, int imm)
{
    const DEF_DOUBLE_C* address = source + imm * svcnt<DEF_DOUBLE_C>();
    const std::uint64_t bits = avx512_mask_bits<DEF_DOUBLE_C>(predicate);
    if constexpr (std::is_same_v<DEF_DOUBLE_C, float>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(_mm512_maskz_loadu_ps(static_cast<__mmask16>(bits), address)));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_C, double>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(_mm512_maskz_loadu_pd(static_cast<__mmask8>(bits), address)));
    } else {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_maskz_loadu_epi32(static_cast<__mmask16>(bits), address));
    }
}

template<typename DEF_DOUBLE_C>
inline void avx512_load_replicate(regemu& destination, maskemu& predicate, const DEF_DOUBLE_C* source, int imm)
{
    const DEF_DOUBLE_C value = source[imm / sizeof(DEF_DOUBLE_C)];
    const std::uint64_t bits = avx512_mask_bits<DEF_DOUBLE_C>(predicate);
    if constexpr (std::is_same_v<DEF_DOUBLE_C, float>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(
                _mm512_maskz_mov_ps(static_cast<__mmask16>(bits), _mm512_set1_ps(value))));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_C, double>) {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(
                _mm512_maskz_mov_pd(static_cast<__mmask8>(bits), _mm512_set1_pd(value))));
    } else {
        _mm512_storeu_si512(
            destination.get(),
            _mm512_maskz_mov_epi32(static_cast<__mmask16>(bits), _mm512_set1_epi32(value)));
    }
}

template<typename DEF_DOUBLE_C>
inline void avx512_store(regemu& source, maskemu& predicate, DEF_DOUBLE_C* destination, int imm)
{
    DEF_DOUBLE_C* address = destination + imm * svcnt<DEF_DOUBLE_C>();
    const std::uint64_t bits = avx512_mask_bits<DEF_DOUBLE_C>(predicate);
    if constexpr (std::is_same_v<DEF_DOUBLE_C, float>) {
        _mm512_mask_storeu_ps(
            address, static_cast<__mmask16>(bits),
            _mm512_castsi512_ps(_mm512_loadu_si512(source.get())));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_C, double>) {
        _mm512_mask_storeu_pd(
            address, static_cast<__mmask8>(bits),
            _mm512_castsi512_pd(_mm512_loadu_si512(source.get())));
    } else {
        _mm512_mask_storeu_epi32(
            address, static_cast<__mmask16>(bits),
            _mm512_loadu_si512(source.get()));
    }
}

template<typename DEF_DOUBLE_AB, typename DEF_DOUBLE_C>
inline void avx512_fmla(regemu& destination, maskemu& predicate, regemu& left, regemu& right)
{
    if constexpr (std::is_same_v<DEF_DOUBLE_AB, float> && std::is_same_v<DEF_DOUBLE_C, float>) {
        const __mmask16 mask = static_cast<__mmask16>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512 acc = _mm512_castsi512_ps(_mm512_loadu_si512(destination.get()));
        const __m512 a = _mm512_castsi512_ps(_mm512_loadu_si512(left.get()));
        const __m512 b = _mm512_castsi512_ps(_mm512_loadu_si512(right.get()));
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(_mm512_mask3_fmadd_ps(a, b, acc, mask)));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_AB, double> && std::is_same_v<DEF_DOUBLE_C, double>) {
        const __mmask8 mask = static_cast<__mmask8>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512d acc = _mm512_castsi512_pd(_mm512_loadu_si512(destination.get()));
        const __m512d a = _mm512_castsi512_pd(_mm512_loadu_si512(left.get()));
        const __m512d b = _mm512_castsi512_pd(_mm512_loadu_si512(right.get()));
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(_mm512_mask3_fmadd_pd(a, b, acc, mask)));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_AB, ONECOMPBLAS_SCHAR> && std::is_same_v<DEF_DOUBLE_C, int>) {
#if defined(__AVX512VNNI__)
        const __mmask16 mask = static_cast<__mmask16>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512i acc = _mm512_loadu_si512(destination.get());
        const __m512i a = _mm512_loadu_si512(left.get());
        const __m512i b = _mm512_loadu_si512(right.get());
        const __m512i a_unsigned = _mm512_xor_si512(a, _mm512_set1_epi32(static_cast<int>(0x80808080u)));
        const __m512i ones = _mm512_set1_epi32(0x01010101);
        const __m512i dot = _mm512_mask_dpbusd_epi32(acc, mask, a_unsigned, b);
        const __m512i correction = _mm512_slli_epi32(
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, b), 7);
        _mm512_storeu_si512(
            destination.get(), _mm512_mask_sub_epi32(dot, mask, dot, correction));
#else
        genericfmla_dot<DEF_DOUBLE_AB, DEF_DOUBLE_C>(destination, predicate, left, right);
#endif
    } else {
        genericfmla_dot<DEF_DOUBLE_AB, DEF_DOUBLE_C>(destination, predicate, left, right);
    }
}

template<typename DEF_DOUBLE_AB, typename DEF_DOUBLE_C>
inline void avx512_fmad(regemu& destination, maskemu& predicate, regemu& right, regemu& addend)
{
    if constexpr (std::is_same_v<DEF_DOUBLE_AB, float> && std::is_same_v<DEF_DOUBLE_C, float>) {
        const __mmask16 mask = static_cast<__mmask16>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512 current = _mm512_castsi512_ps(_mm512_loadu_si512(destination.get()));
        const __m512 multiplier = _mm512_castsi512_ps(_mm512_loadu_si512(right.get()));
        const __m512 sum = _mm512_castsi512_ps(_mm512_loadu_si512(addend.get()));
        const __m512 result = _mm512_mask3_fmadd_ps(current, multiplier, sum, mask);
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(_mm512_mask_mov_ps(current, mask, result)));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_AB, double> && std::is_same_v<DEF_DOUBLE_C, double>) {
        const __mmask8 mask = static_cast<__mmask8>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512d current = _mm512_castsi512_pd(_mm512_loadu_si512(destination.get()));
        const __m512d multiplier = _mm512_castsi512_pd(_mm512_loadu_si512(right.get()));
        const __m512d sum = _mm512_castsi512_pd(_mm512_loadu_si512(addend.get()));
        const __m512d result = _mm512_mask3_fmadd_pd(current, multiplier, sum, mask);
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(_mm512_mask_mov_pd(current, mask, result)));
    } else {
        genericfmad<DEF_DOUBLE_C>(destination, predicate, right, addend);
    }
}

template<typename DEF_DOUBLE_AB, typename DEF_DOUBLE_C>
inline void avx512_fmul(regemu& destination, maskemu& predicate, regemu& right)
{
    if constexpr (std::is_same_v<DEF_DOUBLE_AB, float> && std::is_same_v<DEF_DOUBLE_C, float>) {
        const __mmask16 mask = static_cast<__mmask16>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512 current = _mm512_castsi512_ps(_mm512_loadu_si512(destination.get()));
        const __m512 multiplier = _mm512_castsi512_ps(_mm512_loadu_si512(right.get()));
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castps_si512(_mm512_mask_mul_ps(current, mask, current, multiplier)));
    } else if constexpr (std::is_same_v<DEF_DOUBLE_AB, double> && std::is_same_v<DEF_DOUBLE_C, double>) {
        const __mmask8 mask = static_cast<__mmask8>(avx512_mask_bits<DEF_DOUBLE_C>(predicate));
        const __m512d current = _mm512_castsi512_pd(_mm512_loadu_si512(destination.get()));
        const __m512d multiplier = _mm512_castsi512_pd(_mm512_loadu_si512(right.get()));
        _mm512_storeu_si512(
            destination.get(),
            _mm512_castpd_si512(_mm512_mask_mul_pd(current, mask, current, multiplier)));
    } else {
        genericfmul<DEF_DOUBLE_C>(destination, predicate, right);
    }
}

template<typename T>
struct avx512_register;

template<>
struct avx512_register<float> { using type = __m512; };

template<>
struct avx512_register<double> { using type = __m512d; };

template<>
struct avx512_register<int> { using type = __m512i; };

template<typename T>
using avx512_register_t = typename avx512_register<T>::type;

struct avx512_predicate {
    __mmask16 bits;

    template<typename T>
    void ptrue() {
        bits = sizeof(T) == 8 ? 0xff : 0xffff;
    }

    template<typename T, typename Index>
    void whilelt(Index first, Index last) {
        constexpr Index lanes = 64 / sizeof(T);
        const Index count = first >= last ? 0 : std::min(lanes, last - first);
        bits = static_cast<__mmask16>((std::uint32_t{1} << count) - 1);
    }
};

template<typename T>
inline void avx512_dup(avx512_register_t<T>& destination, int value)
{
    if constexpr (std::is_same_v<T, float>)
        destination = _mm512_set1_ps(static_cast<float>(value));
    else if constexpr (std::is_same_v<T, double>)
        destination = _mm512_set1_pd(static_cast<double>(value));
    else
        destination = _mm512_set1_epi32(value);
}

template<typename T>
inline void avx512_load(avx512_register_t<T>& destination, avx512_predicate& predicate,
                        const T* source, int imm)
{
    const T* address = source + imm * svcnt<T>();
    if constexpr (std::is_same_v<T, float>)
        destination = _mm512_maskz_loadu_ps(predicate.bits, address);
    else if constexpr (std::is_same_v<T, double>)
        destination = _mm512_maskz_loadu_pd(static_cast<__mmask8>(predicate.bits), address);
    else
        destination = _mm512_maskz_loadu_epi32(predicate.bits, address);
}

template<typename T>
inline void avx512_load_replicate(avx512_register_t<T>& destination, avx512_predicate& predicate,
                                  const T* source, int imm)
{
    const T value = source[imm / sizeof(T)];
    if constexpr (std::is_same_v<T, float>)
        destination = _mm512_maskz_mov_ps(predicate.bits, _mm512_set1_ps(value));
    else if constexpr (std::is_same_v<T, double>)
        destination = _mm512_maskz_mov_pd(static_cast<__mmask8>(predicate.bits), _mm512_set1_pd(value));
    else
        destination = _mm512_maskz_mov_epi32(predicate.bits, _mm512_set1_epi32(value));
}

template<typename T>
inline void avx512_store(avx512_register_t<T>& source, avx512_predicate& predicate,
                         T* destination, int imm)
{
    T* address = destination + imm * svcnt<T>();
    if constexpr (std::is_same_v<T, float>)
        _mm512_mask_storeu_ps(address, predicate.bits, source);
    else if constexpr (std::is_same_v<T, double>)
        _mm512_mask_storeu_pd(address, static_cast<__mmask8>(predicate.bits), source);
    else
        _mm512_mask_storeu_epi32(address, predicate.bits, source);
}

template<typename Input, typename Output>
inline void avx512_fmla(avx512_register_t<Output>& destination, avx512_predicate& predicate,
                        avx512_register_t<Output>& left, avx512_register_t<Output>& right)
{
    if constexpr (std::is_same_v<Input, float> && std::is_same_v<Output, float>) {
        if (predicate.bits == 0xffff)
            __asm__("vfmadd231ps %2, %1, %0"
                    : "+v"(destination) : "v"(left), "v"(right));
        else
            __asm__("vfmadd231ps %2, %1, %0%{%3%}"
                    : "+v"(destination) : "v"(left), "v"(right), "Yk"(predicate.bits));
    } else if constexpr (std::is_same_v<Input, double> && std::is_same_v<Output, double>) {
        if (predicate.bits == 0xff)
            __asm__("vfmadd231pd %2, %1, %0"
                    : "+v"(destination) : "v"(left), "v"(right));
        else
            __asm__("vfmadd231pd %2, %1, %0%{%3%}"
                    : "+v"(destination) : "v"(left), "v"(right), "Yk"(predicate.bits));
    } else {
        static_assert(std::is_same_v<Input, ONECOMPBLAS_SCHAR> && std::is_same_v<Output, int>);
#if defined(__AVXVNNIINT8__) && defined(ONECOMPBLAS_EXPERIMENTAL_AVXVNNIINT8)
        __m256i low = _mm512_castsi512_si256(destination);
        __m256i high = _mm512_extracti64x4_epi64(destination, 1);
        const __m256i left_low = _mm512_castsi512_si256(left);
        const __m256i left_high = _mm512_extracti64x4_epi64(left, 1);
        const __m256i right_low = _mm512_castsi512_si256(right);
        const __m256i right_high = _mm512_extracti64x4_epi64(right, 1);
        __asm__("vpdpbssd %2, %1, %0" : "+x"(low) : "x"(left_low), "x"(right_low));
        __asm__("vpdpbssd %2, %1, %0" : "+x"(high) : "x"(left_high), "x"(right_high));
        const __m512i result = _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
        destination = _mm512_mask_mov_epi32(destination, predicate.bits, result);
#else
        const __m512i a_unsigned = _mm512_xor_si512(left, _mm512_set1_epi32(static_cast<int>(0x80808080u)));
        const __m512i ones = _mm512_set1_epi32(0x01010101);
        __m512i dot = destination;
        if (predicate.bits == 0xffff)
            __asm__("vpdpbusd %2, %1, %0" : "+v"(dot) : "v"(a_unsigned), "v"(right));
        else
            __asm__("vpdpbusd %2, %1, %0%{%3%}"
                    : "+v"(dot) : "v"(a_unsigned), "v"(right), "Yk"(predicate.bits));
        const __m512i correction = _mm512_slli_epi32(
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, right), 7);
        destination = _mm512_mask_sub_epi32(dot, predicate.bits, dot, correction);
#endif
    }
}

template<typename Input, typename Output>
inline void avx512_fmad(avx512_register_t<Output>& destination, avx512_predicate& predicate,
                        avx512_register_t<Output>& right, avx512_register_t<Output>& addend)
{
    if constexpr (std::is_same_v<Input, float> && std::is_same_v<Output, float>) {
        const __m512 result = _mm512_mask3_fmadd_ps(destination, right, addend, predicate.bits);
        destination = _mm512_mask_mov_ps(destination, predicate.bits, result);
    } else if constexpr (std::is_same_v<Input, double> && std::is_same_v<Output, double>) {
        const __mmask8 mask = static_cast<__mmask8>(predicate.bits);
        const __m512d result = _mm512_mask3_fmadd_pd(destination, right, addend, mask);
        destination = _mm512_mask_mov_pd(destination, mask, result);
    } else {
        static_assert(std::is_same_v<Input, ONECOMPBLAS_SCHAR> && std::is_same_v<Output, int>);
        destination = _mm512_mask_add_epi32(destination, predicate.bits,
                                           _mm512_mullo_epi32(destination, right), addend);
    }
}

}
}
}

#undef DUP_ZSI
#define DUP_ZSI(Z,X) avx512_dup<DEF_DOUBLE_C>(Z, X)

#undef LD1W_ZXI
#undef LD1W_ZXI_base
#define LD1W_ZXI(zt,pg,x1,imm) avx512_load<DEF_DOUBLE_C>(zt,pg,x1,imm)
#define LD1W_ZXI_base(zt,pg,x1,imm) avx512_load<DEF_DOUBLE_C>(zt,pg,x1,imm)

#undef LD1RW_ZXI
#undef LD1RW_ZXI_base
#define LD1RW_ZXI(zt,pg,x1,imm) avx512_load_replicate<DEF_DOUBLE_C>(zt,pg,x1,imm)
#define LD1RW_ZXI_base(zt,pg,x1,imm) avx512_load_replicate<DEF_DOUBLE_C>(zt,pg,x1,imm)

#undef ST1W_ZXI
#undef ST1W_ZXI_base
#define ST1W_ZXI(zt,pg,x1,imm) avx512_store<DEF_DOUBLE_C>(zt,pg,x1,imm)
#define ST1W_ZXI_base(zt,pg,x1,imm) avx512_store<DEF_DOUBLE_C>(zt,pg,x1,imm)

#undef FMLA_ZSP
#undef FMLA_ZSP_base
#define FMLA_ZSP(zds3,pg,zs1,zs2) avx512_fmla<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds3,pg,zs1,zs2)
#define FMLA_ZSP_base(zds3,pg,zs1,zs2) avx512_fmla<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds3,pg,zs1,zs2)

#undef FMAD_ZSP
#undef FMAD_ZSP_base
#define FMAD_ZSP(zds1,pg,zs2,zs3) avx512_fmad<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds1,pg,zs2,zs3)
#define FMAD_ZSP_base(zds1,pg,zs2,zs3) avx512_fmad<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds1,pg,zs2,zs3)

#undef FMUL_ZSP
#undef FMUL_ZSP_base
#define FMUL_ZSP(zds1,pg,zs2) avx512_fmul<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds1,pg,zs2)
#define FMUL_ZSP_base(zds1,pg,zs2) avx512_fmul<DEF_DOUBLE_AB,DEF_DOUBLE_C>(zds1,pg,zs2)

#endif
