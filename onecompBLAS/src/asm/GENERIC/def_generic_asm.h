/***************************************************************************
Copyright 2024 RIKEN
Copyright 2024 FUJITSU limited
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the
      distribution.
   3. Neither the name of the OpenBLAS project nor the names of
      its contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/

#ifndef __DEF_GENERIC_ASM_INLINE
#define __DEF_GENERIC_ASM_INLINE
//#include <arm_sve.h>

#ifdef ONECOMPBLAS_USE_AVX2
constexpr int __ONECOMPBLAS_GENERIC_SIMD_BITS=256;
#else
constexpr int __ONECOMPBLAS_GENERIC_SIMD_BITS=512;
#endif

template<typename INDEXINT>
static void  CNT_1B(INDEXINT& x){
  x=(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/1;
}
template<typename INDEXINT>
static void  CNT_2B(INDEXINT& x){
  x=(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/2;
}
template<typename INDEXINT>
static void  CNT_4B(INDEXINT& x){
  x=(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/4;
}
template<typename INDEXINT>
static void  CNT_8B(INDEXINT& x){
  x=(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/8;
}


static int svcntb(){
  return (__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/1;
}
static int svcnth(){
  return (__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/2;
}
static int svcntw(){
  return (__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/4;
}
static int svcntd(){
  return (__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/8;
}

template<typename DEF_DOUBLE_C>
int svcnt(){
    int  retval;

    if constexpr (sizeof(DEF_DOUBLE_C)==1)
        retval = svcntb();
    else if constexpr (sizeof(DEF_DOUBLE_C)==2)
        retval = svcnth();
    else if constexpr (sizeof(DEF_DOUBLE_C)==4)
        retval = svcntw();
    else if constexpr (sizeof(DEF_DOUBLE_C)==8)
        retval = svcntd();
    else
        retval=0;
    return retval;
}

class regemu{
  double reg[(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/sizeof(double)];
  public:
  template<typename DEF_DOUBLE_C>
  void set(DEF_DOUBLE_C val){
    constexpr int LOOP_NUM=(__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__)/sizeof(DEF_DOUBLE_C);
    DEF_DOUBLE_C* reg_p=(DEF_DOUBLE_C*)reg;
    //std::cout << "regemu set" << std::endl;
    for(int i=0;i<LOOP_NUM;i++){
      reg_p[i]=(DEF_DOUBLE_C)val;
      //std::cout << reg_p[i] << std::endl;
    }
    //std::cout << "regemu set end" << std::endl;
  }

  double* get(){
    return &reg[0];
  }
};

class maskemu{
  int pg [__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__];
  public:
  template<typename DEF_DOUBLE_C>
  void ptrue(){
    for(int i=0;i<__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__; i+=sizeof(DEF_DOUBLE_C)){
      pg[i]=1;
    }
  }

  template<typename DEF_DOUBLE_C>
  void whilelt(int op1, int op2){
    //std::cout << "maskemu whilelt" << std::endl;
    for(int i=0;i<__ONECOMPBLAS_GENERIC_SIMD_BITS/__CHAR_BIT__; i+=sizeof(DEF_DOUBLE_C)){
      if(op1+i/sizeof(DEF_DOUBLE_C)<op2){
        pg[i]=1;
      }else{
        pg[i]=0;
      }
      //std::cout << pg[i] << std::endl;
    }
    //std::cout << "maskemu whilelt end" << std::endl;
  }

  int* get(){
    return &pg[0];
  }
};




static thread_local regemu z0;
static thread_local regemu z1;
static thread_local regemu z2;
static thread_local regemu z3;
static thread_local regemu z4;
static thread_local regemu z5;
static thread_local regemu z6;
static thread_local regemu z7;
static thread_local regemu z8;
static thread_local regemu z9;
static thread_local regemu z10;
static thread_local regemu z11;
static thread_local regemu z12;
static thread_local regemu z13;
static thread_local regemu z14;
static thread_local regemu z15;
static thread_local regemu z16;
static thread_local regemu z17;
static thread_local regemu z18;
static thread_local regemu z19;
static thread_local regemu z20;
static thread_local regemu z21;
static thread_local regemu z22;
static thread_local regemu z23;
static thread_local regemu z24;
static thread_local regemu z25;
static thread_local regemu z26;
static thread_local regemu z27;
static thread_local regemu z28;
static thread_local regemu z29;
static thread_local regemu z30;
static thread_local regemu z31;
static thread_local regemu z32;

static thread_local maskemu p0;
static thread_local maskemu p1;
static thread_local maskemu p2;
static thread_local maskemu p3;
static thread_local maskemu p4;
static thread_local maskemu p5;
static thread_local maskemu p6;
static thread_local maskemu p7;
static thread_local maskemu p8;
static thread_local maskemu p9;
static thread_local maskemu p10;
static thread_local maskemu p11;
static thread_local maskemu p12;
static thread_local maskemu p13;
static thread_local maskemu p14;
static thread_local maskemu p15;

#define PRFM_XI(prfop,x,i)  /**/

#define PRFM_XXLSL3(prfop,x,i)  /**/

/*NOT USED*/
#define CNTW_X(x)  /**/

#define NOP  /**/

#define DUP_ZSI(Z,X) DUP_ZSI_base(Z,X)
#define DUP_ZSI_base(Z,X) \
{\
  Z.set(X);\
}
#define PLDL1KEEP 0
#define PLDL1STRM 1
#define PLDL2KEEP 2
#define PLDL2STRM 3
#define PLDL3KEEP 4
#define PLDL3STRM 5
#define PSTL1KEEP 8
#define PSTL1STRM 9
#define PSTL2KEEP 10
#define PSTL2STRM 11
#define PSTL3KEEP 12
#define PSTL3STRM 13

#include "def_generic_asm_float.h"
#include "def_generic_asm_predicate.h"
#include "def_generic_acle.hpp"


#endif   /* __DEF_GENERIC_ASM_INLINE */
