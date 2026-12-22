#ifndef ONECOMPBLAS_H
#define ONECOMPBLAS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ONECOMPBLAS_SUCCESS = 0,
    ONECOMPBLAS_INVALID_VALUE,
    ONECOMPBLAS_NOT_SUPPORTED,
    ONECOMPBLAS_ALLOC_FAILED
} onecompblasStatus_t;

typedef enum {
    ONECOMPBLAS_OP_N = 0,
    ONECOMPBLAS_OP_T,
    ONECOMPBLAS_OP_C
} onecompblasOperation_t;

typedef enum {
    ONECOMPBLAS_R_8I = 0,
    ONECOMPBLAS_R_32I,
    ONECOMPBLAS_R_32F,
    ONECOMPBLAS_R_64F,
    ONECOMPBLAS_R_16F,
    ONECOMPBLAS_R_16BF /* IEEE bfloat16 bit pattern stored in uint16_t */
} onecompblasDataType_t;

/* Column-major C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i].
 * A, B and C are arrays of batch_count matrix pointers. Scalars have ctype.
 * See the README API section for supported types and argument constraints. */
onecompblasStatus_t onecompblasGemmBatchedEx(
    onecompblasOperation_t transa, onecompblasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *const A[], onecompblasDataType_t atype, int64_t lda,
    const void *const B[], onecompblasDataType_t btype, int64_t ldb,
    const void *beta, void *const C[], onecompblasDataType_t ctype, int64_t ldc,
    int64_t batch_count);

/* As above, with alpha, beta and accumulation specified by compute_type. */
onecompblasStatus_t onecompblasGemmBatchedExCompute(
    onecompblasOperation_t transa, onecompblasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *const A[], onecompblasDataType_t atype, int64_t lda,
    const void *const B[], onecompblasDataType_t btype, int64_t ldb,
    const void *beta, void *const C[], onecompblasDataType_t ctype, int64_t ldc,
    int64_t batch_count, onecompblasDataType_t compute_type);

typedef enum {
    ONECOMPBLAS_WEIGHT_SIGN1 = 0,
    ONECOMPBLAS_WEIGHT_GPTQ4
} onecompblasQuantizedWeightType_t;

/* X and Y are contiguous row-major [tokens, k] and [tokens, m]. SIGN1 is
 * row-major [m, k/8], MSB first. GPTQ4 is int32 [k/8, m], low nibble
 * first. GPTQ scales and restored zero points are [ceil(k/group_size), m].
 * weight_bytes is a byte count; parameter_count is an element count for
 * each of scales and zeros. Input and output have the same type; accumulation
 * is FP32. No buffers may overlap. See the README for argument constraints. */
onecompblasStatus_t onecompblasQuantizedLinear(
    onecompblasQuantizedWeightType_t format, int64_t m, int64_t tokens, int64_t k,
    const void *weight, uint64_t weight_bytes,
    const float *scales, const uint8_t *zeros, int64_t group_size,
    uint64_t parameter_count,
    const void *x, void *y, onecompblasDataType_t type);

/* As above, adding an optional FP32 bias[m] to the FP32 accumulator before
 * converting to the output type. Bias must not overlap any other buffer. */
onecompblasStatus_t onecompblasQuantizedLinearBias(
    onecompblasQuantizedWeightType_t format, int64_t m, int64_t tokens, int64_t k,
    const void *weight, uint64_t weight_bytes,
    const float *scales, const uint8_t *zeros, int64_t group_size,
    uint64_t parameter_count,
    const void *x, void *y, onecompblasDataType_t type, const float *bias);

#ifdef __cplusplus
}
#endif

#endif
