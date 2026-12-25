#include "onecompblas/onecompblas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
uint16_t bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bits += 0x7fff + ((bits >> 16) & 1);
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_float(uint16_t x) {
    uint32_t bits = static_cast<uint32_t>(x) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool run_case(onecompblasQuantizedWeightType_t format, onecompblasDataType_t type,
              int64_t m, int64_t tokens, int64_t k) {
    const int64_t group_size = 13;
    const int64_t groups = (k + group_size - 1) / group_size;
    std::vector<uint8_t> sign(m * k / 8, 0), zeros(groups * m);
    std::vector<uint32_t> q4(k / 8 * m, 0);
    std::vector<float> scales(groups * m), input(tokens * k), expected(tokens * m, 0);
    for (int64_t i = 0; i < groups * m; ++i) {
        zeros[i] = static_cast<uint8_t>(i % 16);
        scales[i] = 0.03125f * (1 + i % 5);
#ifdef ONECOMPBLAS_TEST_X86
        if (type != ONECOMPBLAS_R_32F && format == ONECOMPBLAS_WEIGHT_GPTQ4)
            scales[i] *= 1.013f;
#endif
    }
    for (int64_t r = 0; r < m; ++r) {
        for (int64_t p = 0; p < k; ++p) {
            const auto v = static_cast<unsigned>((r * 7 + p * 3) % 16);
            if ((r * 29 + p * 13 + p * p * 3 + (p >> 1) + r * p * 5) % 17 < 8)
                sign[(r * k + p) / 8] |= 0x80u >> (p % 8);
            q4[(p / 8) * m + r] |= v << (4 * (p % 8));
        }
    }
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;

    std::vector<float> output(tokens * m);
    const void *xp = input.data();
    void *yp = output.data();
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
    std::vector<_Float16> half_x(tokens * k), half_y(tokens * m);
    std::vector<uint16_t> bf_x(tokens * k), bf_y(tokens * m);
    if (type == ONECOMPBLAS_R_16F) {
        for (size_t i = 0; i < input.size(); ++i) half_x[i] = static_cast<_Float16>(input[i]);
        xp = half_x.data(); yp = half_y.data();
    }
    if (type == ONECOMPBLAS_R_16BF) {
        for (size_t i = 0; i < input.size(); ++i) bf_x[i] = bf16(input[i]);
        xp = bf_x.data(); yp = bf_y.data();
    }
#endif
    for (int64_t j = 0; j < tokens; ++j) {
        for (int64_t r = 0; r < m; ++r) {
            for (int64_t p = 0; p < k; ++p) {
                const unsigned q = (q4[(p / 8) * m + r] >> (4 * (p % 8))) & 15;
                float w = format == ONECOMPBLAS_WEIGHT_SIGN1
                    ? ((sign[(r * k + p) / 8] & (0x80u >> (p % 8))) ? 1.0f : -1.0f)
                    : scales[(p / group_size) * m + r] *
                        (static_cast<float>(q) - zeros[(p / group_size) * m + r]);
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
                if (type == ONECOMPBLAS_R_16F) w = static_cast<float>(static_cast<_Float16>(w));
                if (type == ONECOMPBLAS_R_16BF) w = bf16_float(bf16(w));
#endif
                expected[j * m + r] += w * input[j * k + p];
            }
        }
    }
    const void *wp = format == ONECOMPBLAS_WEIGHT_SIGN1
        ? static_cast<const void *>(sign.data()) : static_cast<const void *>(q4.data());
    const size_t bytes = format == ONECOMPBLAS_WEIGHT_SIGN1 ? sign.size() : q4.size() * 4;
    auto status = onecompblasQuantizedLinear(format, m, tokens, k, wp, bytes,
        scales.data(), zeros.data(), group_size, scales.size(), xp, yp, type);
    if (status != ONECOMPBLAS_SUCCESS) {
        std::fprintf(stderr, "quantized linear failed: %d\n", status);
        return false;
    }
    for (size_t i = 0; i < output.size(); ++i) {
        float actual = output[i];
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
        if (type == ONECOMPBLAS_R_16F) actual = static_cast<float>(half_y[i]);
        if (type == ONECOMPBLAS_R_16BF) actual = bf16_float(bf_y[i]);
#endif
#ifdef ONECOMPBLAS_TEST_X86
        if (type == ONECOMPBLAS_R_16F) expected[i] = static_cast<float>(static_cast<_Float16>(expected[i]));
        if (type == ONECOMPBLAS_R_16BF) expected[i] = bf16_float(bf16(expected[i]));
#endif
        const float tolerance = type == ONECOMPBLAS_R_16BF ? 0.1f :
            (type == ONECOMPBLAS_R_16F ? 0.02f : 0.0001f);
        if (!(std::abs(actual - expected[i]) <= tolerance)) {
            std::fprintf(stderr, "format=%d type=%d index=%zu actual=%g expected=%g\n",
                format, type, i, actual, expected[i]);
            return false;
        }
    }
    return true;
}

bool test_sign_patterns(onecompblasDataType_t type) {
    constexpr int64_t m = 256, k = 8;
    std::vector<uint8_t> weight(m);
    std::vector<float> input(k * k, 0), output(k * m);
    for (int64_t row = 0; row < m; ++row) weight[row] = static_cast<uint8_t>(row);
    for (int64_t i = 0; i < k; ++i) input[i * k + i] = 1;
    const void *xp = input.data();
    void *yp = output.data();
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
    std::vector<_Float16> half_x(k * k), half_y(k * m);
    std::vector<uint16_t> bf_x(k * k), bf_y(k * m);
    if (type == ONECOMPBLAS_R_16F) {
        for (size_t i = 0; i < input.size(); ++i) half_x[i] = static_cast<_Float16>(input[i]);
        xp = half_x.data(); yp = half_y.data();
    }
    if (type == ONECOMPBLAS_R_16BF) {
        for (size_t i = 0; i < input.size(); ++i) bf_x[i] = bf16(input[i]);
        xp = bf_x.data(); yp = bf_y.data();
    }
#endif
    const auto status = onecompblasQuantizedLinear(ONECOMPBLAS_WEIGHT_SIGN1, m, k, k,
        weight.data(), weight.size(), nullptr, nullptr, 0, 0, xp, yp, type);
    if (status != ONECOMPBLAS_SUCCESS) return false;
    for (int64_t p = 0; p < k; ++p) {
        for (int64_t row = 0; row < m; ++row) {
            const auto idx = p * m + row;
            float value = output[idx];
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
            if (type == ONECOMPBLAS_R_16F) value = static_cast<float>(half_y[idx]);
            if (type == ONECOMPBLAS_R_16BF) value = bf16_float(bf_y[idx]);
#endif
            const float expected = (weight[row] & (0x80u >> p)) ? 1.0f : -1.0f;
            if (value != expected) {
                std::fprintf(stderr, "sign pattern=%ld bit=%ld type=%d actual=%g\n",
                             long(row), long(p), type, value);
                return false;
            }
        }
    }
    return true;
}

bool test_bias(onecompblasDataType_t type) {
    constexpr int64_t m = 273, tokens = 129, k = 16;
    std::vector<uint32_t> weight(k / 8 * m, 0x99999999u);
    std::vector<uint8_t> zeros(m, 8);
    std::vector<float> scales(m, 1.0f), bias(m), x(tokens * k, 4096.0f);
    std::vector<float> y(tokens * m);
    for (int64_t i = 0; i < m; ++i) bias[i] = -8192.0f + (i % 4) * 1024.0f;
    const void *xp = x.data();
    void *yp = y.data();
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
    std::vector<_Float16> half_x(tokens * k, static_cast<_Float16>(4096.0f));
    std::vector<_Float16> half_y(tokens * m);
    std::vector<uint16_t> bf_x(tokens * k, bf16(4096.0f)), bf_y(tokens * m);
    if (type == ONECOMPBLAS_R_16F) { xp = half_x.data(); yp = half_y.data(); }
    if (type == ONECOMPBLAS_R_16BF) { xp = bf_x.data(); yp = bf_y.data(); }
#endif
    const auto status = onecompblasQuantizedLinearBias(
        ONECOMPBLAS_WEIGHT_GPTQ4, m, tokens, k, weight.data(), weight.size() * sizeof(uint32_t),
        scales.data(), zeros.data(), k, scales.size(), xp, yp, type, bias.data());
    if (status != ONECOMPBLAS_SUCCESS) return false;
    for (int64_t i = 0; i < tokens * m; ++i) {
        float actual = y[i];
#if defined(ONECOMPBLAS_TEST_X86) || (defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2))
        if (type == ONECOMPBLAS_R_16F) actual = static_cast<float>(half_y[i]);
        if (type == ONECOMPBLAS_R_16BF) actual = bf16_float(bf_y[i]);
#endif
        if (actual != 65536.0f + bias[i % m]) {
            std::fprintf(stderr, "bias type=%d index=%ld actual=%g\n", type, long(i), actual);
            return false;
        }
    }
    return true;
}
}

int main() {
    if (!test_bias(ONECOMPBLAS_R_32F)) return 1;
    if (!test_sign_patterns(ONECOMPBLAS_R_32F)) return 1;
#ifdef ONECOMPBLAS_TEST_X86
    for (auto type : {ONECOMPBLAS_R_16F, ONECOMPBLAS_R_16BF}) {
        if (!test_bias(type)) return 1;
        if (!test_sign_patterns(type)) return 1;
        for (auto format : {ONECOMPBLAS_WEIGHT_SIGN1, ONECOMPBLAS_WEIGHT_GPTQ4}) {
            if (!run_case(format, type, 273, 1, 520) ||
                !run_case(format, type, 273, 129, 136))
                return 1;
        }
    }
#endif
#if defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)
    if (!test_bias(ONECOMPBLAS_R_16F)) return 1;
    if (!test_sign_patterns(ONECOMPBLAS_R_16F)) return 1;
#if defined(__ARM_FEATURE_SVE_BF16)
    if (!test_bias(ONECOMPBLAS_R_16BF)) return 1;
    if (!test_sign_patterns(ONECOMPBLAS_R_16BF)) return 1;
#endif
#endif
    for (auto format : {ONECOMPBLAS_WEIGHT_SIGN1, ONECOMPBLAS_WEIGHT_GPTQ4}) {
        for (auto shape : {8, 72, 136}) {
            if (!run_case(format, ONECOMPBLAS_R_32F, 79, 7, shape)) return 1;
#if defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)
            if (!run_case(format, ONECOMPBLAS_R_16F, 79, 7, shape)) return 1;
#if defined(__ARM_FEATURE_SVE_BF16)
            if (!run_case(format, ONECOMPBLAS_R_16BF, 79, 7, shape)) return 1;
#endif
#endif
        }
        if (!run_case(format, ONECOMPBLAS_R_32F, 27, 129, 72)) return 1;
#if defined(ONECOMPBLAS_TEST_SVE) && defined(__ARM_FEATURE_SVE2)
        if (!run_case(format, ONECOMPBLAS_R_16F, 27, 129, 72)) return 1;
#if defined(__ARM_FEATURE_SVE_BF16)
        if (!run_case(format, ONECOMPBLAS_R_16BF, 27, 129, 72)) return 1;
#endif
#endif
    }
    float x = 0, y = 0;
    uint8_t weight = 0;
    if (onecompblasQuantizedLinear(ONECOMPBLAS_WEIGHT_SIGN1, 1, 1, 7, &weight, 1,
        nullptr, nullptr, 0, 0, &x, &y, ONECOMPBLAS_R_32F) != ONECOMPBLAS_INVALID_VALUE)
        return 1;
    if (onecompblasQuantizedLinear(ONECOMPBLAS_WEIGHT_SIGN1, 2, 1, 8, &weight, 1,
        nullptr, nullptr, 0, 0, &x, &y, ONECOMPBLAS_R_32F) != ONECOMPBLAS_INVALID_VALUE)
        return 1;
    return 0;
}
