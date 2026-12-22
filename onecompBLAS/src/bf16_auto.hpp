#ifndef ONECOMPBLAS_BF16_AUTO_HPP
#define ONECOMPBLAS_BF16_AUTO_HPP

#include <algorithm>
#include <cstdint>

namespace onecompblas {

enum class Bf16Kernel { bfdot, bfmlal, bfmmla };

struct Bf16Plan {
    int64_t block_m;
    int64_t block_n;
    int64_t block_k;
    Bf16Kernel kernel;
};

inline Bf16Plan bf16_plan(int64_t m, int64_t n, int64_t k, uint64_t l2_bytes,
                          int64_t row_groups, int64_t col_groups) {
    const int64_t worker_m = m / row_groups, worker_n = n / col_groups;
    const Bf16Kernel kernel = k < 4 ? Bf16Kernel::bfmlal :
        std::min(worker_m, worker_n) >= 32 ? Bf16Kernel::bfmmla : Bf16Kernel::bfdot;
    const int64_t block_m = worker_m > 64 && worker_m <= 128 ? 128 : 64;
    const int64_t block_n = l2_bytes >= 2 * 1024 * 1024 ? 256 : 128;
    const uint64_t budget = l2_bytes / 2;
    const uint64_t bytes_per_k = 2 * (block_m + block_n);
    const int64_t block_k = std::max<int64_t>(64, std::min<uint64_t>(512, budget / bytes_per_k) / 4 * 4);
    return {block_m, block_n, block_k, kernel};
}

}
#endif
