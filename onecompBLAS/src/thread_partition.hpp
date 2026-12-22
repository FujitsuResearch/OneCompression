#ifndef ONECOMPBLAS_THREAD_PARTITION_HPP
#define ONECOMPBLAS_THREAD_PARTITION_HPP

#include <atomic>
#include <thread>
#include <vector>
#if defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace onecompblas {

struct ThreadGroup {
    int leader;
    int size;
    int local_rank;
    int first_rank;
};

#ifndef ONECOMPBLAS_NUMA_GROUP_SIZE
#define ONECOMPBLAS_NUMA_GROUP_SIZE 8
#endif
constexpr int max_numa_group_size = ONECOMPBLAS_NUMA_GROUP_SIZE;

inline int numa_ordered_rank(int thread, int threads, const int *nodes) {
    int rank = 0;
    for (int i = 0; i < threads; ++i) {
        if (nodes[i] < 0) return thread;
        if (nodes[i] < nodes[thread] || (nodes[i] == nodes[thread] && i < thread))
            ++rank;
    }
    return rank;
}

inline ThreadGroup numa_group(int thread, int threads, const int *nodes) {
    ThreadGroup group{thread, 0, 0, 0};
    for (int i = 0; i < threads; ++i) {
        if (nodes[i] == nodes[thread]) {
            if (group.size == 0) group.leader = i;
            ++group.size;
            if (i < thread) ++group.local_rank;
        } else if (nodes[i] < nodes[thread]) {
            ++group.first_rank;
        }
    }
    const int subgroups = (group.size + max_numa_group_size - 1) / max_numa_group_size;
    const int base = group.size / subgroups;
    const int extra = group.size % subgroups;
    const int node_rank = group.local_rank;
    int start = 0;
    for (int i = 0; i < subgroups; ++i) {
        const int size = base + (i < extra ? 1 : 0);
        if (node_rank < start + size) {
            group.first_rank += start;
            group.size = size;
            group.local_rank = node_rank - start;
            break;
        }
        start += size;
    }
    int node_index = 0;
    for (int i = 0; i < threads; ++i) {
        if (nodes[i] == nodes[thread] && node_index++ == start) {
            group.leader = i;
            break;
        }
    }
    return group;
}

class alignas(64) GroupBarrier {
    std::atomic<unsigned> arrivals{0};
    std::atomic<unsigned> generation{0};

public:
    void wait(unsigned participants) {
        const unsigned current = generation.load(std::memory_order_acquire);
        if (arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == participants) {
            // The final arrival publishes all participants' writes for this generation.
            arrivals.store(0, std::memory_order_relaxed);
            generation.store(current + 1, std::memory_order_release);
        } else {
            unsigned spins = 0;
            while (generation.load(std::memory_order_acquire) == current) {
#if defined(__i386__) || defined(__x86_64__)
                _mm_pause();
#endif
                if (++spins == 1024) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }
};

template<typename Output>
struct GroupWorkspace {
    std::vector<Output> a;
    GroupBarrier barrier;
};

}

#endif
