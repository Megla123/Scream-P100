#ifndef SCREAM_MOE_ROUTER_CUH
#define SCREAM_MOE_ROUTER_CUH

#include <cmath>

namespace scream::moe {

__device__ __forceinline__ bool ranks_before(float score, int expert, float other_score, int other_expert) {
    return score > other_score || (score == other_score && expert < other_expert);
}

// All lanes receive the winner. Some routers rank a corrected score but
// normalize the accompanying, uncorrected value.
template <bool WithValue>
__device__ __forceinline__ void warp_best(float& score, int& expert, float& value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_score = __shfl_xor_sync(0xffffffffu, score, offset, 32);
        float other_value = 0.0f;
        if constexpr (WithValue) other_value = __shfl_xor_sync(0xffffffffu, value, offset, 32);
        const int other_expert = __shfl_xor_sync(0xffffffffu, expert, offset, 32);
        if (ranks_before(other_score, other_expert, score, expert)) {
            score = other_score;
            expert = other_expert;
            if constexpr (WithValue) value = other_value;
        }
    }
}

__device__ __forceinline__ float inkling_probability(float logit) {
    return 1.0f / (1.0f + expf(-logit));
}

__device__ __forceinline__ float inkling_mass(float sum) {
    return sum + 1e-20f;
}

// Sort the shared arrays from all lanes, including surplus projection lanes.
// Each kernel retains its original weight and job writeback.
template <int Experts, bool ExtraThreads = false>
__device__ __forceinline__ void sort_inkling_experts(int e, float* scores, int* ids) {
    static_assert(Experts > 0 && (Experts & (Experts - 1)) == 0);
    __syncthreads();
    for (int size = 2; size <= Experts; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int peer = e ^ stride;
            if ((!ExtraThreads || e < Experts) && peer > e) {
                const bool descending = (e & size) == 0;
                const float a = scores[e], b = scores[peer];
                const int a_id = ids[e], b_id = ids[peer];
                // Keep the compare and swap in one predicate for Pascal.
                const bool a_first = a > b || (a == b && a_id < b_id);
                if (descending ? !a_first : a_first) {
                    scores[e] = b;
                    scores[peer] = a;
                    ids[e] = b_id;
                    ids[peer] = a_id;
                }
            }
            __syncthreads();
        }
}

}  // namespace scream::moe

#endif  // SCREAM_MOE_ROUTER_CUH
