#ifndef SCREAM_GATED_DELTA_RULE_CUH
#define SCREAM_GATED_DELTA_RULE_CUH

#include <cmath>

namespace scream::gdn {

// The split and layer kernels contract the state update differently. Keep
// both arithmetic orders, along with the caller's column partition.
enum class Math { expression, fused_decay };

template <Math M>
__device__ __forceinline__ float accumulate(float acc, float state, float input) {
    if constexpr (M == Math::fused_decay) return fmaf(state, input, acc);
    return acc + state * input;
}

template <Math M>
__device__ __forceinline__ float update(float state, float decay, float key, float delta) {
    if constexpr (M == Math::fused_decay) return fmaf(decay, state, key * delta);
    return decay * state + key * delta;
}

template <int Parts>
__device__ __forceinline__ float combine(const float (&sum)[Parts]) {
    static_assert(Parts == 1 || Parts == 4);
    if constexpr (Parts == 4) return (sum[0] + sum[1]) + (sum[2] + sum[3]);
    return sum[0];
}

template <Math M, int Parts = 1, int Rows, typename Key>
__device__ __forceinline__ float column_dot(const float (&state)[Rows], Key key) {
    static_assert(Rows % Parts == 0);
    float sum[Parts] = {};
#pragma unroll
    for (int row = 0; row < Rows; row += Parts)
#pragma unroll
        for (int lane = 0; lane < Parts; ++lane)
            sum[lane] = accumulate<M>(sum[lane], state[row + lane], key(row + lane));
    return combine(sum);
}

template <Math M, int Rows, typename Key>
__device__ __forceinline__ void advance(float (&state)[Rows], float decay, float delta, Key key) {
#pragma unroll
    for (int row = 0; row < Rows; ++row) state[row] = update<M>(state[row], decay, key(row), delta);
}

template <Math M, int Parts = 1, int Rows, typename Key, typename Query>
__device__ __forceinline__ float advance_and_project(float (&state)[Rows], float decay, float delta, Key key, Query query) {
    static_assert(Rows % Parts == 0);
    float sum[Parts] = {};
#pragma unroll
    for (int row = 0; row < Rows; row += Parts) {
#pragma unroll
        for (int lane = 0; lane < Parts; ++lane)
            state[row + lane] = update<M>(state[row + lane], decay, key(row + lane), delta);
#pragma unroll
        for (int lane = 0; lane < Parts; ++lane)
            sum[lane] = accumulate<M>(sum[lane], state[row + lane], query(row + lane));
    }
    return combine(sum);
}

__device__ __forceinline__ float residual(float value, float decay, float key_dot, float beta) {
    return (value - decay * key_dot) * beta;
}

}  // namespace scream::gdn

#endif  // SCREAM_GATED_DELTA_RULE_CUH
