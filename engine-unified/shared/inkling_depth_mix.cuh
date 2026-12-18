#pragma once

#include <cuda_runtime.h>

namespace scream::inkling {

enum class DepthWeight { normalized_state, raw_state };

// A normalized-state weight multiplies an already RMS-normalized state.
// A raw-state weight incorporates that RMS factor into the softmax weight.
// Keep each path's division and multiplication order for its existing kernels.
template <DepthWeight State>
__device__ __forceinline__ void depth_weights(float* scores, int count, float maximum,
                                              float* weights, const float* inverse_norms = nullptr) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - maximum);
        sum += scores[i];
    }
    if constexpr (State == DepthWeight::raw_state) {
        const float inverse_sum = 1.0f / sum;
        for (int i = 0; i < count; ++i) weights[i] = scores[i] * inverse_sum * inverse_norms[i];
    } else {
        for (int i = 0; i < count; ++i) weights[i] = scores[i] / sum;
    }
}

}  // namespace scream::inkling
