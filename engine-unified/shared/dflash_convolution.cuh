#pragma once

#include <cmath>
#include <cstddef>

namespace scream::dflash {

enum class TapArithmetic { product, fused };

__device__ __forceinline__ float fused_tap(const float* x, const float* dynamic, const float* base,
                                          int row, int channel, int width, int group, int dynamic_stride,
                                          int tap, int groups, float value) {
    const float coefficient = base[tap * width + channel]
        + dynamic[static_cast<std::size_t>(row) * dynamic_stride + tap * groups + channel / group];
    return fmaf(coefficient, x[static_cast<std::size_t>(row - tap) * width + channel], value);
}

// Each output row has its own projected coefficients. Each coefficient
// applies to one channel group. The first row has only the current tap.
template <TapArithmetic arithmetic>
__device__ __forceinline__ float convolution(const float* x, const float* dynamic, const float* base,
                                             int row, int channel, int width, int group, int dynamic_stride) {
    if constexpr (arithmetic == TapArithmetic::fused) {
        // Keep the per-tap loop and offsets used by Strata's fused quantizers.
        const int groups = width / group;
        float value = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 2; ++tap) {
            if (row - tap < 0) continue;
            value = fused_tap(x, dynamic, base, row, channel, width, group, dynamic_stride, tap, groups, value);
        }
        return value;
    } else {
        const auto offset = static_cast<std::size_t>(row) * width + channel;
        const float* taps = dynamic + static_cast<std::size_t>(row) * dynamic_stride;
        const int channel_group = channel / group;
        const float current = base[channel] + taps[channel_group];
        float value = current * x[offset];
        if (row > 0) {
            const float previous = base[width + channel] + taps[width / group + channel_group];
            value += previous * x[offset - width];
        }
        return value;
    }
}

}  // namespace scream::dflash
