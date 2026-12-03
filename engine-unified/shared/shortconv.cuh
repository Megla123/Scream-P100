#ifndef SCREAM_SHORTCONV_CUH
#define SCREAM_SHORTCONV_CUH

namespace scream::shortconv {

// The tuned paths have distinct accumulation contracts. In particular, Strata
// decodes and verifies small windows with separate multiply and add rounding.
enum class Order { serial, grouped, rounded };

__device__ __forceinline__ float4 load_taps(const float* taps) {
    return make_float4(taps[0], taps[1], taps[2], taps[3]);
}

__device__ __forceinline__ float accumulate(float sum, float4 values, float4 taps) {
    sum += values.x * taps.x;
    sum += values.y * taps.y;
    sum += values.z * taps.z;
    sum += values.w * taps.w;
    return sum;
}

template <Order order>
__device__ __forceinline__ float tap_sum(float4 values, float4 taps) {
    if constexpr (order == Order::rounded) {
        float sum = __fmul_rn(values.x, taps.x);
        sum = __fadd_rn(sum, __fmul_rn(values.y, taps.y));
        sum = __fadd_rn(sum, __fmul_rn(values.z, taps.z));
        return __fadd_rn(sum, __fmul_rn(values.w, taps.w));
    } else if constexpr (order == Order::grouped) {
        return values.x * taps.x + values.y * taps.y + values.z * taps.z + values.w * taps.w;
    } else {
        return accumulate(0.0f, values, taps);
    }
}

template <Order order>
__device__ __forceinline__ float scale_output(float current, float sum, float scale) {
    if constexpr (order == Order::rounded) return __fmul_rn(__fadd_rn(current, sum), scale);
    return (current + sum) * scale;
}

// Samples and static taps start at lag 3. Dynamic taps start at lag 0.
template <Order order>
__device__ __forceinline__ float step(float4 values, float4 taps, float scale) {
    return scale_output<order>(values.w, tap_sum<order>(values, taps), scale);
}

template <Order order, typename ReadDynamic>
__device__ __forceinline__ float step(float4 values, float4 taps, float scale, bool dynamic, ReadDynamic read) {
    float sum = tap_sum<order>(values, taps);
    if (dynamic) {
        const float4 reversed = make_float4(values.w, values.z, values.y, values.x);
        const float4 dt = read();
        if constexpr (order == Order::serial) {
            sum = accumulate(sum, reversed, dt);
        } else if constexpr (order == Order::rounded) {
            sum = __fadd_rn(sum, tap_sum<order>(reversed, dt));
        } else {
            sum += tap_sum<order>(reversed, dt);
        }
    }
    return scale_output<order>(values.w, sum, scale);
}

}  // namespace scream::shortconv

#endif  // SCREAM_SHORTCONV_CUH
