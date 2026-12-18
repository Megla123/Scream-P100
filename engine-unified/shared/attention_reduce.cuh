#ifndef SCREAM_ATTENTION_REDUCE_CUH
#define SCREAM_ATTENTION_REDUCE_CUH

#include <cmath>

namespace scream::attention {

enum class Exp { natural, fast };
enum class Add { expression, fused, fused_weight_first };
enum class Mask { empty_maximum, zero_mass, nonpositive_mass, zero_weight };
enum class Sink { none, zero_logit };
enum class MaximumLoop { unroll_hint, compiler };

struct Reduction {
    float maximum;
    float mass;
    float value;
};

template <Exp E>
__device__ __forceinline__ float weight(float maximum, float target) {
    if constexpr (E == Exp::fast) return __expf(maximum - target);
    return expf(maximum - target);
}

template <Add A>
__device__ __forceinline__ float weighted_add(float current, float value, float scale) {
    if constexpr (A == Add::fused) return fmaf(value, scale, current);
    if constexpr (A == Add::fused_weight_first) return fmaf(scale, value, current);
    return current + value * scale;
}

template <Add Mass, Add Value = Mass>
__device__ __forceinline__ void add_partial(float& mass, float& value, float partial_mass, float partial_value, float scale) {
    mass = weighted_add<Mass>(mass, partial_mass, scale);
    value = weighted_add<Value>(value, partial_value, scale);
}

// Partials are consumed in the caller's split order. Their input and output
// layouts, sentinel, and rounding policy belong to the enclosing kernel.
template <Exp E, Mask M, Add Mass, Add Value = Mass, Sink S = Sink::none, int FixedParts = 0,
          MaximumLoop Loop = MaximumLoop::unroll_hint,
          typename ReadMaximum, typename ReadMass, typename ReadValue>
__device__ __forceinline__ Reduction reduce(int parts, float initial_max,
                                            ReadMaximum maximum_at, ReadMass mass_at, ReadValue value_at) {
    const int count = FixedParts > 0 ? FixedParts : parts;
    float maximum = initial_max;
    const auto take_maximum = [&](int i) {
        if constexpr (M == Mask::nonpositive_mass) {
            if (!(mass_at(i) > 0.0f)) return;
        }
        maximum = fmaxf(maximum, maximum_at(i));
    };
    if constexpr (Loop == MaximumLoop::compiler) {
        for (int i = 0; i < count; ++i) take_maximum(i);
    } else {
#pragma unroll
        for (int i = 0; i < count; ++i) take_maximum(i);
    }
    float mass = S == Sink::zero_logit ? weight<E>(0.0f, maximum) : 0.0f;
    float value = 0.0f;
#pragma unroll
    for (int i = 0; i < count; ++i) {
        float local_maximum, local_mass;
        if constexpr (M == Mask::empty_maximum) {
            local_maximum = maximum_at(i);
            if (local_maximum == initial_max) continue;
            local_mass = mass_at(i);
        } else {
            local_mass = mass_at(i);
            if constexpr (M == Mask::zero_mass) {
                if (local_mass == 0.0f) continue;
            } else if constexpr (M == Mask::nonpositive_mass) {
                if (!(local_mass > 0.0f)) continue;
            }
            local_maximum = maximum_at(i);
        }
        // Some kernels retain even empty partials in the weighted accumulation.
        const float scale = (M == Mask::zero_weight && local_maximum == initial_max)
            ? 0.0f : weight<E>(local_maximum, maximum);
        add_partial<Mass, Value>(mass, value, local_mass, value_at(i), scale);
    }
    return {maximum, mass, value};
}

}  // namespace scream::attention

#endif  // SCREAM_ATTENTION_REDUCE_CUH
