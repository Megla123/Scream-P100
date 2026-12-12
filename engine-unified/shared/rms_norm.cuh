#ifndef SCREAM_RMS_NORM_CUH
#define SCREAM_RMS_NORM_CUH

namespace scream::rms {

enum class Inverse { reciprocal_sqrt, rsqrt };
enum class Product { value_scale, scale_value };

template <Inverse inverse>
__device__ __forceinline__ float multiplier(float sum, int width, float eps) {
    const float mean = sum / static_cast<float>(width);
    if constexpr (inverse == Inverse::reciprocal_sqrt) return 1.0f / sqrtf(mean + eps);
    return rsqrtf(mean + eps);
}

template <Product order>
__device__ __forceinline__ float scale(float value, float inv) {
    if constexpr (order == Product::value_scale) return value * inv;
    return inv * value;
}

// The caller chooses the thread stride, block reduction and output layout.
template <Inverse inverse, Product order, bool OptionalWeights, typename Stride, typename Reduce>
__device__ __forceinline__ void scalar_row(const float* input, const float* weights, float* output,
                                            int width, Stride stride, float eps, Reduce reduce) {
    float sum = 0.0f;
    for (int col = threadIdx.x; col < width; col += stride) {
        sum += input[col] * input[col];
    }
    const float inv = multiplier<inverse>(reduce(sum), width, eps);
    for (int col = threadIdx.x; col < width; col += stride) {
        const float v = scale<order>(input[col], inv);
        if constexpr (OptionalWeights) {
            output[col] = weights ? v * weights[col] : v;
        } else {
            output[col] = v * weights[col];
        }
    }
}

// A float4 load defines the order of the four squares.
template <typename Reduce>
__device__ __forceinline__ float vector_inverse(const float4* input, int width, int stride, float eps, Reduce reduce) {
    const int vectors = width >> 2;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < vectors; i += stride) {
        const float4 v = input[i];
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    return multiplier<Inverse::rsqrt>(reduce(sum), width, eps);
}

template <bool OptionalWeights, typename Reduce, typename Store>
__device__ __forceinline__ void vector_row(const float4* input, const float4* weights,
                                            int width, int stride, float eps, Reduce reduce, Store store) {
    const int vectors = width >> 2;
    const float inv = vector_inverse(input, width, stride, eps, reduce);
    for (int i = threadIdx.x; i < vectors; i += stride) {
        const float4 v = input[i];
        const float4 w = OptionalWeights && !weights ? make_float4(1.0f, 1.0f, 1.0f, 1.0f) : weights[i];
        store(i, make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w));
    }
}

}  // namespace scream::rms

#endif  // SCREAM_RMS_NORM_CUH
