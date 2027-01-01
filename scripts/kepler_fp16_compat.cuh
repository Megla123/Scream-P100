// kepler_fp16_compat.cuh: shared f16 arithmetic shims for Kepler (sm_35, sm_37) on CUDA 11.8
// and __hfma2 on Maxwell (sm_50, sm_52, which CUDA 12's cuda_fp16.h leaves undefined).
// Each shim converts to f32, computes there, and rounds once back to f16.
// Inert on sm_53+ (Pascal and newer); <= 370 definitions are inert on Maxwell (sm_50/sm_52).
#pragma once
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
__device__ __forceinline__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c) {
    const float2 x = __half22float2(a), y = __half22float2(b), z = __half22float2(c);
    return __floats2half2_rn(fmaf(x.x, y.x, z.x), fmaf(x.y, y.y, z.y));
}

#if __CUDA_ARCH__ <= 370
__device__ __forceinline__ __half2 __hadd2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x + y.x, x.y + y.y);
}
__device__ __forceinline__ __half2 __hsub2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x - y.x, x.y - y.y);
}
__device__ __forceinline__ __half2 __hmul2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x * y.x, x.y * y.y);
}
__device__ __forceinline__ __half __hadd(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) + __half2float(b));
}
__device__ __forceinline__ __half __hsub(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) - __half2float(b));
}
__device__ __forceinline__ __half __hmul(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) * __half2float(b));
}
__device__ __forceinline__ __half __hfma(const __half a, const __half b, const __half c) {
    return __float2half_rn(fmaf(__half2float(a), __half2float(b), __half2float(c)));
}
__device__ __forceinline__ bool operator==(const __half a, const __half b) { return __half2float(a) == __half2float(b); }
__device__ __forceinline__ bool operator!=(const __half a, const __half b) { return __half2float(a) != __half2float(b); }
__device__ __forceinline__ bool operator<(const __half a, const __half b) { return __half2float(a) < __half2float(b); }
__device__ __forceinline__ bool operator<=(const __half a, const __half b) { return __half2float(a) <= __half2float(b); }
__device__ __forceinline__ bool operator>(const __half a, const __half b) { return __half2float(a) > __half2float(b); }
__device__ __forceinline__ bool operator>=(const __half a, const __half b) { return __half2float(a) >= __half2float(b); }
#endif
#endif
