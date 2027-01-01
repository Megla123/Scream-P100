// mg_k80.cuh: Kepler (Tesla K80, sm_37) FP32 prefill & decode kernels for engine-mg:
// vectorized Q4_K->F32 dequantizer, chunked F32 cublasSgemm scratch,
// FP32 Q4_K decode mat-vec, and opt-in dispatch tracing.
//
// Runtime switches (all A/B toggleable on the same binary):
//   MG_K80_PF=1|0     Q4_K->F32 vectorized dequant + chunked cublasSgemm prefill (default: 1 on MG_ARCH<=37, 0 on sm_60+)
//   MG_K80_MV=1|0     FP32 Q4_K 4-row-per-warp decode mat-vec (default: 0; requires MG_LR=0; A/B vs k_mv2 MG_DOT=1)
//   MG_K80_TRACE=1    print each K80 dispatch path once on stderr
#pragma once
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "mg_kern.cuh"

#ifndef MG_ARCH
#define MG_ARCH 60
#endif

namespace mg {

inline bool k80_trace_on() {
    static const bool on = env("MG_K80_TRACE") && std::atoi(env("MG_K80_TRACE")) != 0;
    return on;
}
#define MG_K80_TRACE_ONCE(msg)                                                        \
    do {                                                                              \
        static std::atomic<bool> logged_{false};                                      \
        if (k80_trace_on() && !logged_.exchange(true, std::memory_order_relaxed)) {   \
            std::fprintf(stderr, "mg[k80]: %s\n", (msg));                             \
        }                                                                             \
    } while (0)

inline bool k80_pf_enabled() {
    static const bool on = [] {
        if (const char* v = env("MG_K80_PF")) return std::atoi(v) != 0;
        return MG_ARCH <= 37;
    }();
    return on;
}
inline bool k80_mv_enabled() {
    static const bool on = env("MG_K80_MV") && std::atoi(env("MG_K80_MV")) != 0;
    return on;
}

// ------------------------------------------------------------------ vectorized Q4_K -> F32 dequantizer
__device__ __forceinline__ float k80_deq_byte(const uint32_t q, const int k) {
    return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7440u + (uint32_t) k));
}

// 32 threads per Q4_K block (256 values -> 8 values/thread, two float4 stores), 256 threads/CTA.
__global__ void __launch_bounds__(256)
k_q4k_f32_vec(const uint8_t* __restrict__ W, float* __restrict__ Y, const int64_t nblocks_q4k) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = tid >> 5;
    if (ib >= nblocks_q4k) return;
    const int t = (int) (tid & 31);
    const int il = t >> 3;   // 0..3 (which 64-element quarter)
    const int ir = t & 7;    // 0..7 (which 4-byte group inside the 32-byte quarter)

    const uint8_t* b = W + ib * QB;
    const uint4 hd = __ldg((const uint4*) b);
    int sc0, m0, sc1, m1;
    q4k_scales(hd, il, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFFu);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    const float d1 = d * (float) sc0, mn1 = -dm * (float) m0;
    const float d2 = d * (float) sc1, mn2 = -dm * (float) m1;

    const uint32_t q = __ldg((const uint32_t*) (b + 16 + 32 * il + 4 * ir));
    const uint32_t lo = q & 0x0F0F0F0Fu;
    const uint32_t hi = (q >> 4) & 0x0F0F0F0Fu;

    float4 o1, o2;
    o1.x = fmaf(d1, k80_deq_byte(lo, 0) - 8388608.0f, mn1);
    o1.y = fmaf(d1, k80_deq_byte(lo, 1) - 8388608.0f, mn1);
    o1.z = fmaf(d1, k80_deq_byte(lo, 2) - 8388608.0f, mn1);
    o1.w = fmaf(d1, k80_deq_byte(lo, 3) - 8388608.0f, mn1);
    o2.x = fmaf(d2, k80_deq_byte(hi, 0) - 8388608.0f, mn2);
    o2.y = fmaf(d2, k80_deq_byte(hi, 1) - 8388608.0f, mn2);
    o2.z = fmaf(d2, k80_deq_byte(hi, 2) - 8388608.0f, mn2);
    o2.w = fmaf(d2, k80_deq_byte(hi, 3) - 8388608.0f, mn2);

    float* yp = Y + ib * QK + 64 * il + 4 * ir;
    *(float4*) yp = o1;
    *(float4*) (yp + 32) = o2;
}

// 32 threads per (il32 row-group g, superblock b): lane l owns row 32*g + l (512-byte coalesced uint4 loads).
// IL32 layout (mg_lr.cuh): piece p (0=hdr, 1+2q/2+2q=qs of quarter q) at (((g * nb + b) * 9 + p) * 32 + l).
__global__ void __launch_bounds__(256)
k_q4k_il32_f32_vec(const uint4* __restrict__ W, float* __restrict__ Y, const int g0, const int ng, const int nb) {
    const int64_t wid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int64_t total_w = (int64_t) ng * nb;
    if (wid >= total_w) return;
    const int g_rel = (int) (wid / nb);
    const int b = (int) (wid % nb);
    const int l = threadIdx.x & 31;
    const int row_rel = g_rel * 32 + l;
    const size_t base = (((size_t) (g0 + g_rel) * nb + b) * 9) * 32 + l;

    const uint4 hd = __ldg(W + base);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFFu);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    float* yp0 = Y + (size_t) row_rel * (size_t) (nb * QK) + (size_t) b * QK;

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        int sc0, m0, sc1, m1;
        q4k_scales(hd, q, sc0, m0, sc1, m1);
        const float d1 = d * (float) sc0, mn1 = -dm * (float) m0;
        const float d2 = d * (float) sc1, mn2 = -dm * (float) m1;
        const uint4 p0 = __ldg(W + base + (size_t) (1 + 2 * q) * 32);
        const uint4 p1 = __ldg(W + base + (size_t) (2 + 2 * q) * 32);
        const uint32_t qw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float* yp = yp0 + 64 * q;
#pragma unroll
        for (int ir = 0; ir < 8; ++ir) {
            const uint32_t lo = qw[ir] & 0x0F0F0F0Fu;
            const uint32_t hi = (qw[ir] >> 4) & 0x0F0F0F0Fu;
            float4 o1, o2;
            o1.x = fmaf(d1, k80_deq_byte(lo, 0) - 8388608.0f, mn1);
            o1.y = fmaf(d1, k80_deq_byte(lo, 1) - 8388608.0f, mn1);
            o1.z = fmaf(d1, k80_deq_byte(lo, 2) - 8388608.0f, mn1);
            o1.w = fmaf(d1, k80_deq_byte(lo, 3) - 8388608.0f, mn1);
            o2.x = fmaf(d2, k80_deq_byte(hi, 0) - 8388608.0f, mn2);
            o2.y = fmaf(d2, k80_deq_byte(hi, 1) - 8388608.0f, mn2);
            o2.z = fmaf(d2, k80_deq_byte(hi, 2) - 8388608.0f, mn2);
            o2.w = fmaf(d2, k80_deq_byte(hi, 3) - 8388608.0f, mn2);
            *(float4*) (yp + 4 * ir) = o1;
            *(float4*) (yp + 32 + 4 * ir) = o2;
        }
    }
}

__global__ void __launch_bounds__(256)
k_h2f_flat(const __half2* __restrict__ X, float2* __restrict__ Y, const size_t n2) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) Y[i] = __half22float2(X[i]);
}

// ------------------------------------------------------------------ chunked F32 scratch + cublasSgemm
struct K80PfCtx {
    cublasHandle_t cb = nullptr;
    float* wf = nullptr;       // chunked F32 weight scratch (capped at 64 MiB per stream)
    size_t wfn = 0;            // capacity in floats
    float* xf = nullptr;       // F32 activations buffer [T * K]
    size_t xfn = 0;            // capacity in floats
};
inline K80PfCtx& k80_pf_ctx(int dev, cudaStream_t st) {
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, K80PfCtx> m;
    std::lock_guard<std::mutex> lk(mu);
    return m[{dev, st}];
}

// Y[t][r] = W[r] . X[t], W: M x (nb * 256) Q4_K (IL=false: ggml row order; IL=true: IL32 interleaved), X: T x K f16, Y: T x M f32 (stride ldy).
template <bool IL = false>
inline void gemm_q4k_k80_f32(const uint8_t* W, int M, int nb, const __half* X, int T, float* Y, int ldy, cudaStream_t st) {
    MG_K80_TRACE_ONCE(IL ? "prefill: Q4_K(IL32)->F32 vec + chunked cublasSgemm"
                         : "prefill: Q4_K->F32 vec + chunked cublasSgemm");
    int dev = 0;
    CK(cudaGetDevice(&dev));
    K80PfCtx& H = k80_pf_ctx(dev, st);
    const int K = nb * QK;
    if (!H.cb) {
        if (cublasCreate(&H.cb) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mg[k80]: cublasCreate failed");
        cublasSetStream(H.cb, st);
        H.wfn = (size_t) 16 << 20;   // 16M floats = 64 MiB scratch
        CK(cudaMalloc((void**) &H.wf, H.wfn * sizeof(float)));
    }
    const size_t need_x = (size_t) T * K;
    if (need_x > H.xfn) {
        CK(cudaStreamSynchronize(st));
        if (H.xf) {
            CK(cudaFree(H.xf));
            H.xf = nullptr;
            H.xfn = 0;
        }
        const size_t next_x = std::max(need_x, (size_t) 1024 * FFC);
        CK(cudaMalloc((void**) &H.xf, next_x * sizeof(float)));
        H.xfn = next_x;
    }
    // Convert X (f16 -> f32) once per call (X buffer address can be reused with new data between layers, so always convert)
    const size_t n2 = need_x >> 1;
    k_h2f_flat<<<(unsigned) ((n2 + 255) / 256), 256, 0, st>>>((const __half2*) X, (float2*) H.xf, n2);

    const int max_rows = IL ? std::max(32, (int) (H.wfn / (size_t) K) & ~31) : std::max(1, (int) (H.wfn / (size_t) K));
    const float one = 1.0f, zero = 0.0f;
    for (int r0 = 0; r0 < M; r0 += max_rows) {
        const int ms = std::min(max_rows, M - r0);
        if constexpr (IL) {
            const int g0 = r0 >> 5, ng = ms >> 5;
            const int64_t grid = ((int64_t) ng * nb * 32 + 255) / 256;
            k_q4k_il32_f32_vec<<<(unsigned) grid, 256, 0, st>>>((const uint4*) W, H.wf, g0, ng, nb);
        } else {
            const int64_t nblk = (int64_t) ms * nb;
            const int64_t grid = (nblk * 32 + 255) / 256;
            k_q4k_f32_vec<<<(unsigned) grid, 256, 0, st>>>(W + (size_t) r0 * nb * QB, H.wf, nblk);
        }
        if (cublasSgemm(H.cb, CUBLAS_OP_T, CUBLAS_OP_N, ms, T, K, &one, H.wf, K, H.xf, K, &zero, Y + r0, ldy) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("mg[k80]: cublasSgemm failed");
        }
    }
}

// ------------------------------------------------------------------ FP32 Q4_K decode mat-vec
// 4 rows per lane group, 4 warps/CTA = 128 threads. 8 lanes per Q4_K block (each lane reads 16 qs bytes -> 32 values).
// STG=1 fuses silu(x[i]) * x[K + i] for Wdown.
template <int STG, int WIDTH>
__global__ void __launch_bounds__(128)
k_mmvq_k80_q4k(const uint8_t* __restrict__ W, int M, int nb, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int ROWS = 4;
    constexpr int WARPS = 4;
    const int K = nb * QK;
    const int lane = (WIDTH == 32) ? threadIdx.x : (threadIdx.x & (WIDTH - 1));
    const int warp_row = (blockIdx.x * WARPS + (int) threadIdx.y) * ROWS * (32 / WIDTH);
    const int row0 = (WIDTH == 32) ? warp_row : (warp_row + ((int) threadIdx.x / WIDTH) * ROWS);
    if (warp_row >= M) return;

    const int b_stride = WIDTH >> 3;   // 4 blocks/iter for WIDTH=32, 2 for WIDTH=16, 1 for WIDTH=8
    const int b_off = lane >> 3;
    const int j = (lane & 7) >> 1;     // 0..3 (quarter)
    const int l = (lane & 1) * 16;     // 0 or 16
    const size_t row_bytes = (size_t) nb * QB;

    float acc[ROWS] = {0.f, 0.f, 0.f, 0.f};
    for (int ib = b_off; ib < nb; ib += b_stride) {
        const int col0 = ib * QK + 64 * j + l;
        float xl[16], xh[16];
        float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = __ldg((const float4*) (x + col0 + 4 * i));
            const float4 b = __ldg((const float4*) (x + col0 + 32 + 4 * i));
            if constexpr (STG) {
                const float4 ag = __ldg((const float4*) (x + K + col0 + 4 * i));
                const float4 bg = __ldg((const float4*) (x + K + col0 + 32 + 4 * i));
                xl[4 * i + 0] = (a.x / (1.f + __expf(-a.x))) * ag.x;
                xl[4 * i + 1] = (a.y / (1.f + __expf(-a.y))) * ag.y;
                xl[4 * i + 2] = (a.z / (1.f + __expf(-a.z))) * ag.z;
                xl[4 * i + 3] = (a.w / (1.f + __expf(-a.w))) * ag.w;
                xh[4 * i + 0] = (b.x / (1.f + __expf(-b.x))) * bg.x;
                xh[4 * i + 1] = (b.y / (1.f + __expf(-b.y))) * bg.y;
                xh[4 * i + 2] = (b.z / (1.f + __expf(-b.z))) * bg.z;
                xh[4 * i + 3] = (b.w / (1.f + __expf(-b.w))) * bg.w;
            } else {
                xl[4 * i + 0] = a.x; xl[4 * i + 1] = a.y; xl[4 * i + 2] = a.z; xl[4 * i + 3] = a.w;
                xh[4 * i + 0] = b.x; xh[4 * i + 1] = b.y; xh[4 * i + 2] = b.z; xh[4 * i + 3] = b.w;
            }
            sum_lo += xl[4 * i + 0] + xl[4 * i + 1] + xl[4 * i + 2] + xl[4 * i + 3];
            sum_hi += xh[4 * i + 0] + xh[4 * i + 1] + xh[4 * i + 2] + xh[4 * i + 3];
        }

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            if (row >= M) break;
            const uint8_t* blk = W + (size_t) row * row_bytes + (size_t) ib * QB;
            const uint4 hd = __ldg((const uint4*) blk);
            int sc0, m0, sc1, m1;
            q4k_scales(hd, j, sc0, m0, sc1, m1);
            __half_raw r0, r1;
            r0.x = (unsigned short) (hd.x & 0xFFFFu);
            r1.x = (unsigned short) (hd.x >> 16);
            const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
            const uint4 qv = __ldg((const uint4*) (blk + 16 + 32 * j + l));
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = qw[i] & 0x0F0F0F0Fu;
                const uint32_t hi = (qw[i] >> 4) & 0x0F0F0F0Fu;
                const float4 fl = u8x4(lo), fh = u8x4(hi);
                s0 = fmaf(fl.x, xl[4 * i + 0], fmaf(fl.y, xl[4 * i + 1], fmaf(fl.z, xl[4 * i + 2], fmaf(fl.w, xl[4 * i + 3], s0))));
                s1 = fmaf(fh.x, xh[4 * i + 0], fmaf(fh.y, xh[4 * i + 1], fmaf(fh.z, xh[4 * i + 2], fmaf(fh.w, xh[4 * i + 3], s1))));
            }
            acc[r] = fmaf(d * (float) sc0, s0, fmaf(d * (float) sc1, s1, fmaf(-dm * (float) m0, sum_lo, fmaf(-dm * (float) m1, sum_hi, acc[r]))));
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = WIDTH >> 1; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && row0 + r < M) y[row0 + r] = v;
    }
}

template <int STG>
inline void mv_q4k_k80(const uint8_t* W, int M, int nb, const float* x, float* y, cudaStream_t st) {
    MG_K80_TRACE_ONCE("decode: FP32 Q4_K mmvq_k80");
    if (nb == 1) {
        constexpr int rpb = 4 * 4 * 4;
        k_mmvq_k80_q4k<STG, 8><<<(M + rpb - 1) / rpb, dim3(32, 4), 0, st>>>(W, M, nb, x, y);
    } else if (nb == 2) {
        constexpr int rpb = 4 * 4 * 2;
        k_mmvq_k80_q4k<STG, 16><<<(M + rpb - 1) / rpb, dim3(32, 4), 0, st>>>(W, M, nb, x, y);
    } else {
        constexpr int rpb = 4 * 4;
        k_mmvq_k80_q4k<STG, 32><<<(M + rpb - 1) / rpb, dim3(32, 4), 0, st>>>(W, M, nb, x, y);
    }
}

}  // namespace mg
