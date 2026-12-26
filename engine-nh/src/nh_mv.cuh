// nh_mv.cuh: engine-nh's Q8_0 matrix x vector kernels (shared by nh.cu and bench/mv_bench.cu)
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#ifndef NH_WARP_SUM
#define NH_WARP_SUM
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
#endif
// ================================================================ v2 (25 Dec): Q8_0 matrices as engine-m5n stores them, and its k_mv3q
// A Q8_0 matrix on the card: q[rows][cols] int8 and s[rows][cols / 32] f16 scales (ggml's 34-byte blocks split in two arrays, so a
// lane's 16 columns are one 16-byte load). The weights are exact (d * q), the values llama.cpp dequantizes. From engine-m5n
// (m5n_kern.cuh, 21 Dec): q8w decodes a weight from its byte in one fmaf; k_mv3q keeps RPW rows a warp and G chunks in flight,
// x read through the read-only cache as float4 (no shared memory, no bank conflicts).
struct QM { const int8_t* q; const uint16_t* s; };
__device__ __forceinline__ float q8w(uint32_t v, int k, float e, float f) {
    return fmaf(__int_as_float((int) __byte_perm(v, 0x4B000000u, 0x7504u | ((unsigned) k << 4))), e, f);
}
__device__ __forceinline__ float h16f(const uint16_t* p) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) p))); }
__device__ __forceinline__ float q8dot16(uint4 q, float d, const float4* x4, float t) {
    const float e = d * 0.00390625f, f = d * -32896.f;
    const uint32_t a[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xx = __ldg(x4 + i);
        t = fmaf(q8w(a[i], 0, e, f), xx.x, t);
        t = fmaf(q8w(a[i], 1, e, f), xx.y, t);
        t = fmaf(q8w(a[i], 2, e, f), xx.z, t);
        t = fmaf(q8w(a[i], 3, e, f), xx.w, t);
    }
    return t;
}
// y[r] = act(W[r] . x) * (wts ? wts[k] : 1), the matrix of pick k = blockIdx.y (experts: sel[k], else 0), x of pick k at
// x + k * xstride, y of pick k at y + k * ystride. act 1 = relu^2.
template <int RPW, int G>
__global__ void __launch_bounds__(256) k_mv3q(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                              const float* __restrict__ x, float* __restrict__ y, int act,
                                              const int* __restrict__ sel, const float* __restrict__ wts, int xstride, int ystride,
                                              const int8_t* const* __restrict__ eq = nullptr, const uint16_t* const* __restrict__ es = nullptr,
                                              int xdiv = 1, int kmod = 0, int kmax = 0) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int k = blockIdx.y;
    if (kmod && k % kmod >= kmax) return;   // v8: a window's shared-expert picks go as dense products
    const int e = sel ? sel[k] : 0;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    if (eq) { Q = eq[e]; S = es[e]; }   // v6: an expert's matrix wherever it is (VRAM, or mapped host RAM)
    else { Q += (size_t) e * nrows * ncols; S += (size_t) e * nrows * nb; }
    x += (size_t) (k / xdiv) * xstride; y += (size_t) k * ystride;   // v8: pick k's input row (k / xdiv) (a window's picks: NPK a token)
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    const float4* x4 = (const float4*) x;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
    for (int c0 = lane; c0 < nc16; c0 += 32 * G) {
        uint4 q[G][RPW];
        float d[G][RPW];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int c = c0 + 32 * g;
                const bool in = r0 + r < nrows && c < nc16;
                q[g][r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                d[g][r] = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
            }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int c = c0 + 32 * g;
            if (c < nc16) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) s[r] = q8dot16(q[g][r], d[g][r], x4 + 4 * c, s[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) {
            if (act == 1) v = v > 0.f ? v * v : 0.f;
            if (wts) v *= wts[k];
            y[r0 + r] = v;
        }
    }
}

// ================================================================ v4 (25 Dec): LPR lanes a row (after Scream's p100_moe_rows.cuh, "a lane owns a row":
// many independent loads in flight, no warp-wide sums). Lane j of a row's LPR lanes takes its chunks of 16 columns c = j, j + LPR, ..,
// G of them loaded before any is used; the LPR partial sums meet in a shuffle tree. A block of 256 lanes holds 256 / LPR rows.
// Pick k = blockIdx.y, as k_mv3q.
template <int LPR, int G>
__global__ void __launch_bounds__(256) k_mvr(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                             const float* __restrict__ x, float* __restrict__ y, int act,
                                             const int* __restrict__ sel, const float* __restrict__ wts, int xstride, int ystride) {
    const int lane = threadIdx.x & 31, warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int r = warp * (32 / LPR) + lane / LPR, j = lane % LPR;
    const int k = blockIdx.y, e = sel ? sel[k] : 0;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    Q += (size_t) e * nrows * ncols; S += (size_t) e * nrows * nb;
    x += (size_t) k * xstride; y += (size_t) k * ystride;
    const bool live = r < nrows;
    const uint4* w = (const uint4*) (Q + (size_t) (live ? r : 0) * ncols);
    const uint16_t* sc = S + (size_t) (live ? r : 0) * nb;
    const float4* x4 = (const float4*) x;
    float s = 0.f;
    for (int c0 = j; c0 < nc16; c0 += LPR * G) {
        uint4 q[G];
        float d[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int c = c0 + LPR * g;
            const bool in = live && c < nc16;
            q[g] = in ? __ldg(w + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            d[g] = in ? h16f(sc + (c >> 1)) : 0.f;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int c = c0 + LPR * g;
            if (c < nc16) s = q8dot16(q[g], d[g], x4 + 4 * c, s);
        }
    }
#pragma unroll
    for (int o = LPR / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (j == 0 && live) {
        float v = s;
        if (act == 1) v = v > 0.f ? v * v : 0.f;
        if (wts) v *= wts[k];
        y[r] = v;
    }
}


// v8: a dense Q8_0 matrix x NT rows (a verify window's tokens, NT <= 8): k_mv3q's lanes (RPW rows a warp, a lane's 16-column chunks),
// each chunk's weights decoded once into registers and used for all nt rows (x rows xs apart, through the read-only cache), so the
// matrix is read once for the window. y rows ys apart; act 1 = relu^2.
template <int RPW, int NT>
__global__ void __launch_bounds__(256) k_mv3q_T(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                                const float* __restrict__ x, int xs, float* __restrict__ y, int ys, int nt, int act) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[r][j] = 0.f;
    for (int c = lane; c < nc16; c += 32) {
        float w[RPW][16];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const bool in = r0 + r < nrows;
            const uint4 q = in ? __ldg((const uint4*) (Q + (size_t) (r0 + r) * ncols) + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const float d = in ? h16f(S + (size_t) (r0 + r) * nb + (c >> 1)) : 0.f;
            const float ee = d * 0.00390625f, ff = d * -32896.f;
            const uint32_t qq[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) w[r][4 * i + kk] = q8w(qq[i], kk, ee, ff);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= nt) break;
            const float4* x4 = (const float4*) (x + (size_t) j * xs) + 4 * c;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xx = __ldg(x4 + i);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    acc[r][j] = fmaf(w[r][4 * i + 0], xx.x, acc[r][j]);
                    acc[r][j] = fmaf(w[r][4 * i + 1], xx.y, acc[r][j]);
                    acc[r][j] = fmaf(w[r][4 * i + 2], xx.z, acc[r][j]);
                    acc[r][j] = fmaf(w[r][4 * i + 3], xx.w, acc[r][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (j >= nt) break;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float v = warp_sum(acc[r][j]);
            if (lane == 0 && r0 + r < nrows) {
                if (act == 1) v = v > 0.f ? v * v : 0.f;
                y[(size_t) j * ys + r0 + r] = v;
            }
        }
    }
}
