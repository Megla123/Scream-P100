// Kernels for engine-casc3 (sm_60). Decode-oriented: one token per launch
// chain. Packed GEMV dequantizes on the fly (weights stay packed on GPU).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float bf2f(uint16_t b) { return __int_as_float((uint32_t)b << 16); }

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

// ---- packed GEMV: y[r] = sum_c dequant(packed[r,c]) * x[c], group=64 affine
// kind 0: U32 words, `per` codes/word LSB-first. kind 1: U8 byte bitstream.
__global__ void k_gemv_q(const void* packed, const uint16_t* scales,
                         const uint16_t* biases, const float* x, float* y,
                         int rows, int cols, int pw, int bits, int kind) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sh_s[128];
    __shared__ float sh_b[128];
    int ng = cols >> 6;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        sh_s[g] = bf2f(scales[(size_t)r * ng + g]);
        sh_b[g] = bf2f(biases[(size_t)r * ng + g]);
    }
    __syncthreads();
    const int per = (kind == 0) ? (32 / bits) : 0;
    float acc = 0.0f;
    if (kind == 0) {
        const uint32_t* P = (const uint32_t*)packed + (size_t)r * pw;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            uint32_t w = P[c / per];
            uint32_t code = (w >> ((c % per) * bits)) & ((1u << bits) - 1);
            int g = c >> 6;
            acc += ((float)code * sh_s[g] + sh_b[g]) * x[c];
        }
    } else {
        const uint8_t* P = (const uint8_t*)packed + (size_t)r * pw;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            int bitpos = c * bits;
            int byte = bitpos >> 3;
            int off = bitpos & 7;
            uint32_t win = (uint32_t)P[byte] | ((uint32_t)P[byte + 1] << 8) |
                           ((uint32_t)P[byte + 2] << 16) | ((uint32_t)P[byte + 3] << 24);
            uint32_t code = (win >> off) & ((1u << bits) - 1);
            int g = c >> 6;
            acc += ((float)code * sh_s[g] + sh_b[g]) * x[c];
        }
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) y[r] = acc;
}

inline void launch_gemv_q(const void* packed, const uint16_t* s, const uint16_t* b,
                          const float* x, float* y, int rows, int cols, int pw,
                          int bits, int kind, cudaStream_t stream) {
    k_gemv_q<<<rows, 256, 0, stream>>>(packed, s, b, x, y, rows, cols, pw, bits, kind);
}

// ---- RMSNorm (grouped): blocks = cols/group
__global__ void k_rmsnorm(const float* x, const uint16_t* w, float* y,
                          int group, float eps) {
    int g0 = blockIdx.x * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float v = x[g0 + i];
        ss += v * v;
    }
    ss = block_reduce_sum(ss);
    float inv = rsqrtf(ss / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float v = x[g0 + i] * inv;
        if (w) v *= bf2f(w[g0 + i]);
        y[g0 + i] = v;
    }
}

// gated variant: norm(x * silu(gate)) grouped (norm_before_gate=false)
__global__ void k_gated_rmsnorm(const float* x, const float* gate,
                                const uint16_t* w, float* y, int group, float eps) {
    int g0 = blockIdx.x * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float gv = x[g0 + i] / (1.0f + expf(-gate[g0 + i]));
        ss += gv * gv;
    }
    ss = block_reduce_sum(ss);
    float inv = rsqrtf(ss / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float gv = x[g0 + i] / (1.0f + expf(-gate[g0 + i]));
        float v = gv * inv;
        if (w) v *= bf2f(w[g0 + i]);
        y[g0 + i] = v;
    }
}

__global__ void k_add(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void k_relu2(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i] > 0 ? x[i] : 0.0f; x[i] = v * v; }
}
__global__ void k_axpy(float* y, const float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_silu(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] / (1.0f + expf(-x[i]));
}

// ---- depthwise causal conv (K=4) + silu; hist [3][C] ring of past inputs
__global__ void k_conv_silu(const float* cw, const float* cb, const float* cur,
                            float* hist, float* out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* w = cw + (size_t)c * 4;
    float v = cb[c] + w[3] * cur[c] + w[2] * hist[(size_t)2 * C + c] +
              w[1] * hist[(size_t)1 * C + c] + w[0] * hist[(size_t)0 * C + c];
    out[c] = v / (1.0f + expf(-v));
}
__global__ void k_hist_shift(float* hist, const float* cur, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    hist[(size_t)0 * C + c] = hist[(size_t)1 * C + c];
    hist[(size_t)1 * C + c] = hist[(size_t)2 * C + c];
    hist[(size_t)2 * C + c] = cur[c];
}

// ---- Mamba2 single-step scan. state: [H][P][N] fp32 (inout).
// xs: [H*P] post-conv x; Bm/Cm: [G*N]; dt_raw/dt_bias/A_log/D: [H]
__global__ void k_mamba_step(const float* xs, const float* Bm, const float* Cm,
                             const float* dt_raw, const float* dt_bias,
                             const float* A_log, const float* Df,
                             float* state, float* y,
                             int H, int P, int N, int G) {
    int h = blockIdx.x;
    int p = threadIdx.x;  // P threads (P<=256)
    __shared__ float shB[256];
    __shared__ float shC[256];
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        int g = h / (H / G);
        shB[n] = Bm[g * N + n];
        shC[n] = Cm[g * N + n];
    }
    __syncthreads();
    float dt = dt_raw[h] + dt_bias[h];
    dt = logf(1.0f + expf(dt));  // softplus (dt values are small)
    if (dt < 0.0f) dt = 0.0f;
    float decay = expf(dt * (-expf(A_log[h])));
    float xv = xs[h * P + p];
    float* s = state + ((size_t)h * P + p) * N;
    float acc = 0.0f;
    #pragma unroll 8
    for (int n = 0; n < N; n++) {
        float nv = s[n] * decay + dt * shB[n] * xv;
        s[n] = nv;
        acc += nv * shC[n];
    }
    y[h * P + p] = acc + Df[h] * xv;
}

// ---- attention step (3 kernels). K/V cache: __half [cap][kv][d] row-major.
__global__ void k_attn_scores(const float* q, const __half* K, float* scores,
                              int T, int H, int KV, int D, int cap) {
    int h = blockIdx.x;
    int kv = h / (H / KV);
    const float* qh = q + (size_t)h * D;
    float scale = rsqrtf((float)D);
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const __half* krow = K + ((size_t)t * KV + kv) * D;
        float s = 0.0f;
        for (int d = 0; d < D; d++) s += qh[d] * __half2float(krow[d]);
        scores[(size_t)h * T + t] = s * scale;
    }
}
__global__ void k_softmax_rows(float* scores, int H, int T) {
    int h = blockIdx.x;
    __shared__ float sh[256];
    float mx = -1e30f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) mx = fmaxf(mx, scores[(size_t)h * T + t]);
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + o]);
        __syncthreads();
    }
    mx = sh[0];
    float sum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float e = expf(scores[(size_t)h * T + t] - mx);
        scores[(size_t)h * T + t] = e;
        sum += e;
    }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    float inv = 1.0f / sh[0];
    for (int t = threadIdx.x; t < T; t += blockDim.x) scores[(size_t)h * T + t] *= inv;
}
__global__ void k_attn_apply(const float* scores, const __half* V, float* out,
                             int T, int H, int KV, int D) {
    int h = blockIdx.x;
    int kv = h / (H / KV);
    int d = threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    const float* srow = scores + (size_t)h * T;
    for (int t = 0; t < T; t++) acc += srow[t] * __half2float(V[((size_t)t * KV + kv) * D + d]);
    out[(size_t)h * D + d] = acc;
}

__global__ void k_argmax(const float* x, int n, int* out_i, float* out_v) {
    float best = -1e30f;
    int bi = -1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] > best) { best = x[i]; bi = i; }
    }
    __shared__ float shv[256];
    __shared__ int shi[256];
    shv[threadIdx.x] = best;
    shi[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o && (shv[threadIdx.x + o] > shv[threadIdx.x] ||
                                (shv[threadIdx.x + o] == shv[threadIdx.x] && shi[threadIdx.x + o] < shi[threadIdx.x]))) {
            shv[threadIdx.x] = shv[threadIdx.x + o];
            shi[threadIdx.x] = shi[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *out_i = shi[0]; *out_v = shv[0]; }
}

__global__ void k_repeat_kv(const float* v, float* out, int KV, int H, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * D) return;
    int d = i % D, h = i / D;
    out[i] = v[(h / (H / KV)) * D + d];
}
