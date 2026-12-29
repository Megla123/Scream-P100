// nh.cu (25 Dec 2026): engine-nh v1 - Nemotron-H MoE (Nemotron Labs Cascade 3 30B-A3B, Q8_0 GGUF) on two P100.
// Tensor split: each card holds half of every block -
// Mamba-2 heads 0-31 / 32-63 (groups 0-3 / 4-7), attention KV head 0 / 1 (query heads 0-15 / 16-31), half of every expert's
// width (928 of 1856) and of the shared expert's (1856 of 3712), half of the vocabulary. Each block's two partial outputs
// are swapped over P2P and added, so both cards carry the whole residual stream.
// v1 is for correctness: one token at a time, FP32 activations, Q8_0 weights as stored. Expert layers that do not fit
// stay in page-locked host RAM (read by the card over PCIe). The math follows llama.cpp src/models/nemotron-h.cpp and
// mamba-base.cpp (build_mamba2_layer).
//
//   nh --model M.gguf --tokens prompt.bin [--gen N] [--dump DIR] [--ctx N] [--reserve-mib N (card memory kept outside the arena, default 96)]
//
// --dump writes, like engine-m5n/ref/ref_dump: logits.bin (every prompt position, n x 131072 f32) and
// nemotron_h_block_out-<b>.bin (every block's output, n x 2688 f32), for tools/compare_nh.py.
#include "gguf_min.hpp"
#include "q4e_serve.hpp"   // Scream's engine line protocol (engine-m5n/src): nh --serve

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <tuple>
#include <functional>
#include <type_traits>

using q4e::GgufMin;
using q4e::GTensor;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void die(const std::string& m) { std::fprintf(stderr, "nh: %s\n", m.c_str()); std::exit(1); }

// ---------------------------------------------------------------- dimensions (checked against the file at load)
constexpr int E = 2688;          // n_embd
constexpr int V = 131072, V2 = V / 2;
constexpr int NL = 52;
constexpr int DI = 4096, DI2 = DI / 2;          // ssm d_inner (a card: 2048)
constexpr int DS = 128;          // ssm d_state
constexpr int NG = 8, NG2 = 4;   // ssm groups
constexpr int NH = 64, NH2 = 32; // ssm heads
constexpr int HD = 64;           // ssm head dim
constexpr int DC = 4;            // conv taps
constexpr int XBC = DI + 2 * NG * DS;            // 6144 conv channels
constexpr int XBC2 = DI2 + 2 * NG2 * DS;         // 3072 a card: x 2048 | B 512 | C 512
constexpr int INP2 = DI2 + XBC2 + NH2;           // 5152 in-projection rows a card: z | xBC | dt
constexpr int QH2 = 16, AD = 128;                // attention: 32 query heads, 2 KV heads; a card has 16 and 1
constexpr int NX = 128, TOPK = 6, FX = 1856, FX2 = 928, FS = 3712, FS2 = 1856;
// v4: the shared expert rides in the experts' launches as picks 6 and 7 (experts 128 and 129 of the card's expert buffers:
// its up half is 2 x FX2 rows, its down half 2 x FX2 columns), weight 1
constexpr int NPK = TOPK + FS2 / FX2, NXS = NX + FS2 / FX2;
// v6: the prompt is read --chunk rows at a time (default 1024, at most 4096); every activation buffer holds that many rows (the token
// path uses row 0). QKV: a row of q | k | v.
constexpr int QKV = QH2 * AD + 2 * AD;
constexpr int WMAX = 8;   // v8: the most tokens a verify window checks (prompt-lookup drafts)
static_assert(FX2 % 16 == 0 && E % 48 == 0, "k_exp_ws: whole row tiles");
static_assert(FS2 % FX2 == 0, "the shared expert's half splits into expert-sized picks");
constexpr float EPS = 1e-5f, WSCALE = 2.5f;

struct Q8 { __half d; int8_t qs[32]; };        // 34 bytes, as in GGUF
static_assert(sizeof(Q8) == 34, "Q8_0 block");

// ---------------------------------------------------------------- kernels
#define NH_WARP_SUM
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// FP32 rows (the router, replicated on both cards so both pick the same experts)
__global__ void k_f32mv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int R, int K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= R) return;
    const float* row = W + (size_t) r * K;
    float s = 0.f;
    for (int k = lane; k < K; k += 32) s += row[k] * x[k];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[r] = s;
}

// router: sigmoid, top-6 by sigmoid + bias (ties to the lower index); weights = the sigmoids, normalized, x 2.5
// the router's F32 rows: one block (128 threads) a row, float4 loads
__global__ void __launch_bounds__(128) k_router_mv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    x += (size_t) blockIdx.y * E;   // token blockIdx.y
    y += (size_t) blockIdx.y * NX;
    const float4* row = (const float4*) (W + (size_t) blockIdx.x * E);
    const float4* x4 = (const float4*) x;
    float s = 0.f;
    for (int k = threadIdx.x; k < E / 4; k += 128) {
        const float4 a = __ldg(row + k), b = __ldg(x4 + k);
        s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); s = fmaf(a.z, b.z, s); s = fmaf(a.w, b.w, s);
    }
    __shared__ float red[4];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) y[blockIdx.x] = (red[0] + red[1]) + (red[2] + red[3]);
}
// sigmoid; the top TOPK of sigmoid + bias (ties to the lower index); weights = the chosen sigmoids normalized x WSCALE.
// One warp: lane i holds experts i, i + 32, i + 64, i + 96.
__global__ void k_route(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ sel,
                        float* __restrict__ wts, unsigned* __restrict__ tally = nullptr, int layer = 0) {
    const int lane = threadIdx.x;
    logits += (size_t) blockIdx.x * NX;   // token blockIdx.x: its NPK picks at sel/wts + token * NPK
    sel += (size_t) blockIdx.x * NPK;
    wts += (size_t) blockIdx.x * NPK;
    float p[NX / 32], q[NX / 32];
#pragma unroll
    for (int j = 0; j < NX / 32; ++j) {
        p[j] = 1.f / (1.f + expf(-logits[lane + 32 * j]));
        q[j] = p[j] + bias[lane + 32 * j];
    }
    float w[TOPK], sum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = q[0]; int bi = lane;
#pragma unroll
        for (int j = 1; j < NX / 32; ++j) if (q[j] > bv) { bv = q[j]; bi = lane + 32 * j; }
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, o); const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
            if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        }
        const int own = bi & 31, slot = bi >> 5;
        float pb = 0.f;
#pragma unroll
        for (int j = 0; j < NX / 32; ++j) if (lane == own && j == slot) { pb = p[j]; q[j] = -INFINITY; }
        pb = __shfl_sync(0xffffffffu, pb, own);
        w[k] = pb; sum += pb;
        if (lane == 0) sel[k] = bi;
    }
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < TOPK; ++k) wts[k] = w[k] / sum * WSCALE;
        for (int k = TOPK; k < NPK; ++k) { sel[k] = NX + k - TOPK; wts[k] = 1.f; }   // the shared expert's pieces
        if (tally)   // v8: the expert cache's counts of this layer's routed picks
            for (int k = 0; k < TOPK; ++k) atomicAdd(&tally[layer * NX + sel[k]], 1u);
    }
}

// a card's MoE partial: sum of its expert halves + its shared-expert half
__global__ void k_moe_sum(const float* __restrict__ o, const float* __restrict__ sh, float* __restrict__ out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= E) return;
    float s = sh[r];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s += o[k * E + r];
    out[r] = s;
}

// y = rmsnorm(x) * w over groups of n (one block a group)
// block b: x[b n, + n) -> y, weights w[(b % ngw) n, + n) (groups of rows: ngw weight groups a row)
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, int ngw) {
    const float* xg = x + (size_t) blockIdx.x * n;
    float* yg = y + (size_t) blockIdx.x * n;
    const float* wg = w + (size_t) (blockIdx.x % ngw) * n;
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * sc * wg[i];
}

// x += mine + theirs (the two cards' partial block outputs), the same order on both cards
// The sum across the cards with the next block's norm, in one block of 1024 threads (after engine/src/kernels.cu's
// k_ring_a2a_push, Strata v0.2.10's): each card stores its partial as 64-bit words (f32 bits | tag << 32) straight into the other
// card's mailbox (P2P stores), then spins on its own mailbox (local memory) until the other's words carry this tag.
// x += p0 + p1 in card order (card 0's first), so both cards hold the same bits; then xn = rmsnorm(x) * nw.
// tag = seq * 64 + l + 1 (seq: a counter of tokens from the host, never repeats; 0 never matches); mailbox set l & 1.
// With o: the partial is MoE's, its NPK picks' outputs (the routed experts, then the shared expert's pieces) in order. err bit 1: the other card never came.
__global__ void __launch_bounds__(1024) k_xsum(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ o,
                                               unsigned long long* peer_box, const unsigned long long* my_box,
                                               const unsigned* __restrict__ seqp, int l, int card, const float* __restrict__ nw,
                                               float* __restrict__ xn, unsigned* err) {
    const unsigned tag = *seqp * 64u + (unsigned) l + 1u;
    const int t = blockIdx.x;   // the token path's row t (one token, or a verify window's rows); mailbox [2 sets][WMAX][E]
    const int set = (l & 1) * WMAX * E + t * E;
    x += (size_t) t * E; xn += (size_t) t * E;
    if (o) o += (size_t) t * NPK * E; else part += (size_t) t * E;
    constexpr int PER = (E + 1023) / 1024;
    float v[PER], xv[PER];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) {
            float a;
            if (o) {
                a = o[e];
#pragma unroll
                for (int k = 1; k < NPK; ++k) a += o[k * E + e];
            } else a = part[e];
            v[j] = a;
            *(volatile unsigned long long*) (peer_box + set + e) = (unsigned long long) __float_as_uint(a) | ((unsigned long long) tag << 32);
        }
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) {
            const long long t0 = clock64();
            unsigned long long w;
            for (;;) {
                w = *(const volatile unsigned long long*) (my_box + set + e);
                if ((unsigned) (w >> 32) == tag) break;
                if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
            }
            const float other = __uint_as_float((unsigned) w);
            const float p0 = card == 0 ? v[j] : other, p1 = card == 0 ? other : v[j];
            xv[j] = x[e] + (p0 + p1);
            x[e] = xv[j];
            ss += xv[j] * xv[j];
        }
    }
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        ss = red[threadIdx.x];
        ss = warp_sum(ss);
        if (threadIdx.x == 0) red[0] = ss;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / E + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) xn[e] = xv[j] * sc * nw[e];
    }
}
__global__ void k_add2(float* __restrict__ x, const float* __restrict__ p0, const float* __restrict__ p1, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += p0[i] + p1[i];
}

__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

// Mamba-2 conv step on a card's 3072 channels (x 2048 | B 512 | C 512); cs[ch][0..2] the last three inputs, oldest first
__global__ void k_conv_step(const float* __restrict__ zxbcdt, float* __restrict__ cs, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ xbc) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= XBC2) return;
    const float xn = zxbcdt[DI2 + ch];
    float* s = cs + ch * (DC - 1);
    const float* wc = w + ch * DC;
    const float v = wc[0] * s[0] + wc[1] * s[1] + wc[2] * s[2] + wc[3] * xn + b[ch];
    s[0] = s[1]; s[1] = s[2]; s[2] = xn;
    xbc[ch] = silu(v);
}

// Mamba-2 scan step on a card's 32 heads: one block a head, one thread a head row. S[h][n][d]. y += D x; y *= silu(z).
// one token's SSM step for one head (block): 512 threads = HD dims x 8 parts of DS / 8 states each (v4: 32 x 64 threads left
// most of the card idle); the parts' sums meet in shared memory in part order
constexpr int SCP = 8;
__global__ void __launch_bounds__(HD * SCP) k_scan_step(const float* __restrict__ zxbcdt, const float* __restrict__ xbc, float* __restrict__ S,
                            const float* __restrict__ A, const float* __restrict__ Dp, const float* __restrict__ dtb,
                            float* __restrict__ y) {
    const int h = blockIdx.x, d = threadIdx.x % HD, pt = threadIdx.x / HD;   // h: 0..31 on this card
    const int g = h / (NH / NG);                                               // 0..3 on this card
    __shared__ float Bs[DS], Cs[DS], red[SCP][HD];
    for (int n = threadIdx.x; n < DS; n += blockDim.x) { Bs[n] = xbc[DI2 + g * DS + n]; Cs[n] = xbc[DI2 + NG2 * DS + g * DS + n]; }
    __syncthreads();
    const float dt = softplus(zxbcdt[DI2 + XBC2 + h] + dtb[h]);
    const float dA = expf(dt * A[h]);
    const float x = xbc[h * HD + d];
    const float xdt = x * dt;
    float* Sh = S + (size_t) h * DS * HD;
    float acc = 0.f;
    constexpr int NPART = DS / SCP;
#pragma unroll
    for (int i = 0; i < NPART; ++i) {
        const int n = pt * NPART + i;
        const float sv = Sh[n * HD + d] * dA + Bs[n] * xdt;
        Sh[n * HD + d] = sv;
        acc += sv * Cs[n];
    }
    red[pt][d] = acc;
    __syncthreads();
    if (pt == 0) {
        float a = red[0][d];
#pragma unroll
        for (int k = 1; k < SCP; ++k) a += red[k][d];
        a += Dp[h] * x;
        y[h * HD + d] = a * silu(zxbcdt[h * HD + d]);
    }
}

// ---- attention (v3): one card's KV head and its QH2 = 16 query heads (GQA 16:1, no RoPE). K/V cache in FP16 (llama.cpp's
// default), the position read from the card (*pos_d) so a CUDA graph can replay a token. k_attn_part: block = a chunk of ACH
// positions, warp w = query head w; K/V rows staged in shared memory a tile at a time, one online softmax a warp;
// k_attn_comb merges the chunks.
constexpr int ACH = 256, ATILE = 32;
// v6: the K/V cache as Q8_0 rows (llama.cpp's q8_0 cache): a position's AD values = AD / 32 blocks, int8 q [ctx][AD] and f16 d
// [ctx][AD / 32]; d = amax / 127, q = round(x / d) as quantize_row_q8_0; read back as d * q. 272 bytes a position a layer a card.
// v9: the V cache as q4_0 (--v4): llama.cpp's quantize_row_q4_0 - d = the 32 values' largest-magnitude value / -8, q = min(15, x / d + 8.5),
// dequantized (q - 8) * d; two values a byte (dims 2k low, 2k + 1 high), AD / 2 bytes a position + its AD / 32 f16 scales
__constant__ int c_v4;
__device__ __forceinline__ void q4put(float v, uint8_t* __restrict__ q, __half* __restrict__ d, int i) {   // lane i of AD lanes
    float am = fabsf(v), mx = v;
    for (int o = 16; o; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, am, o), m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        if (a2 > am || (a2 == am && m2 > mx)) { am = a2; mx = m2; }
    }
    const float dd = mx / -8.f, id = dd != 0.f ? 1.f / dd : 0.f;
    const int qv = min(15, (int) (v * id + 8.5f));
    const int hi = __shfl_down_sync(0xffffffffu, qv, 1);
    if ((i & 1) == 0) q[i >> 1] = (uint8_t) (qv | (hi << 4));
    if ((i & 31) == 0) d[i >> 5] = __float2half(dd);
}
// a V row's value lane i into the cache at position p (q8_0 or q4_0)
__device__ __forceinline__ void vput(float v, int8_t* __restrict__ Vq, __half* __restrict__ Vd, size_t p, int i);
__device__ __forceinline__ void q8put(float v, int8_t* __restrict__ q, __half* __restrict__ d, int i) {   // lane i of a block's AD lanes
    float am = fabsf(v);
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float dd = am / 127.f, id = dd != 0.f ? 1.f / dd : 0.f;
    q[i] = (int8_t) roundf(v * id);
    if ((i & 31) == 0) d[i >> 5] = __float2half(dd);
}
__global__ void k_kv_store(const float* __restrict__ kv, int8_t* __restrict__ Kq, __half* __restrict__ Kd, int8_t* __restrict__ Vq,
                           __half* __restrict__ Vd, const int* __restrict__ pos_d) {
    const int i = threadIdx.x;
    const size_t p = *pos_d;
    q8put(kv[i], Kq + p * AD, Kd + p * (AD / 32), i);
    vput(kv[AD + i], Vq, Vd, p, i);
}
__device__ __forceinline__ void vput(float v, int8_t* __restrict__ Vq, __half* __restrict__ Vd, size_t p, int i) {
    if (c_v4) q4put(v, (uint8_t*) Vq + p * (AD / 2), Vd + p * (AD / 32), i);
    else q8put(v, Vq + p * AD, Vd + p * (AD / 32), i);
}
// V dims 4c .. 4c + 3 of a row, q8_0 or q4_0
__device__ __forceinline__ float4 v4f(const int8_t* __restrict__ q, const __half* __restrict__ d, size_t row, int c) {
    const float s = __half2float(d[row * (AD / 32) + (c >> 3)]);
    if (c_v4) {
        const uint16_t b = *(const uint16_t*) ((const uint8_t*) q + row * (AD / 2) + 2 * c);
        return make_float4(s * (float) ((int) (b & 15) - 8), s * (float) ((int) ((b >> 4) & 15) - 8), s * (float) ((int) ((b >> 8) & 15) - 8),
                           s * (float) ((int) (b >> 12) - 8));
    }
    const char4 v = *(const char4*) (q + row * AD + c * 4);
    return make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
}
// V dims ld .. ld + 7 of a row (ld a multiple of 8) as 8 floats, q8_0 or q4_0
__device__ __forceinline__ void v8f(const int8_t* __restrict__ q, const __half* __restrict__ d, size_t row, int ld, float* out) {
    const float s = __half2float(d[row * (AD / 32) + (ld >> 5)]);
    if (c_v4) {
        const uint32_t b = *(const uint32_t*) ((const uint8_t*) q + row * (AD / 2) + (ld >> 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = s * (float) ((int) ((b >> (4 * k)) & 15) - 8);
    } else {
        const uint2 u = *(const uint2*) (q + row * AD + ld);
        const int8_t* c = (const int8_t*) &u;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = s * c[k];
    }
}
__device__ __forceinline__ float4 q4f(const int8_t* __restrict__ q, const __half* __restrict__ d, size_t row, int c) {   // dims 4c..4c+3
    const char4 v = *(const char4*) (q + row * AD + c * 4);
    const float s = __half2float(d[row * (AD / 32) + (c >> 3)]);
    return make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
}
__global__ void __launch_bounds__(QH2 * 32) k_attn_part(const float* __restrict__ q, const int8_t* __restrict__ Kq, const __half* __restrict__ Kd,
                                                       const int8_t* __restrict__ Vq, const __half* __restrict__ Vd, const int* __restrict__ pos_d,
                                                       float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    const int npos = *pos_d + 1, ch = blockIdx.x, t0 = ch * ACH;
    if (t0 >= npos) return;
    const int t1 = min(npos, t0 + ACH);
    __shared__ float4 ks[ATILE][AD / 4], vs[ATILE][AD / 4];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4 qv = ((const float4*) (q + w * AD))[lane];
    const float scale = rsqrtf((float) AD);
    float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int tb = t0; tb < t1; tb += ATILE) {
        const int nt = min(ATILE, t1 - tb);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * (AD / 4); i += blockDim.x) {
            const int r = i / (AD / 4), c = i % (AD / 4);
            ks[r][c] = q4f(Kq, Kd, (size_t) (tb + r), c);
            vs[r][c] = v4f(Vq, Vd, (size_t) (tb + r), c);
        }
        __syncthreads();
        for (int r = 0; r < nt; ++r) {
            const float4 kk = ks[r][lane];
            float sc = qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w;
            sc = warp_sum(sc) * scale;
            const float mn = fmaxf(m, sc), cr = expf(m - mn), pr = expf(sc - mn);
            const float4 vv = vs[r][lane];
            l = l * cr + pr;
            a0 = a0 * cr + pr * vv.x; a1 = a1 * cr + pr * vv.y; a2 = a2 * cr + pr * vv.z; a3 = a3 * cr + pr * vv.w;
            m = mn;
        }
    }
    const int o = ch * QH2 + w;
    if (lane == 0) { pm[o] = m; pl[o] = l; }
    ((float4*) (pacc + (size_t) o * AD))[lane] = make_float4(a0, a1, a2, a3);
}
__global__ void k_attn_comb(const int* __restrict__ pos_d, const float* __restrict__ pm, const float* __restrict__ pl,
                            const float* __restrict__ pacc, float* __restrict__ out) {
    const int h = blockIdx.x, d = threadIdx.x, nch = (*pos_d + ACH) / ACH;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pm[c * QH2 + h]);
    float L = 0.f, A = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float e = expf(pm[c * QH2 + h] - M);
        L += e * pl[c * QH2 + h];
        A += e * pacc[(size_t) (c * QH2 + h) * AD + d];
    }
    out[h * AD + d] = A / L;
}


#include "nh_mv.cuh"

// argmax of n logits (ties to the lower index): one block; out = (value, index as float bits)
__global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ v, int n, float* __restrict__ out) {
    __shared__ float bv[32]; __shared__ int bi[32];
    float m = -INFINITY; int mi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (v[i] > m) { m = v[i]; mi = i; }
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o); const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = m; bi[threadIdx.x >> 5] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w) if (bv[w] > m || (bv[w] == m && bi[w] < mi)) { m = bv[w]; mi = bi[w]; }
        out[0] = m; out[1] = __int_as_float(mi);
    }
}


// ================================================================ v5 (25 Dec): the prompt TB tokens at a time
// Q8_0 matrix x T rows: block = 64 matrix rows x 64 tokens, 256 lanes of 4 x 4 (rows ty + 16 i, tokens tx + 16 j); each step of 32
// columns decodes the weights (d * q, exact) and the activations into shared memory, transposed. Dense (seg null): tokens
// blockIdx.y * 64 .., X row t at x + t xs, Y row t at y + t ys. Experts (seg): matrix blockIdx.z's assignments list[seg[z] ..
// seg[z + 1]) (a = token * NPK + pick), X row a / xdiv, Y row a, times wts[a] when wts; all of them in tiles of 64.
struct GA {
    const int8_t* q; const uint16_t* s; int R, K;
    const float* x; int xs; float* y; int ys; int T;
    const int* seg; const int* list; int xdiv; const float* wts; int act;
    const int8_t* const* eq; const uint16_t* const* es;   // experts: expert e's matrix (VRAM or mapped host RAM)
    int ydiv; int acc;   // experts: Y row a / ydiv; acc: y += (the picks' down products added into the partial in pick order)
    int ymod;            // nonzero: Y row (a / NPK) ymod + (a % NPK) % ymod (a group of ymod picks into its own rows)
    float xsc;           // k_q8gemm_h: inputs times xsc into f16, the sums divided by it (0 = 1; the down step's relu^2 inputs: 1/64)
    const int* tiles;    // v7: (expert, first) pairs, one a block of 64 of an expert's tokens (blockIdx.z), *ntiles of them (load balance)
    const int* ntiles;
};
template <int TJ>   // v6: tokens a tile 16 TJ (4: 64 x 64; 2: 64 x 32 for a pick's ~32 tokens an expert)
__global__ void __launch_bounds__(256) k_q8gemm(GA g) {
    constexpr int TT = 16 * TJ, XL = 16 / TJ;   // XL lanes load a token's 32 values, 2 TJ each
    __shared__ float Ws[32][65], Xs[32][TT + 1];
    __shared__ int rows[TT];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int e = g.seg ? blockIdx.z : 0;
    int n0, n;
    if (g.seg) { n0 = g.seg[e]; n = g.seg[e + 1] - n0; if (n == 0) return; }
    else { n0 = blockIdx.y * TT; n = min(TT, g.T - n0); }
    const int nb = g.K >> 5;
    const int8_t* Q = g.seg ? g.eq[e] : g.q;   // v6: experts through the pointer table (a chunk's many tokens an expert: 64 x 64 tiles)
    const uint16_t* S = g.seg ? g.es[e] : g.s;
    const int r0 = blockIdx.x * 64;
    const int lr = tid >> 2, part = tid & 3;   // weight loading: row lr, 8 columns at part * 8
    const int wr = r0 + lr;
    const int xt = tid / XL, xp = tid % XL;    // token loading: token xt, 2 TJ columns at xp * 2 TJ
    for (int tt = 0; tt < n; tt += TT) {
        const int nt = min(TT, n - tt);
        __syncthreads();
        if (tid < TT) rows[tid] = tid < nt ? (g.seg ? g.list[n0 + tt + tid] : n0 + tt + tid) : -1;
        __syncthreads();
        const int xr = rows[xt];
        const float* xrow = xr >= 0 ? g.x + (size_t) (g.seg ? xr / g.xdiv : xr) * g.xs : nullptr;
        float acc[4][TJ] = {};
        for (int b = 0; b < nb; ++b) {
            if (wr < g.R) {
                const uint2 v = __ldg((const uint2*) (Q + (size_t) wr * g.K + b * 32 + part * 8));
                const float d = h16f(S + (size_t) wr * nb + b);
                const int8_t* c = (const int8_t*) &v;
#pragma unroll
                for (int i = 0; i < 8; ++i) Ws[part * 8 + i][lr] = d * (float) c[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) Ws[part * 8 + i][lr] = 0.f;
            }
            if (xrow) {
#pragma unroll
                for (int i = 0; i < 2 * TJ; i += 2) {
                    const float2 a2 = *(const float2*) (xrow + b * 32 + xp * 2 * TJ + i);
                    Xs[xp * 2 * TJ + i][xt] = a2.x; Xs[xp * 2 * TJ + i + 1][xt] = a2.y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2 * TJ; ++i) Xs[xp * 2 * TJ + i][xt] = 0.f;
            }
            __syncthreads();
#pragma unroll 8
            for (int kk = 0; kk < 32; ++kk) {
                float a[4], c[TJ];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = Ws[kk][ty + 16 * i];
#pragma unroll
                for (int j = 0; j < TJ; ++j) c[j] = Xs[kk][tx + 16 * j];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < TJ; ++j) acc[i][j] = fmaf(a[i], c[j], acc[i][j]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            const int t = tx + 16 * j;
            if (t >= nt) continue;
            const int yr = rows[t];
            const float sc = g.wts ? g.wts[yr] : 1.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + ty + 16 * i;
                if (r >= g.R) continue;
                float v = acc[i][j];
                if (g.act == 1) v = v > 0.f ? v * v : 0.f;
                float* yp = g.y + (size_t) (g.seg ? (g.ymod ? (yr / NPK) * g.ymod + (yr % NPK) % g.ymod : yr / g.ydiv) : yr) * g.ys + r;
                *yp = g.acc ? *yp + v * sc : v * sc;
            }
        }
    }
}





// ---- v5e: the routed experts, a GEMM tile fitted to a chunk's ~12 tokens an expert: 128 rows x 16 tokens, 256 lanes of 8 rows x 1 token.
// Each step of 32 columns: one 16-byte weight load a lane, decoded once into shared memory (d * q, exact), the tokens' values too;
// then 32 x (two float4 + one shared read, 8 products). ~19 KB of shared memory: three blocks an SM. Experts 0 .. NX - 1.
__global__ void __launch_bounds__(256) k_q8gemm_t16(GA g) {
    __shared__ __align__(16) float Ws[32][128 + 4];
    __shared__ float Xs[32][16 + 1];
    __shared__ int rows[16];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int e = blockIdx.y;
    const int n0 = g.seg[e], n = g.seg[e + 1] - n0;
    if (n == 0) return;
    const int nb = g.K >> 5;
    const int8_t* Q = g.eq[e];
    const uint16_t* S = g.es[e];
    const int r0 = blockIdx.x * 128;
    const int wr = tid >> 1, hf = tid & 1, gr = r0 + wr;       // weight loading: row, 16-byte half
    const int xt = tid >> 4, xk = (tid & 15) * 2;               // token loading: token, 2 columns
    for (int tt = 0; tt < n; tt += 16) {
        const int nt = min(16, n - tt);
        __syncthreads();
        if (tid < 16) rows[tid] = tid < nt ? g.list[n0 + tt + tid] : -1;
        __syncthreads();
        const int xa = rows[xt];
        const float* xrow = xa >= 0 ? g.x + (size_t) (xa / g.xdiv) * g.xs : nullptr;
        float acc[8] = {};
        for (int b = 0; b < nb; ++b) {
            if (gr < g.R) {
                const uint4 v = __ldg((const uint4*) (Q + (size_t) gr * g.K + b * 32 + hf * 16));
                const float d = h16f(S + (size_t) gr * nb + b);
                const int8_t* c = (const int8_t*) &v;
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[hf * 16 + i][wr] = d * (float) c[i];
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[hf * 16 + i][wr] = 0.f;
            }
            if (xrow) {
                const float2 xv = *(const float2*) (xrow + b * 32 + xk);
                Xs[xk][xt] = xv.x; Xs[xk + 1][xt] = xv.y;
            } else {
                Xs[xk][xt] = 0.f; Xs[xk + 1][xt] = 0.f;
            }
            __syncthreads();
#pragma unroll 8
            for (int kk = 0; kk < 32; ++kk) {
                const float4 a0 = *(const float4*) &Ws[kk][ty * 8], a1 = *(const float4*) &Ws[kk][ty * 8 + 4];
                const float xv = Xs[kk][tx];
                acc[0] = fmaf(a0.x, xv, acc[0]); acc[1] = fmaf(a0.y, xv, acc[1]); acc[2] = fmaf(a0.z, xv, acc[2]); acc[3] = fmaf(a0.w, xv, acc[3]);
                acc[4] = fmaf(a1.x, xv, acc[4]); acc[5] = fmaf(a1.y, xv, acc[5]); acc[6] = fmaf(a1.z, xv, acc[6]); acc[7] = fmaf(a1.w, xv, acc[7]);
            }
            __syncthreads();
        }
        if (tx < nt) {
            const int a = rows[tx];
            const float sc = g.wts ? g.wts[a] : 1.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r0 + ty * 8 + i;
                if (r >= g.R) continue;
                float v = acc[i];
                if (g.act == 1) v = v > 0.f ? v * v : 0.f;
                float* yp = g.y + (size_t) (g.ymod ? (a / NPK) * g.ymod + (a % NPK) % g.ymod : a / g.ydiv) * g.ys + r;
                *yp = g.acc ? *yp + v * sc : v * sc;
            }
        }
    }
}
// ---- v5b: the prompt chunk's cross-card sum by the copy engines (64 rows of tagged 8-byte P2P stores cost 1.8 ms a token).
// MoE's partial = its NPK picks' rows summed in pick order (k_xsum's order); each card's T x E partial goes to the other card's
// receive slot (box reused as floats) by one DMA copy; after an event, x += p0 + p1 in card order and xn = rmsnorm(x) * nw:
// k_xsum's arithmetic.
__global__ void k_pick_sum(const float* __restrict__ o, float* __restrict__ part, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * E) return;
    const int t = i / E, e = i % E;
    const float* r = o + (size_t) t * NPK * E + e;
    float a = r[0];
#pragma unroll
    for (int k = 1; k < NPK; ++k) a += r[(size_t) k * E];
    part[i] = a;
}
__global__ void __launch_bounds__(1024) k_xadd(float* __restrict__ x, const float* __restrict__ mine, const float* __restrict__ other,
                                               int card, const float* __restrict__ nw, float* __restrict__ xn) {
    const int t = blockIdx.x;
    x += (size_t) t * E; xn += (size_t) t * E; mine += (size_t) t * E; other += (size_t) t * E;
    constexpr int PER = (E + 1023) / 1024;
    float xv[PER];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) {
            const float p0 = card == 0 ? mine[e] : other[e], p1 = card == 0 ? other[e] : mine[e];
            xv[j] = x[e] + (p0 + p1);
            x[e] = xv[j];
            ss += xv[j] * xv[j];
        }
    }
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        ss = red[threadIdx.x];
        ss = warp_sum(ss);
        if (threadIdx.x == 0) red[0] = ss;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / E + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) xn[e] = xv[j] * sc * nw[e];
    }
}
// NH_ROUTES: each MoE layer's routed picks counted [NL][NX] (u32), from the prompt path (the profile for an expert RAM tier)
__global__ void k_tally(const int* __restrict__ sel, int l, unsigned* __restrict__ cnt) {
    const int t = blockIdx.x, k = threadIdx.x;   // TOPK lanes
    atomicAdd(&cnt[l * NX + sel[t * NPK + k]], 1u);
}
// conv over T tokens, a lane a channel (in token order: the decode step's sums, token by token)
__global__ void k_conv_batch(const float* __restrict__ zxbcdt, float* __restrict__ cs, const float* __restrict__ w,
                             const float* __restrict__ b, float* __restrict__ xbc, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= XBC2) return;
    float* s = cs + ch * (DC - 1);
    const float* wc = w + ch * DC;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    for (int t = 0; t < T; ++t) {
        const float xn = zxbcdt[(size_t) t * INP2 + DI2 + ch];
        const float v = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xn + b[ch];
        s0 = s1; s1 = s2; s2 = xn;
        xbc[(size_t) t * XBC2 + ch] = silu(v);
    }
    s[0] = s0; s[1] = s1; s[2] = s2;
}
// the SSM over T tokens for one head (block), k_scan_step's lanes and sums, the state held in registers between tokens. v7: SCB tokens a
// stage: their B, C, dt staged once, their parts' sums kept per token and added after the stage (in part order, as before): 3
// barriers a stage instead of 3 a token.
constexpr int SCB = 8;
__global__ void __launch_bounds__(HD * SCP) k_scan_batch(const float* __restrict__ zxbcdt, const float* __restrict__ xbc, float* __restrict__ S,
                                                         const float* __restrict__ A, const float* __restrict__ Dp,
                                                         const float* __restrict__ dtb, float* __restrict__ y, int T) {
    const int h = blockIdx.x, d = threadIdx.x % HD, pt = threadIdx.x / HD;
    const int g = h / (NH / NG);
    constexpr int NPART = DS / SCP;
    __shared__ float Bs[SCB][DS], Cs[SCB][DS], red[SCB][SCP][HD], dts[SCB][2];
    float* Sh = S + (size_t) h * DS * HD;
    float st[NPART];
#pragma unroll
    for (int i = 0; i < NPART; ++i) st[i] = Sh[(pt * NPART + i) * HD + d];
    const float Dh = Dp[h];
    for (int t0 = 0; t0 < T; t0 += SCB) {
        const int nt = min(SCB, T - t0);
        __syncthreads();
        for (int k = threadIdx.x; k < nt * DS; k += blockDim.x) {
            const int j = k / DS, n = k % DS;
            const float* xr = xbc + (size_t) (t0 + j) * XBC2;
            Bs[j][n] = xr[DI2 + g * DS + n];
            Cs[j][n] = xr[DI2 + NG2 * DS + g * DS + n];
        }
        if (threadIdx.x < nt) {
            const float dt = softplus(zxbcdt[(size_t) (t0 + threadIdx.x) * INP2 + DI2 + XBC2 + h] + dtb[h]);
            dts[threadIdx.x][0] = dt;
            dts[threadIdx.x][1] = expf(dt * A[h]);
        }
        __syncthreads();
        for (int j = 0; j < nt; ++j) {
            const float dt = dts[j][0], dA = dts[j][1];
            const float x = xbc[(size_t) (t0 + j) * XBC2 + h * HD + d], xdt = x * dt;
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < NPART; ++i) {
                const int n = pt * NPART + i;
                st[i] = st[i] * dA + Bs[j][n] * xdt;
                acc += st[i] * Cs[j][n];
            }
            red[j][pt][d] = acc;
        }
        __syncthreads();
        for (int j = pt; j < nt; j += SCP) {   // token j's output by part j % SCP's lanes: the parts' sums in part order, as before
            float a = red[j][0][d];
#pragma unroll
            for (int k = 1; k < SCP; ++k) a += red[j][k][d];
            const size_t tj = (size_t) (t0 + j);
            a += Dh * xbc[tj * XBC2 + h * HD + d];
            y[tj * DI2 + h * HD + d] = a * silu(zxbcdt[tj * INP2 + h * HD + d]);
        }
    }
#pragma unroll
    for (int i = 0; i < NPART; ++i) Sh[(pt * NPART + i) * HD + d] = st[i];
}
// K/V of T tokens (rows of q|k|v) into the cache at p0 + t
__global__ void k_kv_store_batch(const float* __restrict__ qkv, int8_t* __restrict__ Kq, __half* __restrict__ Kd, int8_t* __restrict__ Vq,
                                 __half* __restrict__ Vd, int p0) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* r = qkv + (size_t) t * (QH2 * AD + 2 * AD) + QH2 * AD;
    const size_t p = (size_t) p0 + t;
    q8put(r[i], Kq + p * AD, Kd + p * (AD / 32), i);
    vput(r[AD + i], Vq, Vd, p, i);
}
// v8: a verify window's K/V rows, the positions from the card (so a graph can replay the window)
__global__ void k_kv_store_win(const float* __restrict__ qkv, int8_t* __restrict__ Kq, __half* __restrict__ Kd, int8_t* __restrict__ Vq,
                               __half* __restrict__ Vd, const int* __restrict__ wpos) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* r = qkv + (size_t) t * (QH2 * AD + 2 * AD) + QH2 * AD;
    const size_t p = (size_t) wpos[t];
    q8put(r[i], Kq + p * AD, Kd + p * (AD / 32), i);
    vput(r[AD + i], Vq, Vd, p, i);
}
// causal attention of T query tokens (block t, warp = query head) over positions 0 .. p0 + t, one online softmax a warp
__global__ void __launch_bounds__(QH2 * 32) k_attn_batch(const float* __restrict__ qkv, const int8_t* __restrict__ Kq, const __half* __restrict__ Kd,
                                                        const int8_t* __restrict__ Vq, const __half* __restrict__ Vd, int p0, float* __restrict__ out) {
    const int t = blockIdx.x, npos = p0 + t + 1;
    __shared__ float4 ks[ATILE][AD / 4], vs[ATILE][AD / 4];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4 qv = ((const float4*) (qkv + (size_t) t * (QH2 * AD + 2 * AD) + w * AD))[lane];
    const float scale = rsqrtf((float) AD);
    float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int tb = 0; tb < npos; tb += ATILE) {
        const int nt = min(ATILE, npos - tb);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * (AD / 4); i += blockDim.x) {
            const int r = i / (AD / 4), c = i % (AD / 4);
            ks[r][c] = q4f(Kq, Kd, (size_t) (tb + r), c);
            vs[r][c] = v4f(Vq, Vd, (size_t) (tb + r), c);
        }
        __syncthreads();
        for (int r = 0; r < nt; ++r) {
            const float4 kk = ks[r][lane];
            float sc = qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w;
            sc = warp_sum(sc) * scale;
            const float mn = fmaxf(m, sc), cr = expf(m - mn), pr = expf(sc - mn);
            const float4 vv = vs[r][lane];
            l = l * cr + pr;
            a0 = a0 * cr + pr * vv.x; a1 = a1 * cr + pr * vv.y; a2 = a2 * cr + pr * vv.z; a3 = a3 * cr + pr * vv.w;
            m = mn;
        }
    }
    const float il = 1.f / l;
    ((float4*) (out + (size_t) t * QH2 * AD + w * AD))[lane] = make_float4(a0 * il, a1 * il, a2 * il, a3 * il);
}


// v7 (26 Dec): k_q8gemm<4>'s 64 x 64 tile in half precision at the P100's half2 rate: weights (d * q) and the inputs rounded to f16
// into shared memory (as llama.cpp's f16 prompt path takes them), the products by HFMA2 with f16 sums folded into f32 every 8 columns
// (Scream's gemm4 does the same). Thread (ty, tx): rows ty * 4 .. + 4, tokens tx * 4 .. + 4 (one 8-byte read each a column).
// For inputs of moderate size (normalized activations, attention / Mamba outputs); the experts' down step (relu^2 inputs) stays f32.
__global__ void __launch_bounds__(256) k_q8gemm_h(GA g) {
    __shared__ __align__(16) __half Ws[32][64 + 8], Xs[32][64 + 8];
    __shared__ int rows[64];
    const float xsc = g.xsc != 0.f ? g.xsc : 1.f, ixsc = 1.f / xsc;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int e = g.seg ? blockIdx.z : 0;
    int n0, n;
    if (g.tiles) {   // one 64-token tile of one expert a block
        if ((int) blockIdx.z >= *g.ntiles) return;
        e = g.tiles[2 * blockIdx.z];
        n0 = g.seg[e] + g.tiles[2 * blockIdx.z + 1];
        n = min(64, g.seg[e + 1] - n0);
    } else if (g.seg) { n0 = g.seg[e]; n = g.seg[e + 1] - n0; if (n == 0) return; }
    else { n0 = blockIdx.y * 64; n = min(64, g.T - n0); }
    const int nb = g.K >> 5;
    const int8_t* Q = g.seg ? g.eq[e] : g.q;
    const uint16_t* S = g.seg ? g.es[e] : g.s;
    const int r0 = blockIdx.x * 64;
    const int lr = tid & 63, part = tid >> 6;  // loading: weight row / token lr, 8 columns at part * 8 (a warp: 32 rows, one part:
                                               // its 16-bit stores land in 16 consecutive words, no bank conflict)
    const int wr = r0 + lr;
    for (int tt = 0; tt < n; tt += 64) {
        const int nt = min(64, n - tt);
        __syncthreads();
        if (tid < 64) rows[tid] = tid < nt ? (g.seg ? g.list[n0 + tt + tid] : n0 + tt + tid) : -1;
        __syncthreads();
        const int xr = rows[lr];
        const float* xrow = xr >= 0 ? g.x + (size_t) (g.seg ? xr / g.xdiv : xr) * g.xs : nullptr;
        float acc[4][4] = {};
        for (int b = 0; b < nb; ++b) {
            if (wr < g.R) {
                const uint2 v = __ldg((const uint2*) (Q + (size_t) wr * g.K + b * 32 + part * 8));
                const float d = h16f(S + (size_t) wr * nb + b);
                const int8_t* c = (const int8_t*) &v;
#pragma unroll
                for (int i = 0; i < 8; ++i) Ws[part * 8 + i][lr] = __float2half(d * (float) c[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) Ws[part * 8 + i][lr] = __float2half(0.f);
            }
            if (xrow) {
                const float4 a0 = *(const float4*) (xrow + b * 32 + part * 8), a1 = *(const float4*) (xrow + b * 32 + part * 8 + 4);
                Xs[part * 8 + 0][lr] = __float2half(a0.x * xsc); Xs[part * 8 + 1][lr] = __float2half(a0.y * xsc);
                Xs[part * 8 + 2][lr] = __float2half(a0.z * xsc); Xs[part * 8 + 3][lr] = __float2half(a0.w * xsc);
                Xs[part * 8 + 4][lr] = __float2half(a1.x * xsc); Xs[part * 8 + 5][lr] = __float2half(a1.y * xsc);
                Xs[part * 8 + 6][lr] = __float2half(a1.z * xsc); Xs[part * 8 + 7][lr] = __float2half(a1.w * xsc);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) Xs[part * 8 + i][lr] = __float2half(0.f);
            }
            __syncthreads();
#pragma unroll
            for (int k8 = 0; k8 < 32; k8 += 8) {
                __half2 hacc[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) { hacc[i][0] = __float2half2_rn(0.f); hacc[i][1] = __float2half2_rn(0.f); }
#pragma unroll
                for (int kk = k8; kk < k8 + 8; ++kk) {
                    const uint2 wa = *(const uint2*) &Ws[kk][ty * 4], xa = *(const uint2*) &Xs[kk][tx * 4];
                    const __half2 w01 = *(const __half2*) &wa.x, w23 = *(const __half2*) &wa.y;
                    const __half2 x01 = *(const __half2*) &xa.x, x23 = *(const __half2*) &xa.y;
                    const __half2 w0 = __low2half2(w01), w1 = __high2half2(w01), w2 = __low2half2(w23), w3 = __high2half2(w23);
                    hacc[0][0] = __hfma2(w0, x01, hacc[0][0]); hacc[0][1] = __hfma2(w0, x23, hacc[0][1]);
                    hacc[1][0] = __hfma2(w1, x01, hacc[1][0]); hacc[1][1] = __hfma2(w1, x23, hacc[1][1]);
                    hacc[2][0] = __hfma2(w2, x01, hacc[2][0]); hacc[2][1] = __hfma2(w2, x23, hacc[2][1]);
                    hacc[3][0] = __hfma2(w3, x01, hacc[3][0]); hacc[3][1] = __hfma2(w3, x23, hacc[3][1]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __half22float2(hacc[i][0]), f1 = __half22float2(hacc[i][1]);
                    acc[i][0] += f0.x; acc[i][1] += f0.y; acc[i][2] += f1.x; acc[i][3] += f1.y;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = tx * 4 + j;
            if (t >= nt) continue;
            const int yr = rows[t];
            const float sc = g.wts ? g.wts[yr] : 1.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + ty * 4 + i;
                if (r >= g.R) continue;
                float v = acc[i][j] * ixsc;
                if (g.act == 1) v = v > 0.f ? v * v : 0.f;
                float* yp = g.y + (size_t) (g.seg ? (g.ymod ? (yr / NPK) * g.ymod + (yr % NPK) % g.ymod : yr / g.ydiv) : yr) * g.ys + r;
                *yp = g.acc ? *yp + v * sc : v * sc;
            }
        }
    }
}

// v7: a bigger half2 tile: 128 rows x 64 tokens, 256 lanes of 8 rows x 4 tokens (one 16-byte weight read and one 8-byte token read a
// column for 16 HFMA2). Weights loaded 16 bytes a lane (rows lane & 127, columns 16 (lane >> 7) ..); tokens 8 values a lane. f16 sums
// of 8 columns folded into f32, as k_q8gemm_h. Same GA as k_q8gemm_h (tiles / seg / dense, ymod, xsc, acc, act, wts).
__global__ void __launch_bounds__(256) k_q8gemm_h8(GA g) {
    __shared__ __align__(16) __half Ws[32][128 + 8], Xs[32][64 + 8];
    __shared__ int rows[64];
    const float xsc = g.xsc != 0.f ? g.xsc : 1.f, ixsc = 1.f / xsc;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int e = g.seg ? blockIdx.z : 0;
    int n0, n;
    if (g.tiles) {
        if ((int) blockIdx.z >= *g.ntiles) return;
        e = g.tiles[2 * blockIdx.z];
        n0 = g.seg[e] + g.tiles[2 * blockIdx.z + 1];
        n = min(64, g.seg[e + 1] - n0);
    } else if (g.seg) { n0 = g.seg[e]; n = g.seg[e + 1] - n0; if (n == 0) return; }
    else { n0 = blockIdx.y * 64; n = min(64, g.T - n0); }
    const int nb = g.K >> 5;
    const int8_t* Q = g.seg ? g.eq[e] : g.q;
    const uint16_t* S = g.seg ? g.es[e] : g.s;
    const int r0 = blockIdx.x * 128;
    const int wl = tid & 127, wp = tid >> 7, wr = r0 + wl;   // weight loading: row wl, 16 columns at wp * 16
    const int xl = tid & 63, xp = tid >> 6;                  // token loading: token xl, 8 columns at xp * 8
    for (int tt = 0; tt < n; tt += 64) {
        const int nt = min(64, n - tt);
        __syncthreads();
        if (tid < 64) rows[tid] = tid < nt ? (g.seg ? g.list[n0 + tt + tid] : n0 + tt + tid) : -1;
        __syncthreads();
        const int xr = rows[xl];
        const float* xrow = xr >= 0 ? g.x + (size_t) (g.seg ? xr / g.xdiv : xr) * g.xs : nullptr;
        float acc[8][4] = {};
        for (int b = 0; b < nb; ++b) {
            if (wr < g.R) {
                const uint4 v = __ldg((const uint4*) (Q + (size_t) wr * g.K + b * 32 + wp * 16));
                const float d = h16f(S + (size_t) wr * nb + b);
                const int8_t* c = (const int8_t*) &v;
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[wp * 16 + i][wl] = __float2half(d * (float) c[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[wp * 16 + i][wl] = __float2half(0.f);
            }
            if (xrow) {
                const float4 a0 = *(const float4*) (xrow + b * 32 + xp * 8), a1 = *(const float4*) (xrow + b * 32 + xp * 8 + 4);
                Xs[xp * 8 + 0][xl] = __float2half(a0.x * xsc); Xs[xp * 8 + 1][xl] = __float2half(a0.y * xsc);
                Xs[xp * 8 + 2][xl] = __float2half(a0.z * xsc); Xs[xp * 8 + 3][xl] = __float2half(a0.w * xsc);
                Xs[xp * 8 + 4][xl] = __float2half(a1.x * xsc); Xs[xp * 8 + 5][xl] = __float2half(a1.y * xsc);
                Xs[xp * 8 + 6][xl] = __float2half(a1.z * xsc); Xs[xp * 8 + 7][xl] = __float2half(a1.w * xsc);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) Xs[xp * 8 + i][xl] = __float2half(0.f);
            }
            __syncthreads();
#pragma unroll
            for (int k8 = 0; k8 < 32; k8 += 8) {
                __half2 hacc[8][2];
#pragma unroll
                for (int i = 0; i < 8; ++i) { hacc[i][0] = __float2half2_rn(0.f); hacc[i][1] = __float2half2_rn(0.f); }
#pragma unroll
                for (int kk = k8; kk < k8 + 8; ++kk) {
                    const uint4 wa = *(const uint4*) &Ws[kk][ty * 8];
                    const uint2 xa = *(const uint2*) &Xs[kk][tx * 4];
                    const __half2* w = (const __half2*) &wa;
                    const __half2 x01 = *(const __half2*) &xa.x, x23 = *(const __half2*) &xa.y;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 lo = __low2half2(w[i]), hi = __high2half2(w[i]);
                        hacc[2 * i][0] = __hfma2(lo, x01, hacc[2 * i][0]); hacc[2 * i][1] = __hfma2(lo, x23, hacc[2 * i][1]);
                        hacc[2 * i + 1][0] = __hfma2(hi, x01, hacc[2 * i + 1][0]); hacc[2 * i + 1][1] = __hfma2(hi, x23, hacc[2 * i + 1][1]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f0 = __half22float2(hacc[i][0]), f1 = __half22float2(hacc[i][1]);
                    acc[i][0] += f0.x; acc[i][1] += f0.y; acc[i][2] += f1.x; acc[i][3] += f1.y;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = tx * 4 + j;
            if (t >= nt) continue;
            const int yr = rows[t];
            const float sc = g.wts ? g.wts[yr] : 1.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r0 + ty * 8 + i;
                if (r >= g.R) continue;
                float v = acc[i][j] * ixsc;
                if (g.act == 1) v = v > 0.f ? v * v : 0.f;
                float* yp = g.y + (size_t) (g.seg ? (g.ymod ? (yr / NPK) * g.ymod + (yr % NPK) % g.ymod : yr / g.ydiv) : yr) * g.ys + r;
                *yp = g.acc ? *yp + v * sc : v * sc;
            }
        }
    }
}
// v7: k_q8gemm_h8's 128 x 64 tile in f32 (the products whose inputs f16 cannot hold: the shared expert's down step)
__global__ void __launch_bounds__(256) k_q8gemm_f8(GA g) {
    __shared__ __align__(16) float Ws[32][128 + 4], Xs[32][64 + 4];
    __shared__ int rows[64];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int e = g.seg ? blockIdx.z : 0;
    int n0, n;
    if (g.tiles) {
        if ((int) blockIdx.z >= *g.ntiles) return;
        e = g.tiles[2 * blockIdx.z];
        n0 = g.seg[e] + g.tiles[2 * blockIdx.z + 1];
        n = min(64, g.seg[e + 1] - n0);
    } else if (g.seg) { n0 = g.seg[e]; n = g.seg[e + 1] - n0; if (n == 0) return; }
    else { n0 = blockIdx.y * 64; n = min(64, g.T - n0); }
    const int nb = g.K >> 5;
    const int8_t* Q = g.seg ? g.eq[e] : g.q;
    const uint16_t* S = g.seg ? g.es[e] : g.s;
    const int r0 = blockIdx.x * 128;
    const int wl = tid & 127, wp = tid >> 7, wr = r0 + wl;   // weight loading: row wl, 16 columns at wp * 16
    const int xl = tid & 63, xp = tid >> 6;                  // token loading: token xl, 8 columns at xp * 8
    for (int tt = 0; tt < n; tt += 64) {
        const int nt = min(64, n - tt);
        __syncthreads();
        if (tid < 64) rows[tid] = tid < nt ? (g.seg ? g.list[n0 + tt + tid] : n0 + tt + tid) : -1;
        __syncthreads();
        const int xr = rows[xl];
        const float* xrow = xr >= 0 ? g.x + (size_t) (g.seg ? xr / g.xdiv : xr) * g.xs : nullptr;
        float acc[8][4] = {};
        for (int b = 0; b < nb; ++b) {
            if (wr < g.R) {
                const uint4 v = __ldg((const uint4*) (Q + (size_t) wr * g.K + b * 32 + wp * 16));
                const float d = h16f(S + (size_t) wr * nb + b);
                const int8_t* c = (const int8_t*) &v;
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[wp * 16 + i][wl] = d * (float) c[i];
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[wp * 16 + i][wl] = 0.f;
            }
            if (xrow) {
                const float4 a0 = *(const float4*) (xrow + b * 32 + xp * 8), a1 = *(const float4*) (xrow + b * 32 + xp * 8 + 4);
                Xs[xp * 8 + 0][xl] = a0.x; Xs[xp * 8 + 1][xl] = a0.y;
                Xs[xp * 8 + 2][xl] = a0.z; Xs[xp * 8 + 3][xl] = a0.w;
                Xs[xp * 8 + 4][xl] = a1.x; Xs[xp * 8 + 5][xl] = a1.y;
                Xs[xp * 8 + 6][xl] = a1.z; Xs[xp * 8 + 7][xl] = a1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) Xs[xp * 8 + i][xl] = 0.f;
            }
            __syncthreads();
#pragma unroll 8
            for (int kk = 0; kk < 32; ++kk) {
                const float4 w0 = *(const float4*) &Ws[kk][ty * 8], w1 = *(const float4*) &Ws[kk][ty * 8 + 4];
                const float4 x4 = *(const float4*) &Xs[kk][tx * 4];
                const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, xv[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) acc[i][jj] = fmaf(w[i], xv[jj], acc[i][jj]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = tx * 4 + j;
            if (t >= nt) continue;
            const int yr = rows[t];
            const float sc = g.wts ? g.wts[yr] : 1.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r0 + ty * 8 + i;
                if (r >= g.R) continue;
                float v = acc[i][j];
                if (g.act == 1) v = v > 0.f ? v * v : 0.f;
                float* yp = g.y + (size_t) (g.seg ? (g.ymod ? (yr / NPK) * g.ymod + (yr % NPK) % g.ymod : yr / g.ydiv) : yr) * g.ys + r;
                *yp = g.acc ? *yp + v * sc : v * sc;
            }
        }
    }
}
// v6: a chunk's causal attention in tiles: block = AT_R rows x QH2 heads = 64 query vectors (q rounded to f16 in shared memory, as
// llama.cpp's CUDA attention takes it, pre-scaled), K/V tiles of AT_P positions dequantized into shared memory (K rows padded against
// bank conflicts). Thread (qv = tid >> 2, g = tid & 3): the scores of positions g, g + 4, g + 8, g + 12 for query vector qv, then output
// dims g * 32 .. + 32 of qv in registers; online softmax per query vector, its 4 lanes agreeing through shuffles.
constexpr int AT_R = 4, AT_P = 16, AT_KP = AD + 4, AT_VS = 36;   // V rows: 4 segments of 32 dims, each 36 floats apart (no bank conflict)
__global__ void __launch_bounds__(256) k_attn_tile(const float* __restrict__ qkv, const int8_t* __restrict__ Kq, const __half* __restrict__ Kd,
                                                   const int8_t* __restrict__ Vq, const __half* __restrict__ Vd, int p0, int T,
                                                   float* __restrict__ out) {
    __shared__ __align__(16) __half Qs[AT_R * QH2][AD + 8];
    __shared__ __align__(16) float Ks[AT_P][AT_KP];
    __shared__ __align__(16) float Vs[AT_P][4 * AT_VS];
    const int tid = threadIdx.x, qv = tid >> 2, g = tid & 3, lane = tid & 31;
    const int t0 = blockIdx.x * AT_R;
    const int r = qv / QH2, hh = qv % QH2;              // this thread's row in the block and head
    const int t = t0 + r;
    const bool live = t < T;
    const int pos = p0 + t;                             // the last position this row attends
    const int pmax = p0 + min(T - 1, t0 + AT_R - 1);    // the block's last
    const float scale = rsqrtf((float) AD);
    for (int i = tid; i < AT_R * QH2 * AD; i += 256) {  // q -> f16, scaled
        const int v = i / AD, d = i % AD, tr = t0 + v / QH2;
        Qs[v][d] = __float2half(tr < T ? qkv[(size_t) tr * QKV + (v % QH2) * AD + d] * scale : 0.f);
    }
    float m = -INFINITY, l = 0.f, acc[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) acc[d] = 0.f;
    const int lp = tid >> 4, ld = (tid & 15) * 8;       // tile loading: position lp, dims ld .. + 8 (the next tile read ahead into registers)
    uint2 kk, vv;
    float ks, vs;
    auto fetch = [&](int tb) {
        const size_t kp = (size_t) min(tb + lp, pmax);
        kk = *(const uint2*) (Kq + kp * AD + ld); vv = *(const uint2*) (Vq + kp * AD + ld);
        ks = __half2float(Kd[kp * (AD / 32) + (ld >> 5)]); vs = __half2float(Vd[kp * (AD / 32) + (ld >> 5)]);
    };
    fetch(0);
    for (int tb = 0; tb <= pmax; tb += AT_P) {
        __syncthreads();
        {
            const int8_t* kc = (const int8_t*) &kk;
            const int8_t* vc = (const int8_t*) &vv;
            const int vo = (ld >> 5) * AT_VS + (ld & 31);   // V: dims ld .. + 8 in segment ld / 32
            *(float4*) &Ks[lp][ld] = make_float4(ks * kc[0], ks * kc[1], ks * kc[2], ks * kc[3]);
            *(float4*) &Ks[lp][ld + 4] = make_float4(ks * kc[4], ks * kc[5], ks * kc[6], ks * kc[7]);
            *(float4*) &Vs[lp][vo] = make_float4(vs * vc[0], vs * vc[1], vs * vc[2], vs * vc[3]);
            *(float4*) &Vs[lp][vo + 4] = make_float4(vs * vc[4], vs * vc[5], vs * vc[6], vs * vc[7]);
        }
        __syncthreads();
        if (tb + AT_P <= pmax) fetch(tb + AT_P);
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int d = 0; d < AD; d += 4) {
            const float2 qa = __half22float2(*(const __half2*) &Qs[qv][d]), qb = __half22float2(*(const __half2*) &Qs[qv][d + 2]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 k4 = *(const float4*) &Ks[g + 4 * j][d];
                sc[j] = fmaf(qa.x, k4.x, sc[j]); sc[j] = fmaf(qa.y, k4.y, sc[j]); sc[j] = fmaf(qb.x, k4.z, sc[j]); sc[j] = fmaf(qb.y, k4.w, sc[j]);
            }
        }
        float tm = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kp = tb + g + 4 * j;
            if (!live || kp > pos) sc[j] = -INFINITY;
            tm = fmaxf(tm, sc[j]);
        }
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
        const float mn = fmaxf(m, tm);
        const float cr = mn == -INFINITY ? 1.f : expf(m - mn);
        float pr[4], ps = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { pr[j] = sc[j] == -INFINITY ? 0.f : expf(sc[j] - mn); ps += pr[j]; }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        l = l * cr + ps;
        m = mn;
#pragma unroll
        for (int d = 0; d < 32; ++d) acc[d] *= cr;
#pragma unroll
        for (int jp = 0; jp < AT_P; ++jp) {   // position jp's p is lane (jp & 3) of the 4, slot jp >> 2
            const float pv = __shfl_sync(0xffffffffu, pr[jp >> 2], (lane & ~3) | (jp & 3));
#pragma unroll
            for (int d = 0; d < 32; d += 4) {
                const float4 v4 = *(const float4*) &Vs[jp][g * AT_VS + d];
                acc[d] = fmaf(pv, v4.x, acc[d]); acc[d + 1] = fmaf(pv, v4.y, acc[d + 1]);
                acc[d + 2] = fmaf(pv, v4.z, acc[d + 2]); acc[d + 3] = fmaf(pv, v4.w, acc[d + 3]);
            }
        }
    }
    if (live) {
        const float il = 1.f / l;
        float* o = out + (size_t) t * QH2 * AD + hh * AD + g * 32;
#pragma unroll
        for (int d = 0; d < 32; d += 4) *(float4*) (o + d) = make_float4(acc[d] * il, acc[d + 1] * il, acc[d + 2] * il, acc[d + 3] * il);
    }
}
constexpr int DGP = 3, DG = TOPK / DGP;   // the down products in DG groups of DGP picks
// a pick group's DGP outputs added into the partial in pick order (the first group sets it): k_xsum's order
__global__ void k_group_sum(const float* __restrict__ og, float* __restrict__ part, int T, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * E) return;
    const int t = i / E, e = i % E;
    const float* r = og + (size_t) t * DGP * E + e;
    float a = first ? r[0] : part[i] + r[0];
#pragma unroll
    for (int k = 1; k < DGP; ++k) a += r[(size_t) k * E];
    part[i] = a;
}

// v7: the chunk's attention with q in registers: block = AT_R rows x QH2 heads (64 query vectors, 4 lanes each); lane g of a vector holds
// q dims 32g .. + 32 (pre-scaled), scores all AT_P positions of a tile over its 32 dims, and two shuffles add the 4 lanes' parts (every
// lane then has every score); output dims 32g .. + 32 in registers. Only K/V tiles in shared memory (32-dim segments 36 floats apart:
// no bank conflicts), ~18 KB: several blocks an SM. q stays f32.
__global__ void __launch_bounds__(256) k_attn_tile2(const float* __restrict__ qkv, const int8_t* __restrict__ Kq, const __half* __restrict__ Kd,
                                                    const int8_t* __restrict__ Vq, const __half* __restrict__ Vd, int p0, int T,
                                                    float* __restrict__ out) {
    __shared__ __align__(16) float Ks[AT_P][4 * AT_VS];
    __shared__ __align__(16) float Vs[AT_P][4 * AT_VS];
    const int tid = threadIdx.x, qv = tid >> 2, g = tid & 3;
    const int t0 = blockIdx.x * AT_R;
    const int r = qv / QH2, hh = qv % QH2;
    const int t = t0 + r;
    const bool live = t < T;
    const int pos = p0 + t;
    const int pmax = p0 + min(T - 1, t0 + AT_R - 1);
    const float scale = rsqrtf((float) AD);
    float q[32];
    {
        const float* qr = qkv + (size_t) min(t, T - 1) * QKV + hh * AD + g * 32;
#pragma unroll
        for (int d = 0; d < 32; d += 4) {
            const float4 v = *(const float4*) (qr + d);
            q[d] = v.x * scale; q[d + 1] = v.y * scale; q[d + 2] = v.z * scale; q[d + 3] = v.w * scale;
        }
    }
    float m = -INFINITY, l = 0.f, acc[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) acc[d] = 0.f;
    const int lp = tid >> 4, ld = (tid & 15) * 8;
    const int so = (ld >> 5) * AT_VS + (ld & 31);
    uint2 kk, vv;
    float ks, vs;
    auto fetch = [&](int tb) {
        const size_t kp = (size_t) min(tb + lp, pmax);
        kk = *(const uint2*) (Kq + kp * AD + ld); vv = *(const uint2*) (Vq + kp * AD + ld);
        ks = __half2float(Kd[kp * (AD / 32) + (ld >> 5)]); vs = __half2float(Vd[kp * (AD / 32) + (ld >> 5)]);
    };
    fetch(0);
    for (int tb = 0; tb <= pmax; tb += AT_P) {
        __syncthreads();
        {
            const int8_t* kc = (const int8_t*) &kk;
            const int8_t* vc = (const int8_t*) &vv;
            *(float4*) &Ks[lp][so] = make_float4(ks * kc[0], ks * kc[1], ks * kc[2], ks * kc[3]);
            *(float4*) &Ks[lp][so + 4] = make_float4(ks * kc[4], ks * kc[5], ks * kc[6], ks * kc[7]);
            *(float4*) &Vs[lp][so] = make_float4(vs * vc[0], vs * vc[1], vs * vc[2], vs * vc[3]);
            *(float4*) &Vs[lp][so + 4] = make_float4(vs * vc[4], vs * vc[5], vs * vc[6], vs * vc[7]);
        }
        __syncthreads();
        if (tb + AT_P <= pmax) fetch(tb + AT_P);
        float sc[AT_P];
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
            float a = 0.f;
#pragma unroll
            for (int d = 0; d < 32; d += 4) {
                const float4 k4 = *(const float4*) &Ks[j][g * AT_VS + d];
                a = fmaf(q[d], k4.x, a); a = fmaf(q[d + 1], k4.y, a); a = fmaf(q[d + 2], k4.z, a); a = fmaf(q[d + 3], k4.w, a);
            }
            sc[j] = a;
        }
        float tm = -INFINITY;
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
            sc[j] += __shfl_xor_sync(0xffffffffu, sc[j], 1);
            sc[j] += __shfl_xor_sync(0xffffffffu, sc[j], 2);
            if (!live || tb + j > pos) sc[j] = -INFINITY;
            tm = fmaxf(tm, sc[j]);
        }
        const float mn = fmaxf(m, tm);
        const float cr = mn == -INFINITY ? 1.f : expf(m - mn);
        float ps = 0.f;
#pragma unroll
        for (int j = 0; j < AT_P; ++j) { sc[j] = sc[j] == -INFINITY ? 0.f : expf(sc[j] - mn); ps += sc[j]; }
        l = l * cr + ps;
        m = mn;
#pragma unroll
        for (int d = 0; d < 32; ++d) acc[d] *= cr;
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
#pragma unroll
            for (int d = 0; d < 32; d += 4) {
                const float4 v4 = *(const float4*) &Vs[j][g * AT_VS + d];
                acc[d] = fmaf(sc[j], v4.x, acc[d]); acc[d + 1] = fmaf(sc[j], v4.y, acc[d + 1]);
                acc[d + 2] = fmaf(sc[j], v4.z, acc[d + 2]); acc[d + 3] = fmaf(sc[j], v4.w, acc[d + 3]);
            }
        }
    }
    if (live) {
        const float il = 1.f / l;
        float* o = out + (size_t) t * QH2 * AD + hh * AD + g * 32;
#pragma unroll
        for (int d = 0; d < 32; d += 4) *(float4*) (o + d) = make_float4(acc[d] * il, acc[d + 1] * il, acc[d + 2] * il, acc[d + 3] * il);
    }
}

// v7: the router for a chunk: its F32 rows (NX x E) times the chunk's rows as one 64 x 64 tile product (block: 64 experts x 64 tokens),
// instead of a block a (expert, token)
__global__ void __launch_bounds__(256) k_router_gemm(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int T) {
    __shared__ float Ws[32][65], Xs[32][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * 64, n0 = blockIdx.y * 64, nt = min(64, T - n0);
    const int lr = tid >> 2, part = tid & 3;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < E; k0 += 32) {
        const float4 w0 = *(const float4*) (W + (size_t) (r0 + lr) * E + k0 + part * 8), w1 = *(const float4*) (W + (size_t) (r0 + lr) * E + k0 + part * 8 + 4);
        Ws[part * 8 + 0][lr] = w0.x; Ws[part * 8 + 1][lr] = w0.y; Ws[part * 8 + 2][lr] = w0.z; Ws[part * 8 + 3][lr] = w0.w;
        Ws[part * 8 + 4][lr] = w1.x; Ws[part * 8 + 5][lr] = w1.y; Ws[part * 8 + 6][lr] = w1.z; Ws[part * 8 + 7][lr] = w1.w;
        if (lr < nt) {
            const float4 a0 = *(const float4*) (x + (size_t) (n0 + lr) * E + k0 + part * 8), a1 = *(const float4*) (x + (size_t) (n0 + lr) * E + k0 + part * 8 + 4);
            Xs[part * 8 + 0][lr] = a0.x; Xs[part * 8 + 1][lr] = a0.y; Xs[part * 8 + 2][lr] = a0.z; Xs[part * 8 + 3][lr] = a0.w;
            Xs[part * 8 + 4][lr] = a1.x; Xs[part * 8 + 5][lr] = a1.y; Xs[part * 8 + 6][lr] = a1.z; Xs[part * 8 + 7][lr] = a1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) Xs[part * 8 + i][lr] = 0.f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float a[4], c[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Ws[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) c[j] = Xs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], c[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = tx + 16 * j;
        if (t >= nt) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) y[(size_t) (n0 + t) * NX + r0 + ty + 16 * i] = acc[i][j];
    }
}

// v7: k_attn_tile2 in half2 (as llama.cpp's Pascal attention computes): q (pre-scaled) and the K/V tiles in f16, a lane's scores over its
// 32 dims by HFMA2 (f16 sums of 32 products, then f32 across the 4 lanes), p rounded to f16 and p * V by HFMA2 within a tile, folded
// into the f32 output after each tile of AT_P positions.
__global__ void __launch_bounds__(256) k_attn_tile3(const float* __restrict__ qkv, const int8_t* __restrict__ Kq, const __half* __restrict__ Kd,
                                                    const int8_t* __restrict__ Vq, const __half* __restrict__ Vd, int p0, int T,
                                                    float* __restrict__ out) {
    constexpr int SEG = 32 + 8;   // halves a 32-dim segment (16 B apart: no bank conflict for the 4 lanes' 64-byte reads)
    __shared__ __align__(16) __half Ks[AT_P][4 * SEG];
    __shared__ __align__(16) __half Vs[AT_P][4 * SEG];
    const int tid = threadIdx.x, qv = tid >> 2, g = tid & 3;
    const int t0 = blockIdx.x * AT_R;
    const int r = qv / QH2, hh = qv % QH2;
    const int t = t0 + r;
    const bool live = t < T;
    const int pos = p0 + t;
    const int pmax = p0 + min(T - 1, t0 + AT_R - 1);
    const float scale = rsqrtf((float) AD);
    __half2 q[16];
    {
        const float* qr = qkv + (size_t) min(t, T - 1) * QKV + hh * AD + g * 32;
#pragma unroll
        for (int d = 0; d < 32; d += 4) {
            const float4 v = *(const float4*) (qr + d);
            q[d / 2] = __floats2half2_rn(v.x * scale, v.y * scale);
            q[d / 2 + 1] = __floats2half2_rn(v.z * scale, v.w * scale);
        }
    }
    float m = -INFINITY, l = 0.f, acc[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) acc[d] = 0.f;
    const int lp = tid >> 4, ld = (tid & 15) * 8;
    const int so = (ld >> 5) * SEG + (ld & 31);
    uint2 kk;
    float ks, vf[8];
    auto fetch = [&](int tb) {
        const size_t kp = (size_t) min(tb + lp, pmax);
        kk = *(const uint2*) (Kq + kp * AD + ld);
        ks = __half2float(Kd[kp * (AD / 32) + (ld >> 5)]);
        v8f(Vq, Vd, kp, ld, vf);   // q8_0 or q4_0 (v9)
    };
    fetch(0);
    for (int tb = 0; tb <= pmax; tb += AT_P) {
        __syncthreads();
        {
            const int8_t* kc = (const int8_t*) &kk;
            __half2 k2[4], v2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k2[i] = __floats2half2_rn(ks * kc[2 * i], ks * kc[2 * i + 1]);
                v2[i] = __floats2half2_rn(vf[2 * i], vf[2 * i + 1]);
            }
            *(uint4*) &Ks[lp][so] = *(const uint4*) k2;
            *(uint4*) &Vs[lp][so] = *(const uint4*) v2;
        }
        __syncthreads();
        if (tb + AT_P <= pmax) fetch(tb + AT_P);
        float sc[AT_P];
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
            __half2 a = __float2half2_rn(0.f);
            const uint4* kr = (const uint4*) &Ks[j][g * SEG];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 k8 = kr[c];
                const __half2* kh = (const __half2*) &k8;
                a = __hfma2(q[4 * c], kh[0], a); a = __hfma2(q[4 * c + 1], kh[1], a);
                a = __hfma2(q[4 * c + 2], kh[2], a); a = __hfma2(q[4 * c + 3], kh[3], a);
            }
            const float2 af = __half22float2(a);
            sc[j] = af.x + af.y;
        }
        float tm = -INFINITY;
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
            sc[j] += __shfl_xor_sync(0xffffffffu, sc[j], 1);
            sc[j] += __shfl_xor_sync(0xffffffffu, sc[j], 2);
            if (!live || tb + j > pos) sc[j] = -INFINITY;
            tm = fmaxf(tm, sc[j]);
        }
        const float mn = fmaxf(m, tm);
        const float cr = mn == -INFINITY ? 1.f : expf(m - mn);
        float ps = 0.f;
#pragma unroll
        for (int j = 0; j < AT_P; ++j) { sc[j] = sc[j] == -INFINITY ? 0.f : expf(sc[j] - mn); ps += sc[j]; }
        l = l * cr + ps;
        m = mn;
        __half2 ha[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) ha[i] = __float2half2_rn(0.f);
#pragma unroll
        for (int j = 0; j < AT_P; ++j) {
            const __half2 p2 = __float2half2_rn(sc[j]);
            const uint4* vr = (const uint4*) &Vs[j][g * SEG];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 v8 = vr[c];
                const __half2* vh = (const __half2*) &v8;
                ha[4 * c] = __hfma2(p2, vh[0], ha[4 * c]); ha[4 * c + 1] = __hfma2(p2, vh[1], ha[4 * c + 1]);
                ha[4 * c + 2] = __hfma2(p2, vh[2], ha[4 * c + 2]); ha[4 * c + 3] = __hfma2(p2, vh[3], ha[4 * c + 3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float2 f = __half22float2(ha[i]);
            acc[2 * i] = acc[2 * i] * cr + f.x;
            acc[2 * i + 1] = acc[2 * i + 1] * cr + f.y;
        }
    }
    if (live) {
        const float il = 1.f / l;
        float* o = out + (size_t) t * QH2 * AD + hh * AD + g * 32;
#pragma unroll
        for (int d = 0; d < 32; d += 4) *(float4*) (o + d) = make_float4(acc[d] * il, acc[d + 1] * il, acc[d + 2] * il, acc[d + 3] * il);
    }
}

// v7: the chunk's cross-card sum in f16 (half the PCIe bytes): each card rounds its partial to f16 (k_tohalf, into its o buffer), sends
// that, and adds both cards' f16 partials (its own rounded too, so both cards keep the same bits): x += f(p0) + f(p1), then the norm.
__global__ void k_tohalf(const float* __restrict__ a, __half* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * i + 1 < n) *(__half2*) (h + 2 * i) = __floats2half2_rn(a[2 * i], a[2 * i + 1]);
}
__global__ void __launch_bounds__(1024) k_xadd16(float* __restrict__ x, const __half* __restrict__ mine, const __half* __restrict__ other,
                                                 int card, const float* __restrict__ nw, float* __restrict__ xn) {
    const int t = blockIdx.x;
    x += (size_t) t * E; xn += (size_t) t * E; mine += (size_t) t * E; other += (size_t) t * E;
    constexpr int PER = (E + 1023) / 1024;
    float xv[PER];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) {
            const float a = __half2float(mine[e]), b = __half2float(other[e]);
            const float p0 = card == 0 ? a : b, p1 = card == 0 ? b : a;
            xv[j] = x[e] + (p0 + p1);
            x[e] = xv[j];
            ss += xv[j] * xv[j];
        }
    }
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        ss = red[threadIdx.x];
        ss = warp_sum(ss);
        if (threadIdx.x == 0) red[0] = ss;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / E + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = threadIdx.x + j * 1024;
        if (e < E) xn[e] = xv[j] * sc * nw[e];
    }
}

// ---- v8: a sampled pick's candidates on the cards (from engine-m5n's m5n_kern.cuh, 21 Dec): a logits row's k highest as 64-bit keys
// (the value's bits made ordered) << 32 | ~id, a block sorting 2048 keys (bitonic) and keeping its first k, levels until one block
__device__ __forceinline__ uint32_t ord_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_top_keys(const float* __restrict__ x, const unsigned long long* __restrict__ kin, int n,
                                                   int base, int k, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[2048];
    const int b0 = blockIdx.x * 2048;
    for (int j = threadIdx.x; j < 2048; j += 1024) {
        const int i = b0 + j;
        unsigned long long key = 0ull;
        if (i < n) key = x ? ((unsigned long long) ord_key(x[i]) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : kin[i];
        s[j] = key;
    }
    __syncthreads();
    for (int size = 2; size <= 2048; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    for (int j = threadIdx.x; j < k; j += 1024) kout[(size_t) blockIdx.x * k + j] = s[j];
}
__global__ void k_gather_row(const float* __restrict__ x, int base, int n, const int* __restrict__ ids, int m, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && ids[i] >= base && ids[i] < base + n) out[i] = x[ids[i] - base];
}
// v6: a chunk's routed picks grouped by expert with global atomics (any chunk size). gcnt: [(1 + TOPK) * (NX + 1)] counters (zeroed),
// then starts; segU [NX + 1] + listU [T TOPK]: every routed pick (a = t NPK + k) by expert (the up products); segD [TOPK][NX + 1] + listD
// [TOPK][T]: pick k's by expert (the down products, added into the partial pick by pick). The order inside an expert's list is the
// atomics' (each pick's products are its own: the results do not depend on it).
__global__ void k_group_count(const int* __restrict__ sel, int T, int* __restrict__ gcnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * TOPK) return;
    const int t = i / TOPK, k = i % TOPK, e = sel[t * NPK + k];
    atomicAdd(&gcnt[e], 1);
    atomicAdd(&gcnt[(1 + k / DGP) * (NX + 1) + e], 1);
}
constexpr int TILE_MAXU = 4096 * TOPK / 64 + NX, TILE_MAXD = 4096 * DGP / 64 + NX;   // tiles of 64 tokens at most (chunks <= 4096)
__global__ void k_group_scan(int* __restrict__ gcnt, int* __restrict__ segU, int* __restrict__ segD, int* __restrict__ tiles, int* __restrict__ ntiles) {
    const int g = threadIdx.x;   // 1 + DG lanes: lane 0 the up groups, lane 1 + d pick group d's; each also lists its 64-token tiles
    if (g > DG) return;
    int* cn = gcnt + g * (NX + 1);
    int* sg = g == 0 ? segU : segD + (g - 1) * (NX + 1);
    int* tl = tiles + (g == 0 ? 0 : 2 * (TILE_MAXU + (g - 1) * TILE_MAXD));
    int run = 0, nt = 0;
    for (int e = 0; e < NX; ++e) {
        const int c = cn[e];
        sg[e] = run; cn[e] = run; run += c;
        for (int f = 0; f < c; f += 64) { tl[2 * nt] = e; tl[2 * nt + 1] = f; ++nt; }
    }
    sg[NX] = run;
    ntiles[g] = nt;
}
__global__ void k_group_fill(const int* __restrict__ sel, int T, int* __restrict__ gcnt, int* __restrict__ listU, int* __restrict__ listD) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * TOPK) return;
    const int t = i / TOPK, k = i % TOPK, e = sel[t * NPK + k], a = t * NPK + k;
    listU[atomicAdd(&gcnt[e], 1)] = a;
    listD[(size_t) (k / DGP) * T * DGP + atomicAdd(&gcnt[(1 + k / DGP) * (NX + 1) + e], 1)] = a;
}

// ---------------------------------------------------------------- host side: slicing Q8_0 matrices for a card
static GgufMin* G;

// rows [r0, r0+n) of a Q8_0 matrix (row = ne0/32 blocks)
static void take_rows(std::vector<uint8_t>& dst, const GTensor& t, int64_t r0, int64_t n) {
    const size_t rb = t.row_bytes();
    dst.insert(dst.end(), t.data + r0 * rb, t.data + (r0 + n) * rb);
}
// for every row in [0, R): the blocks [b0, b0+nb) of it (an input-column half)
static void take_cols(std::vector<uint8_t>& dst, const uint8_t* base, size_t row_bytes, int64_t R, int b0, int nb) {
    for (int64_t r = 0; r < R; ++r) {
        const uint8_t* p = base + r * row_bytes + (size_t) b0 * sizeof(Q8);
        dst.insert(dst.end(), p, p + (size_t) nb * sizeof(Q8));
    }
}
static std::vector<uint8_t> f32_slice(const GTensor& t, int64_t i0, int64_t n) {
    const float* f = (const float*) t.data;
    return std::vector<uint8_t>((const uint8_t*) (f + i0), (const uint8_t*) (f + i0 + n));
}

static size_t g_dev_bytes[2] = {0, 0};
// v3: one allocation a card, handed out 256-byte aligned (hundreds of small cudaMallocs each take whole 2 MiB pages).
// The arena is everything free when it is made, less g_keep_mib for the runtime (graphs, kernel stacks).
static long g_keep_mib = 96;
static char* g_arena[2] = {nullptr, nullptr};
static size_t g_aoff[2] = {0, 0}, g_acap[2] = {0, 0};
static void* dmalloc(int dev, size_t n) {
    CK(cudaSetDevice(dev));
    if (!g_arena[dev]) {
        size_t fr = 0, tt = 0;
        CK(cudaMemGetInfo(&fr, &tt));
        g_acap[dev] = fr - (size_t) g_keep_mib * 1048576;
        CK(cudaMalloc(&g_arena[dev], g_acap[dev]));
    }
    n = (n + 255) & ~(size_t) 255;
    if (g_aoff[dev] + n > g_acap[dev]) die("out of card memory on card " + std::to_string(dev));
    void* p = g_arena[dev] + g_aoff[dev];
    g_aoff[dev] += n;
    return p;
}
static size_t dfree(int dev) { return g_acap[dev] - g_aoff[dev]; }
static void* to_dev(int dev, const std::vector<uint8_t>& v, bool host, bool* on_host = nullptr) {
    CK(cudaSetDevice(dev));
    void* p = nullptr;
    if (host) {
        CK(cudaHostAlloc(&p, v.size(), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memcpy(p, v.data(), v.size());
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, p, 0));
        if (on_host) *on_host = true;
        return dp;
    }
    p = dmalloc(dev, v.size());
    CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice));
    g_dev_bytes[dev] += v.size();
    return p;
}

// Q8_0 blocks (rows x cols/32, 34 bytes each) -> q (int8 rows) + s (f16 scales), on the card or in mapped host RAM
static QM to_qm(int dev, const std::vector<uint8_t>& blocks, bool host, bool* on_host = nullptr) {
    const size_t nbk = blocks.size() / sizeof(Q8);
    std::vector<uint8_t> q(nbk * 32), sc(nbk * 2);
    const Q8* b = (const Q8*) blocks.data();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long) nbk; ++i) {
        std::memcpy(q.data() + i * 32, b[i].qs, 32);
        std::memcpy(sc.data() + i * 2, &b[i].d, 2);
    }
    QM m;
    m.q = (const int8_t*) to_dev(dev, q, host, on_host);
    m.s = (const uint16_t*) to_dev(dev, sc, host, on_host);
    return m;
}

enum Kind { MAMBA, MOE, ATTN };

struct Half {   // one card's half of a block
    const float* norm = nullptr;
    QM ssm_in{}, ssm_out{};
    const float *conv_w = nullptr, *conv_b = nullptr, *A = nullptr, *D = nullptr, *dtb = nullptr, *snorm = nullptr;
    float *conv_state = nullptr, *ssm_state = nullptr;
    QM wqkv{}, wo{};
    int8_t *Kq = nullptr, *Vq = nullptr;   // the K/V cache as Q8_0 rows
    __half *Kd = nullptr, *Vd = nullptr;
    const float *router = nullptr, *pbias = nullptr;
    // v6: routed experts by pointer table [NXS] (device arrays; experts NX, NX + 1 = the shared expert's pieces), each expert's
    // matrix in VRAM or in mapped page-locked host RAM (the coldest by the routing profile: --expert-ram-gib)
    const int8_t** eq_up = nullptr; const uint16_t** es_up = nullptr;
    const int8_t** eq_dn = nullptr; const uint16_t** es_dn = nullptr;
    QM sh_up{}, sh_dn[2]{};   // the shared expert's half: FS2 x E rows, two E x FX2 pieces
    int n_ram = 0;
};

struct Card {
    float *x, *xn, *part, *zxbcdt, *xbc, *y, *q, *kv, *att, *pm, *pl, *pacc, *rlog, *h, *o, *wts, *logits;
    int *sel, *seg, *list;
    int *gcnt, *segU, *segD, *listU, *listD;   // a chunk's grouping (v6)
    int *tiles, *ntiles;                      // its 64-token tiles (v7)
    float* recv;   // [2 slots][chunk][E]: the other card's partial of a chunk (DMA)
    float* scr;    // the chunk's scratch: Mamba (zxbcdt | xbc | y), attention (q|k|v | att) or MoE (h | rlog) rows
    int* pos_d;
    unsigned* seq_d;
    unsigned long long* box;   // the mailbox the other card stores into: [2 sets][E]
    const float* onorm;
    QM ohead;
    cudaStream_t st;
    float* amax;        // device (value, index)
    float* amax_h;      // pinned host copy
    float *wlog, *wamax, *wamax_h;   // v8: a verify window's rows: logits [WMAX][V2], argmax [WMAX][4] (and its host copy)
    int* wpos;                       // its positions (the attention's, a row at a time)
    float* x_h;         // pinned host copy of the token's embedding
    std::vector<cudaEvent_t> ev;   // a block's partial is ready (one an event, NL)
    std::vector<cudaEvent_t> ev2;  // the same for a chunk's second half (v7)
    cudaStream_t cs;               // v7: the chunk's DMA copies to the other card, beside the compute stream
    std::vector<cudaEvent_t> evc, evc2;   // a chunk half's compute of a block done (the copy waits on it)
};

int main(int argc, char** argv) {
    std::string model, tokfile, dump;
    int ngen = 0, ctx = 8192;
    int CHK = 1024;
    int v4 = 0;       // v9: --v4: the V cache as q4_0 (K stays q8_0)   // v6: prompt rows a chunk (a multiple of 64, at most 4096)
    double ram_gib = 0;          // v6: the coldest routed experts (by the profile) kept in page-locked host RAM
    std::string profile_path;    // NH_ROUTES's tallies [NL][NX] u32; default data/expert-routes.bin beside the binary
    // v8: nh --serve --native M.gguf --max-context N [--lookup K ...] [nh's own options]: Scream's line protocol on stdin / stdout
    const bool serve_mode = q4e::wants_serve(argc, argv);
    std::vector<std::string> q4e_pass;   // the protocol's own options, passed on to q4e::parse_serve_args
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) die("missing value for " + a); return std::string(argv[++i]); };
        if (a == "--model" || a == "--native") model = nx();
        else if (a == "--serve") continue;
        else if (a == "--max-context") ctx = std::stoi(nx());
        else if (a == "--spec" || a == "--lookup" || a == "--mtp" || a == "--draft-vocab" || a == "--conversation-cache-mib" ||
                 a == "--batch" || a == "--layer-split") { q4e_pass.push_back(a); q4e_pass.push_back(nx()); }
        else if (a == "--vision") q4e_pass.push_back(a);
        else if (a == "--tokens") tokfile = nx();
        else if (a == "--gen") ngen = std::stoi(nx());
        else if (a == "--dump") dump = nx();
        else if (a == "--ctx") ctx = std::stoi(nx());
        else if (a == "--reserve-mib") g_keep_mib = std::stol(nx());
        else if (a == "--expert-ram-gib") ram_gib = std::stod(nx());
        else if (a == "--chunk") CHK = std::stoi(nx());
        else if (a == "--v4") v4 = 1;
        else if (a == "--expert-profile") profile_path = nx();
        else die("unknown option " + a);
    }
    if (CHK < 64 || CHK > 4096 || CHK % 64) die("--chunk: a multiple of 64 from 64 to 4096");
    if (model.empty() || (tokfile.empty() && !serve_mode))
        die("usage: nh --model M.gguf --tokens prompt.bin [--gen N] [--dump DIR] [--ctx N], or nh --serve --native M.gguf --max-context N");

    std::vector<int32_t> toks;
    if (!serve_mode) {
        FILE* f = std::fopen(tokfile.c_str(), "rb");
        if (!f) die("cannot open " + tokfile);
        int32_t t;
        while (std::fread(&t, 4, 1, f) == 1) toks.push_back(t);
        std::fclose(f);
        if (toks.empty()) die("no tokens");
    }
    const int n_prompt = (int) toks.size();
    if (n_prompt + ngen > ctx) die("prompt + gen exceeds --ctx");

    auto t_load = std::chrono::steady_clock::now();
    G = new GgufMin(model);
    if (G->s("general.architecture") != "nemotron_h_moe") die("not a nemotron_h_moe file");
    if (G->i("nemotron_h_moe.embedding_length") != E || G->i("nemotron_h_moe.block_count") != NL ||
        G->i("nemotron_h_moe.ssm.inner_size") != DI || G->i("nemotron_h_moe.ssm.state_size") != DS ||
        G->i("nemotron_h_moe.ssm.group_count") != NG || G->i("nemotron_h_moe.ssm.time_step_rank") != NH ||
        G->i("nemotron_h_moe.expert_count") != NX || G->i("nemotron_h_moe.expert_used_count") != TOPK ||
        G->i("nemotron_h_moe.expert_feed_forward_length") != FX || G->i("nemotron_h_moe.expert_shared_feed_forward_length") != FS)
        die("dimensions differ from Cascade 3's - v1 has them fixed");
    const auto kvc = G->ia("nemotron_h_moe.attention.head_count_kv");
    const auto ffl = G->ia("nemotron_h_moe.feed_forward_length");

    for (int a = 0; a < 2; ++a) {
        CK(cudaSetDevice(a));
        int ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, a, 1 - a));
        if (!ok) die("the cards cannot reach each other (P2P) - v1 needs it");
        cudaDeviceEnablePeerAccess(1 - a, 0);
        cudaGetLastError();
    }

    std::vector<Kind> kind(NL);
    std::vector<Half> H[2] = {std::vector<Half>(NL), std::vector<Half>(NL)};
    auto T = [&](int l, const char* s) -> const GTensor& { return G->t("blk." + std::to_string(l) + "." + s); };
    auto f32v = [&](const GTensor& t) { return f32_slice(t, 0, t.nbytes / 4); };

    for (int l = 0; l < NL; ++l) {
        kind[l] = kvc[l] > 0 ? ATTN : (ffl[l] > 0 ? MOE : MAMBA);
        for (int c = 0; c < 2; ++c) {
            Half& h = H[c][l];
            h.norm = (const float*) to_dev(c, f32v(T(l, "attn_norm.weight")), false);
            if (kind[l] == MAMBA) {
                // in-projection rows for this card: z (its heads), x (its heads), B and C (its groups), dt (its heads)
                const GTensor& win = T(l, "ssm_in.weight");
                std::vector<uint8_t> v;
                take_rows(v, win, c * DI2, DI2);                                   // z
                take_rows(v, win, DI + c * DI2, DI2);                              // x
                take_rows(v, win, DI + DI + c * NG2 * DS, NG2 * DS);               // B
                take_rows(v, win, DI + DI + NG * DS + c * NG2 * DS, NG2 * DS);     // C
                take_rows(v, win, DI + XBC + c * NH2, NH2);                        // dt
                h.ssm_in = to_qm(c, v, false);
                // conv: the same channels (x, then B, then C), 4 taps each
                const GTensor& cw = T(l, "ssm_conv1d.weight");
                const GTensor& cb = T(l, "ssm_conv1d.bias");
                std::vector<uint8_t> w4, bb;
                for (auto [c0, n] : {std::pair<int, int>{c * DI2, DI2}, {DI + c * NG2 * DS, NG2 * DS},
                                     {DI + NG * DS + c * NG2 * DS, NG2 * DS}}) {
                    auto a = f32_slice(cw, (int64_t) c0 * DC, (int64_t) n * DC); w4.insert(w4.end(), a.begin(), a.end());
                    auto b = f32_slice(cb, c0, n); bb.insert(bb.end(), b.begin(), b.end());
                }
                h.conv_w = (const float*) to_dev(c, w4, false);
                h.conv_b = (const float*) to_dev(c, bb, false);
                h.A = (const float*) to_dev(c, f32_slice(T(l, "ssm_a"), c * NH2, NH2), false);
                h.D = (const float*) to_dev(c, f32_slice(T(l, "ssm_d"), c * NH2, NH2), false);
                h.dtb = (const float*) to_dev(c, f32_slice(T(l, "ssm_dt.bias"), c * NH2, NH2), false);
                h.snorm = (const float*) to_dev(c, f32_slice(T(l, "ssm_norm.weight"), c * DI2, DI2), false);
                // out-projection: this card's 2048 input columns of every output row
                const GTensor& wout = T(l, "ssm_out.weight");
                std::vector<uint8_t> vo;
                take_cols(vo, wout.data, wout.row_bytes(), E, c * (DI2 / 32), DI2 / 32);
                h.ssm_out = to_qm(c, vo, false);
                CK(cudaSetDevice(c));
                h.conv_state = (float*) dmalloc(c, sizeof(float) * XBC2 * (DC - 1));
                CK(cudaMemset(h.conv_state, 0, sizeof(float) * XBC2 * (DC - 1)));
                h.ssm_state = (float*) dmalloc(c, sizeof(float) * NH2 * DS * HD);
                CK(cudaMemset(h.ssm_state, 0, sizeof(float) * NH2 * DS * HD));
            } else if (kind[l] == ATTN) {
                std::vector<uint8_t> q, k, v, o;
                take_rows(q, T(l, "attn_q.weight"), c * QH2 * AD, QH2 * AD);
                take_rows(k, T(l, "attn_k.weight"), c * AD, AD);
                take_rows(v, T(l, "attn_v.weight"), c * AD, AD);
                const GTensor& wo = T(l, "attn_output.weight");
                take_cols(o, wo.data, wo.row_bytes(), E, c * (QH2 * AD / 32), QH2 * AD / 32);
                q.insert(q.end(), k.begin(), k.end());   // q | k | v rows: one launch
                q.insert(q.end(), v.begin(), v.end());
                h.wqkv = to_qm(c, q, false);
                h.wo = to_qm(c, o, false);
                CK(cudaSetDevice(c));
                h.Kq = (int8_t*) dmalloc(c, (size_t) ctx * AD);
                h.Vq = (int8_t*) dmalloc(c, (size_t) ctx * (v4 ? AD / 2 : AD));
                h.Kd = (__half*) dmalloc(c, sizeof(__half) * (size_t) ctx * (AD / 32));
                h.Vd = (__half*) dmalloc(c, sizeof(__half) * (size_t) ctx * (AD / 32));
            } else {
                h.router = (const float*) to_dev(c, f32v(T(l, "ffn_gate_inp.weight")), false);
                h.pbias = (const float*) to_dev(c, f32v(T(l, "exp_probs_b.bias")), false);
            }
        }
    }

    Card C[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&C[c].st, cudaStreamNonBlocking));
        CK(cudaMemcpyToSymbol(c_v4, &v4, sizeof(int)));   // the V cache's format on this card (v9)
        auto al = [&](float** p, size_t n) { *p = (float*) dmalloc(c, n * sizeof(float)); };
        al(&C[c].x, (size_t) CHK * E); al(&C[c].xn, (size_t) CHK * E); al(&C[c].part, (size_t) CHK * E);
        {   // one scratch for the chunk's rows of whichever block runs: Mamba, attention or MoE (the token path uses row 0 of each)
            const size_t sm = (size_t) CHK * (INP2 + XBC2 + DI2), sa = (size_t) CHK * (QKV + QH2 * AD), se = (size_t) CHK * (NPK * FX2 + NX);
            al(&C[c].scr, std::max(sm, std::max(sa, se)));
            C[c].zxbcdt = C[c].scr; C[c].xbc = C[c].scr + (size_t) CHK * INP2; C[c].y = C[c].xbc + (size_t) CHK * XBC2;
            C[c].q = C[c].scr; C[c].kv = C[c].q + QH2 * AD; C[c].att = C[c].scr + (size_t) CHK * QKV;
            C[c].h = C[c].scr; C[c].rlog = C[c].scr + (size_t) CHK * NPK * FX2;
        }
        { const int nch = (ctx + ACH - 1) / ACH; al(&C[c].pm, nch * QH2); al(&C[c].pl, nch * QH2); al(&C[c].pacc, (size_t) nch * QH2 * AD); }
        C[c].pos_d = (int*) dmalloc(c, sizeof(int));
        C[c].seq_d = (unsigned*) dmalloc(c, sizeof(unsigned));
        C[c].box = (unsigned long long*) dmalloc(c, 2 * WMAX * E * sizeof(unsigned long long));
        CK(cudaMemset(C[c].box, 0, 2 * WMAX * E * sizeof(unsigned long long)));
        C[c].wpos = (int*) dmalloc(c, WMAX * sizeof(int));
        al(&C[c].recv, (size_t) 2 * CHK * E);
        al(&C[c].o, std::max((size_t) NPK * E, (size_t) CHK * DGP * E)); al(&C[c].wts, (size_t) CHK * NPK);
        al(&C[c].logits, V2);
        C[c].sel = (int*) dmalloc(c, (size_t) CHK * NPK * sizeof(int));
        C[c].gcnt = (int*) dmalloc(c, (1 + TOPK) * (NX + 1) * sizeof(int));
        C[c].segU = (int*) dmalloc(c, (NX + 1) * sizeof(int));
        C[c].segD = (int*) dmalloc(c, DG * (NX + 1) * sizeof(int));
        C[c].listU = (int*) dmalloc(c, (size_t) CHK * TOPK * sizeof(int));
        C[c].listD = (int*) dmalloc(c, (size_t) CHK * TOPK * sizeof(int));
        C[c].tiles = (int*) dmalloc(c, 2 * (TILE_MAXU + DG * TILE_MAXD) * sizeof(int));
        C[c].ntiles = (int*) dmalloc(c, (1 + DG) * sizeof(int));
        {   // picks TOPK.. = the shared expert's pieces (k_route writes only the first TOPK)
            int si[NPK] = {}; float sw[NPK] = {};
            for (int k = TOPK; k < NPK; ++k) { si[k] = NX + k - TOPK; sw[k] = 1.f; }
            CK(cudaMemcpy(C[c].sel, si, sizeof si, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(C[c].wts, sw, sizeof sw, cudaMemcpyHostToDevice));
        }
        al(&C[c].amax, 4);
        al(&C[c].wlog, (size_t) WMAX * V2); al(&C[c].wamax, WMAX * 4);
        CK(cudaHostAlloc(&C[c].wamax_h, WMAX * 4 * sizeof(float), cudaHostAllocPortable));
        CK(cudaMemset(C[c].amax, 0, 4 * sizeof(float)));
        CK(cudaHostAlloc(&C[c].amax_h, 4 * sizeof(float), cudaHostAllocPortable));
        CK(cudaHostAlloc(&C[c].x_h, (size_t) CHK * E * sizeof(float), cudaHostAllocPortable));
        C[c].ev.resize(NL);
        for (auto& e : C[c].ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        C[c].ev2.resize(NL);
        for (auto& e : C[c].ev2) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&C[c].cs, cudaStreamNonBlocking));
        C[c].evc.resize(NL); C[c].evc2.resize(NL);
        for (auto& e : C[c].evc) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (auto& e : C[c].evc2) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        C[c].onorm = (const float*) to_dev(c, f32v(G->t("output_norm.weight")), false);
        std::vector<uint8_t> oh;
        take_rows(oh, G->t("output.weight"), (int64_t) c * V2, V2);
        C[c].ohead = to_qm(c, oh, false);
    }

    // ---- v6: the routed experts, each by itself: the coldest (routing profile) in page-locked host RAM, mapped (a token that picks one
    // reads it over PCIe), the rest in the arena; more go to RAM if the arena runs short. The shared expert's half stays on the card.
    std::vector<std::vector<char>> ram(NL, std::vector<char>(NX, 0));
    int n_ram_pick = 0;
    if (ram_gib > 0) {
        if (profile_path.empty()) {
            std::string self = argv[0];
            profile_path = self.substr(0, self.find_last_of('/') + 1) + "data/expert-routes.bin";
        }
        FILE* f = std::fopen(profile_path.c_str(), "rb");
        if (!f) die("no routing profile at " + profile_path + " (NH_ROUTES=file makes one)");
        std::vector<unsigned> cnt(NL * NX);
        if (std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) != cnt.size()) die("short routing profile " + profile_path);
        std::fclose(f);
        std::vector<std::tuple<unsigned, int, int>> rank;
        for (int l = 0; l < NL; ++l)
            if (kind[l] == MOE)
                for (int e = 0; e < NX; ++e) rank.emplace_back(cnt[l * NX + e], l, e);
        std::sort(rank.begin(), rank.end());
        const double ebytes = 2.0 * 2 * FX2 * E * 34.0 / 32;   // one expert, both cards' halves
        n_ram_pick = std::min<int>((int) rank.size(), (int) (ram_gib * 1073741824.0 / ebytes));
        for (int i2 = 0; i2 < n_ram_pick; ++i2) ram[std::get<1>(rank[i2])][std::get<2>(rank[i2])] = 1;
    }
    const size_t half_bytes = (size_t) FX2 * E + (size_t) FX2 * (E / 32) * 2;   // one matrix half (q + s), up or down alike
    char* hpool[2] = {nullptr, nullptr};
    size_t hoff[2] = {0, 0}, hcap[2] = {0, 0};
    if (n_ram_pick)
        for (int c = 0; c < 2; ++c) {
            hcap[c] = (size_t) n_ram_pick * 2 * ((half_bytes + 511) & ~(size_t) 511);
            CK(cudaSetDevice(c));
            CK(cudaHostAlloc((void**) &hpool[c], hcap[c], cudaHostAllocMapped | cudaHostAllocPortable));
        }
    auto place = [&](int c, const std::vector<uint8_t>& blocks, bool host) -> QM {
        if (!host || hoff[c] + ((half_bytes + 511) & ~(size_t) 511) > hcap[c]) return to_qm(c, blocks, host);
        const size_t nbk = blocks.size() / sizeof(Q8);
        char* q = hpool[c] + hoff[c];
        char* sc = q + nbk * 32;
        const Q8* bk = (const Q8*) blocks.data();
#pragma omp parallel for schedule(static)
        for (long i3 = 0; i3 < (long) nbk; ++i3) {
            std::memcpy(q + i3 * 32, bk[i3].qs, 32);
            std::memcpy(sc + i3 * 2, &bk[i3].d, 2);
        }
        hoff[c] += (blocks.size() / 34 * 34 + 511) & ~(size_t) 511;
        void* dq = nullptr;
        CK(cudaSetDevice(c));
        CK(cudaHostGetDevicePointer(&dq, q, 0));
        QM m;
        m.q = (const int8_t*) dq;
        m.s = (const uint16_t*) ((char*) dq + nbk * 32);
        return m;
    };
    int n_ram_total = 0, n_spill = 0;
    // v8: the expert cache's bookkeeping: each card's RAM experts' host matrices, and host mirrors of the layers' tables
    struct RamX { QM up, dn; };
    std::vector<std::vector<std::vector<RamX>>> ramx(2, std::vector<std::vector<RamX>>(NL, std::vector<RamX>(NX)));
    std::vector<std::vector<std::vector<char>>> isram(2, std::vector<std::vector<char>>(NL, std::vector<char>(NX, 0)));
    for (int l = 0; l < NL; ++l) {
        if (kind[l] != MOE) continue;
        const GTensor& up = T(l, "ffn_up_exps.weight");
        const GTensor& dn = T(l, "ffn_down_exps.weight");
        const GTensor& us = T(l, "ffn_up_shexp.weight");
        const GTensor& ds = T(l, "ffn_down_shexp.weight");
        for (int c = 0; c < 2; ++c) {
            Half& h = H[c][l];
            std::vector<const int8_t*> tqu(NXS), tqd(NXS);
            std::vector<const uint16_t*> tsu(NXS), tsd(NXS);
            {   // the shared expert first (on the card)
                std::vector<uint8_t> u, d0, d1;
                take_rows(u, us, (int64_t) c * FS2, FS2);
                take_cols(d0, ds.data, ds.row_bytes(), E, (c * FS2) / 32, FX2 / 32);
                take_cols(d1, ds.data, ds.row_bytes(), E, (c * FS2 + FX2) / 32, FX2 / 32);
                h.sh_up = to_qm(c, u, false);
                h.sh_dn[0] = to_qm(c, d0, false);
                h.sh_dn[1] = to_qm(c, d1, false);
                tqu[NX] = h.sh_up.q; tsu[NX] = h.sh_up.s;
                tqu[NX + 1] = h.sh_up.q + (size_t) FX2 * E; tsu[NX + 1] = h.sh_up.s + (size_t) FX2 * (E / 32);
                tqd[NX] = h.sh_dn[0].q; tsd[NX] = h.sh_dn[0].s;
                tqd[NX + 1] = h.sh_dn[1].q; tsd[NX + 1] = h.sh_dn[1].s;
            }
            for (int e = 0; e < NX; ++e) {
                std::vector<uint8_t> u, d;
                take_rows(u, up, (int64_t) e * FX + c * FX2, FX2);
                take_cols(d, dn.data + (size_t) e * E * dn.row_bytes(), dn.row_bytes(), E, c * (FX2 / 32), FX2 / 32);
                bool host = ram[l][e];
                if (!host && dfree(c) < 2 * half_bytes + (8u << 20)) { host = true; ++n_spill; }
                const QM qu = place(c, u, host), qd = place(c, d, host);
                tqu[e] = qu.q; tsu[e] = qu.s; tqd[e] = qd.q; tsd[e] = qd.s;
                if (host) { ++h.n_ram; if (c == 0) ++n_ram_total; ramx[c][l][e] = {qu, qd}; isram[c][l][e] = 1; }
            }
            auto table = [&](auto& v) {
                using P = typename std::remove_reference<decltype(v)>::type::value_type;
                P* d = (P*) dmalloc(c, NXS * sizeof(P));
                CK(cudaMemcpy((void*) d, v.data(), NXS * sizeof(P), cudaMemcpyHostToDevice));
                return (const P*) d;
            };
            h.eq_up = (const int8_t**) table(tqu); h.es_up = (const uint16_t**) table(tsu);
            h.eq_dn = (const int8_t**) table(tqd); h.es_dn = (const uint16_t**) table(tsd);
        }
    }
    const int n_host_layers = 0;
    std::fprintf(stderr, "nh: routed experts: %d of %d in host RAM (%.2f GiB: %d by the profile, %d more for room)\n", n_ram_total,
                 23 * NX, n_ram_total * 2.0 * 2 * half_bytes / 1073741824.0, n_ram_pick, n_spill);
    const double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    const size_t fr0 = dfree(0), fr1 = dfree(1);
    std::fprintf(stderr, "nh: loaded in %.1f s: %.2f / %.2f GiB of weights on the cards, %d expert layers in host RAM, "
                 "free %zu / %zu MiB\n", lsec, g_dev_bytes[0] / 1073741824.0, g_dev_bytes[1] / 1073741824.0, n_host_layers,
                 fr0 >> 20, fr1 >> 20);

    const GTensor& emb = G->t("token_embd.weight");
    std::vector<float> hlog(V), hb(E);
    int* pos_h = nullptr;
    CK(cudaHostAlloc(&pos_h, sizeof(int), cudaHostAllocPortable));
    unsigned* seq_h = nullptr;   // tokens run so far + 1: the cross-card sum's tags never repeat
    CK(cudaHostAlloc(&seq_h, sizeof(unsigned), cudaHostAllocPortable));
    *seq_h = 0;
    const char* routes_path = getenv("NH_ROUTES");
    unsigned* tally_d = nullptr;
    // v8: the expert cache's routing counts (card 0; both cards route alike), when there are experts in RAM. NH_CACHE=0: no cache
    unsigned* ec_tally = nullptr;
    const bool ec_on = n_ram_total > 0 && !(getenv("NH_CACHE") && atoi(getenv("NH_CACHE")) == 0);
    if (ec_on) {
        CK(cudaSetDevice(0));
        CK(cudaMalloc(&ec_tally, NL * NX * sizeof(unsigned)));
        CK(cudaMemset(ec_tally, 0, NL * NX * sizeof(unsigned)));
    }
    if (routes_path) {
        CK(cudaSetDevice(0));
        CK(cudaMalloc(&tally_d, NL * NX * sizeof(unsigned)));
        CK(cudaMemset(tally_d, 0, NL * NX * sizeof(unsigned)));
    }
    auto embed = [&](int tok, int row_i = 0) {
        const Q8* row = (const Q8*) (emb.data + (size_t) tok * emb.row_bytes());
        for (int b = 0; b < E / 32; ++b) {
            const float d = __half2float(row[b].d);
            for (int j = 0; j < 32; ++j) C[0].x_h[(size_t) row_i * E + b * 32 + j] = d * row[b].qs[j];
        }
    };
    // Q8_0 matrix x vector(s), the kernel by shape (bench/mv_bench.cu on a P100, 25 Dec): 4 rows a warp for the experts and the
    // big matrices, 1 row (two chunks in flight) for the K/V-sized ones, else 2
    auto mvk = [&](cudaStream_t s, QM W, const float* x, float* y, int R, int K, int act, const int* sel, const float* wts,
                   int npick, int xstride, int ystride, const int8_t* const* eq = nullptr, const uint16_t* const* es = nullptr, int xdiv = 1,
                   int kmod = 0, int kmax = 0) {
        if (npick > 1 || R >= 4096)
            k_mv3q<4, 1><<<dim3((R + 31) / 32, npick), 256, 0, s>>>(W.q, W.s, K, R, x, y, act, sel, wts, xstride, ystride, eq, es, xdiv, kmod, kmax);
        else if (R <= 256)
            k_mv3q<1, 2><<<dim3((R + 7) / 8, npick), 256, 0, s>>>(W.q, W.s, K, R, x, y, act, sel, wts, xstride, ystride, eq, es, xdiv, kmod, kmax);
        else
            k_mv3q<2, 1><<<dim3((R + 15) / 16, npick), 256, 0, s>>>(W.q, W.s, K, R, x, y, act, sel, wts, xstride, ystride, eq, es, xdiv, kmod, kmax);
    };
    // v8: a dense matrix x a window's T rows (T <= WMAX), the matrix read once
    auto mvT = [&](cudaStream_t s, QM W, const float* x, int xs, float* y, int ys, int R, int K, int T, int act) {
        if (R <= 256) k_mv3q_T<1, WMAX><<<(R + 7) / 8, 256, 0, s>>>(W.q, W.s, K, R, x, xs, y, ys, T, act);
        else k_mv3q_T<2, WMAX><<<(R + 15) / 16, 256, 0, s>>>(W.q, W.s, K, R, x, xs, y, ys, T, act);
    };
    auto mv = [&](cudaStream_t s, QM W, const float* x, float* y, int R, int K, int act = 0) {
        mvk(s, W, x, y, R, K, act, nullptr, nullptr, 1, 0, 0);
    };

    std::vector<std::vector<float>> dump_blocks(dump.empty() ? 0 : NL);
    std::vector<float> dump_logits;


    // NH_PROF=1: every operation timed with CUDA events (no graph); the time between two marks goes to the later one's kind.
    // "swap" includes waiting for the other card, so it shows imbalance between the cards too.
    enum { P_NORM, P_MIN, P_CONV, P_SCAN, P_GNORM, P_MOUT, P_QKV, P_ATT, P_AO, P_ROUTE, P_EUP, P_EDN, P_EUPH, P_EDNH, P_SH, P_MSUM,
           P_SWAP, P_HEAD, P_N };
    static const char* pname[P_N] = {"block norm", "mamba in_proj", "mamba conv", "mamba scan", "mamba group norm", "mamba out_proj",
                                     "attn q/k/v", "attn core", "attn out", "moe router", "experts up", "experts down",
                                     "experts up (host)", "experts down (host)", "shared expert", "moe sum", "swap + add", "head + argmax"};
    const bool prof = getenv("NH_PROF") && atoi(getenv("NH_PROF"));
    std::vector<cudaEvent_t> ppool[2];
    std::vector<std::pair<cudaEvent_t, int>> pev[2];
    double ptime[2][P_N] = {};
    int ptoks = 0, ptoks_b = 0;
    if (prof)
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            ppool[c].resize(2048);
            for (auto& e : ppool[c]) CK(cudaEventCreate(&e));
        }
    auto mark = [&](int c, int cat) {
        if (!prof) return;
        cudaEvent_t e = ppool[c][pev[c].size()];
        CK(cudaEventRecord(e, C[c].st));
        pev[c].push_back({e, cat});
    };
    auto prof_collect = [&]() {
        if (!prof) return;
        for (int c = 0; c < 2; ++c) {
            for (size_t i = 1; i < pev[c].size(); ++i) {
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, pev[c][i - 1].first, pev[c][i].first));
                ptime[c][pev[c][i].second] += ms;
            }
            pev[c].clear();
        }
        ++ptoks;
    };
    auto prof_report = [&]() {
        if (!prof || !(ptoks + ptoks_b)) return;
        double tot[2] = {0, 0};
        for (int c = 0; c < 2; ++c) for (int k = 0; k < P_N; ++k) tot[c] += ptime[c][k];
        std::fprintf(stderr, "nh: profile over %d tokens one at a time + %d prompt tokens in chunks, ms a token over all (card 0 | card 1):\n", ptoks, ptoks_b);
        ptoks += ptoks_b;
        for (int k = 0; k < P_N; ++k)
            if (ptime[0][k] + ptime[1][k] > 0)
                std::fprintf(stderr, "  %-20s %7.3f | %7.3f\n", pname[k], ptime[0][k] / ptoks, ptime[1][k] / ptoks);
        std::fprintf(stderr, "  %-20s %7.3f | %7.3f\n", "total", tot[0] / ptoks, tot[1] / ptoks);
    };

    // one token, after the host wrote its embedding (C[0].x_h) and position (*pos_h): everything on the cards' streams.
    // want_dump copies each block's residual and the logits out (the host waits: not inside a graph).
    auto enqueue = [&](bool want_dump) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            mark(c, -1);
            CK(cudaMemcpyAsync(C[c].pos_d, pos_h, sizeof(int), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync(C[c].seq_d, seq_h, sizeof(unsigned), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync(C[c].x, C[0].x_h, E * sizeof(float), cudaMemcpyHostToDevice, C[c].st));
            k_rmsnorm<<<1, 1024, 0, C[c].st>>>(C[c].x, H[c][0].norm, C[c].xn, E, 1);
            mark(c, P_NORM);
        }
        for (int l = 0; l < NL; ++l) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                Card& b = C[c];
                Half& h = H[c][l];
                cudaStream_t s = b.st;
                const float* part = b.part;
                const float* eo = nullptr;
                if (kind[l] == MAMBA) {
                    mv(s, h.ssm_in, b.xn, b.zxbcdt, INP2, E);
                    mark(c, P_MIN);
                    k_conv_step<<<(XBC2 + 255) / 256, 256, 0, s>>>(b.zxbcdt, h.conv_state, h.conv_w, h.conv_b, b.xbc);
                    mark(c, P_CONV);
                    k_scan_step<<<NH2, HD * SCP, 0, s>>>(b.zxbcdt, b.xbc, h.ssm_state, h.A, h.D, h.dtb, b.y);
                    mark(c, P_SCAN);
                    k_rmsnorm<<<NG2, 256, 0, s>>>(b.y, h.snorm, b.y, DI / NG, NG2);
                    mark(c, P_GNORM);
                    mv(s, h.ssm_out, b.y, b.part, E, DI2);
                    mark(c, P_MOUT);
                } else if (kind[l] == ATTN) {
                    mv(s, h.wqkv, b.xn, b.q, QH2 * AD + 2 * AD, E);
                    k_kv_store<<<1, AD, 0, s>>>(b.kv, h.Kq, h.Kd, h.Vq, h.Vd, b.pos_d);
                    mark(c, P_QKV);
                    k_attn_part<<<(ctx + ACH - 1) / ACH, QH2 * 32, 0, s>>>(b.q, h.Kq, h.Kd, h.Vq, h.Vd, b.pos_d, b.pm, b.pl, b.pacc);
                    k_attn_comb<<<QH2, AD, 0, s>>>(b.pos_d, b.pm, b.pl, b.pacc, b.att);
                    mark(c, P_ATT);
                    mv(s, h.wo, b.att, b.part, E, QH2 * AD);
                    mark(c, P_AO);
                } else {
                    k_router_mv<<<NX, 128, 0, s>>>(h.router, b.xn, b.rlog);
                    k_route<<<1, 32, 0, s>>>(b.rlog, h.pbias, b.sel, b.wts, c == 0 ? ec_tally : nullptr, l);
                    if (c == 0 && tally_d) k_tally<<<1, TOPK, 0, s>>>(b.sel, l, tally_d);
                    mark(c, P_ROUTE);
                    mvk(s, QM{}, b.xn, b.h, FX2, E, 1, b.sel, nullptr, NPK, 0, FX2, h.eq_up, h.es_up);
                    mark(c, P_EUP);
                    mvk(s, QM{}, b.h, b.o, E, FX2, 0, b.sel, b.wts, NPK, FX2, E, h.eq_dn, h.es_dn);
                    mark(c, P_EDN);
                    part = nullptr;
                    eo = b.o;
                }
                // the cross-card sum + the next block's norm (the output norm after the last block)
                const float* nw = l + 1 < NL ? H[c][l + 1].norm : b.onorm;
                k_xsum<<<1, 1024, 0, s>>>(b.x, part, eo, C[1 - c].box, b.box, b.seq_d, l, c, nw, b.xn, (unsigned*) (b.amax + 2));
                mark(c, P_SWAP);
            }
            if (want_dump) {
                CK(cudaSetDevice(0));
                CK(cudaMemcpyAsync(hb.data(), C[0].x, E * sizeof(float), cudaMemcpyDeviceToHost, C[0].st));
                CK(cudaStreamSynchronize(C[0].st));
                dump_blocks[l].insert(dump_blocks[l].end(), hb.begin(), hb.end());
            }
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            mv(C[c].st, C[c].ohead, C[c].xn, C[c].logits, V2, E);
            if (want_dump)
                CK(cudaMemcpyAsync(hlog.data() + (size_t) c * V2, C[c].logits, V2 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
            k_argmax<<<1, 1024, 0, C[c].st>>>(C[c].logits, V2, C[c].amax);
            CK(cudaMemcpyAsync(C[c].amax_h, C[c].amax, 3 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
            mark(c, P_HEAD);
        }
    };
    // ---- v8: a verify window's T tokens (T <= WMAX; the host wrote their embeddings to x_h rows, *seq_h and wpos_h): the token path's
    // kernels for T rows - each dense matrix read once for the window (k_mv3q_T), the experts by pick (T NPK picks), attention a row
    // at a time split over the positions, the tagged-word cross-card sum. want_head: every row's logits (wlog) and argmax (wamax_h).
    int* wpos_h = nullptr;
    CK(cudaHostAlloc(&wpos_h, WMAX * sizeof(int), cudaHostAllocPortable));
    auto enqueue_window = [&](int T, bool want_head) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpyAsync(C[c].seq_d, seq_h, sizeof(unsigned), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync(C[c].wpos, wpos_h, T * sizeof(int), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync(C[c].x, C[0].x_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, C[c].st));
            k_rmsnorm<<<T, 1024, 0, C[c].st>>>(C[c].x, H[c][0].norm, C[c].xn, E, 1);
        }
        for (int l = 0; l < NL; ++l) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                Card& b = C[c];
                Half& h = H[c][l];
                cudaStream_t s = b.st;
                const float* part = b.part;
                const float* eo = nullptr;
                if (kind[l] == MAMBA) {
                    mvT(s, h.ssm_in, b.xn, E, b.zxbcdt, INP2, INP2, E, T, 0);
                    k_conv_batch<<<(XBC2 + 255) / 256, 256, 0, s>>>(b.zxbcdt, h.conv_state, h.conv_w, h.conv_b, b.xbc, T);
                    k_scan_batch<<<NH2, HD * SCP, 0, s>>>(b.zxbcdt, b.xbc, h.ssm_state, h.A, h.D, h.dtb, b.y, T);
                    k_rmsnorm<<<NG2 * T, 256, 0, s>>>(b.y, h.snorm, b.y, DI / NG, NG2);
                    mvT(s, h.ssm_out, b.y, DI2, b.part, E, E, DI2, T, 0);
                } else if (kind[l] == ATTN) {
                    mvT(s, h.wqkv, b.xn, E, b.q, QKV, QKV, E, T, 0);
                    k_kv_store_win<<<T, AD, 0, s>>>(b.q, h.Kq, h.Kd, h.Vq, h.Vd, b.wpos);
                    for (int t = 0; t < T; ++t) {
                        k_attn_part<<<(ctx + ACH - 1) / ACH, QH2 * 32, 0, s>>>(b.q + (size_t) t * QKV, h.Kq, h.Kd, h.Vq, h.Vd, b.wpos + t, b.pm,
                                                                               b.pl, b.pacc);
                        k_attn_comb<<<QH2, AD, 0, s>>>(b.wpos + t, b.pm, b.pl, b.pacc, b.att + (size_t) t * QH2 * AD);
                    }
                    mvT(s, h.wo, b.att, QH2 * AD, b.part, E, E, QH2 * AD, T, 0);
                } else {
                    k_router_mv<<<dim3(NX, T), 128, 0, s>>>(h.router, b.xn, b.rlog);
                    k_route<<<T, 32, 0, s>>>(b.rlog, h.pbias, b.sel, b.wts, c == 0 ? ec_tally : nullptr, l);
                    if (c == 0 && tally_d) k_tally<<<T, TOPK, 0, s>>>(b.sel, l, tally_d);
                    // routed picks by pick (their experts read pick by pick); the shared expert once for the window's rows
                    mvk(s, QM{}, b.xn, b.h, FX2, E, 1, b.sel, nullptr, T * NPK, E, FX2, h.eq_up, h.es_up, NPK, NPK, TOPK);
                    mvT(s, h.sh_up, b.xn, E, b.h + (size_t) TOPK * FX2, NPK * FX2, FS2, E, T, 1);
                    mvk(s, QM{}, b.h, b.o, E, FX2, 0, b.sel, b.wts, T * NPK, FX2, E, h.eq_dn, h.es_dn, 1, NPK, TOPK);
                    for (int k = 0; k < FS2 / FX2; ++k)
                        mvT(s, h.sh_dn[k], b.h + (size_t) (TOPK + k) * FX2, NPK * FX2, b.o + (size_t) (TOPK + k) * E, NPK * E, E, FX2, T, 0);
                    part = nullptr;
                    eo = b.o;
                }
                const float* nw = l + 1 < NL ? H[c][l + 1].norm : b.onorm;
                k_xsum<<<T, 1024, 0, s>>>(b.x, part, eo, C[1 - c].box, b.box, b.seq_d, l, c, nw, b.xn, (unsigned*) (b.amax + 2));
            }
        }
        if (want_head)
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                mvT(C[c].st, C[c].ohead, C[c].xn, E, C[c].wlog, V2, V2, E, T, 0);
                for (int t = 0; t < T; ++t) k_argmax<<<1, 1024, 0, C[c].st>>>(C[c].wlog + (size_t) t * V2, V2, C[c].wamax + 4 * t);
                CK(cudaMemcpyAsync(C[c].wamax_h, C[c].wamax, (size_t) T * 4 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
            }
    };
    // each window size's work as one CUDA graph over both cards (made at its first use), as the token's
    std::vector<cudaGraphExec_t> gx_win(2 * (WMAX + 1), nullptr);
    cudaEvent_t wev_fork, wev_join;
    CK(cudaSetDevice(0)); CK(cudaEventCreateWithFlags(&wev_fork, cudaEventDisableTiming));
    CK(cudaSetDevice(1)); CK(cudaEventCreateWithFlags(&wev_join, cudaEventDisableTiming));
    const bool win_graph = !(getenv("NH_GRAPH") && atoi(getenv("NH_GRAPH")) == 0);
    auto capture_window = [&](int T, bool want_head) {
            cudaGraphExec_t& gw = gx_win[2 * T + (want_head ? 1 : 0)];
            if (!gw) {
                cudaGraph_t g;
                CK(cudaSetDevice(0));
                CK(cudaStreamBeginCapture(C[0].st, cudaStreamCaptureModeGlobal));
                CK(cudaEventRecord(wev_fork, C[0].st));
                CK(cudaSetDevice(1));
                CK(cudaStreamWaitEvent(C[1].st, wev_fork, 0));
                enqueue_window(T, want_head);
                CK(cudaSetDevice(1));
                CK(cudaEventRecord(wev_join, C[1].st));
                CK(cudaSetDevice(0));
                CK(cudaStreamWaitEvent(C[0].st, wev_join, 0));
                CK(cudaStreamEndCapture(C[0].st, &g));
                CK(cudaGraphInstantiate(&gw, g, 0));
                CK(cudaGraphDestroy(g));
            }
    };
    auto run_window = [&](int T, bool want_head) {
        if (win_graph) {
            capture_window(T, want_head);
            CK(cudaSetDevice(0));
            CK(cudaGraphLaunch(gx_win[2 * T + (want_head ? 1 : 0)], C[0].st));
        } else enqueue_window(T, want_head);
        for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].st)); }
        for (int c = 0; c < 2; ++c) {
            unsigned err;
            std::memcpy(&err, &C[c].amax_h[2], 4);
            if (err & 1u) die("card " + std::to_string(c) + ": the other card's partial never came (verify window)");
        }
    };


    // the whole token as one CUDA graph over both cards: card 0's stream forks card 1's and joins it at the end
    cudaGraphExec_t gx = nullptr;
    cudaEvent_t ev_fork, ev_join;
    CK(cudaSetDevice(0)); CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaSetDevice(1)); CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    const bool use_graph = !prof && !(getenv("NH_GRAPH") && atoi(getenv("NH_GRAPH")) == 0);
    if (use_graph) {
        auto tg0 = std::chrono::steady_clock::now();
        cudaGraph_t g;
        CK(cudaSetDevice(0));
        CK(cudaStreamBeginCapture(C[0].st, cudaStreamCaptureModeGlobal));
        CK(cudaEventRecord(ev_fork, C[0].st));
        CK(cudaSetDevice(1));
        CK(cudaStreamWaitEvent(C[1].st, ev_fork, 0));
        enqueue(false);
        CK(cudaSetDevice(1));
        CK(cudaEventRecord(ev_join, C[1].st));
        CK(cudaSetDevice(0));
        CK(cudaStreamWaitEvent(C[0].st, ev_join, 0));
        CK(cudaStreamEndCapture(C[0].st, &g));
        size_t nn = 0;
        CK(cudaGraphGetNodes(g, nullptr, &nn));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
        std::fprintf(stderr, "nh: token graph: %zu nodes, built in %.2f s\n", nn,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count());
    }

    auto step = [&](int tok, int pos, bool want_dump) -> int {
        embed(tok);
        *pos_h = pos;
        ++*seq_h;
        if (want_dump || !use_graph) enqueue(want_dump);
        else {
            CK(cudaSetDevice(0));
            CK(cudaGraphLaunch(gx, C[0].st));
        }
        for (int c = 0; c < 2; ++c) CK(cudaStreamSynchronize(C[c].st));
        prof_collect();
        if (want_dump) dump_logits.insert(dump_logits.end(), hlog.begin(), hlog.end());
        for (int c = 0; c < 2; ++c) {
            unsigned err;
            std::memcpy(&err, &C[c].amax_h[2], 4);
            if (err & 1u) die("card " + std::to_string(c) + ": the other card's partial never came (cross-card sum timed out)");
        }
        // card 0 holds the lower half of the vocabulary: it wins ties, as one argmax over all would
        int i0, i1;
        std::memcpy(&i0, &C[0].amax_h[1], 4);
        std::memcpy(&i1, &C[1].amax_h[1], 4);
        i1 += V2;
        return C[1].amax_h[0] > C[0].amax_h[0] ? i1 : i0;
    };


    // ---- v5: the prompt TB tokens at a time (no graph: a chunk's launches are few against its work). want_dump: every
    // block's residual rows and every position's logits copied out (the logits row by row: no room for TB x V2 on the card)
    // NH_F16=0: every prompt product in f32 (v6); default: half2 for the products whose inputs are moderate (h16 = 1)
    const bool f16_ok = !(getenv("NH_F16") && atoi(getenv("NH_F16")) == 0);
    // the shared expert's down step in half2 too (NH_F16_SH=1): off - its relu^2 inputs span too much for f16 at any one scale
    // (2048-token NLL against llama.cpp 1.7244 at x 1/64, 1.7437 at 1/8 with an overflow, 1.7167 at 1; f32 1.7129)
    const bool f16_sh = getenv("NH_F16_SH") && atoi(getenv("NH_F16_SH")) == 1;
    const float sh_xsc = getenv("NH_SH_XSC") ? (float) atof(getenv("NH_SH_XSC")) : 1.f / 64;
    const bool h8 = !(getenv("NH_H8") && atoi(getenv("NH_H8")) == 0);   // the 128 x 64 half2 tile (0: k_q8gemm_h's 64 x 64)
    const bool f16_down = !(getenv("NH_F16_DOWN") && atoi(getenv("NH_F16_DOWN")) == 0);   // the experts' down step too (inputs x 1/64)
    auto gemm = [&](cudaStream_t st, QM W, int R, int K, const float* x, int xs, float* y, int ys, int T, int act, int acc = 0, int h16 = 0,
                    float xsc = 0.f) {
        GA g{W.q, W.s, R, K, x, xs, y, ys, T, nullptr, nullptr, 1, nullptr, act, nullptr, nullptr, 1, acc, 0, xsc};
        if (h16 && f16_ok && h8) k_q8gemm_h8<<<dim3((R + 127) / 128, (T + 63) / 64, 1), 256, 0, st>>>(g);
        else if (h8) k_q8gemm_f8<<<dim3((R + 127) / 128, (T + 63) / 64, 1), 256, 0, st>>>(g);
        else if (h16 && f16_ok) k_q8gemm_h<<<dim3((R + 63) / 64, (T + 63) / 64, 1), 256, 0, st>>>(g);
        else k_q8gemm<4><<<dim3((R + 63) / 64, (T + 63) / 64, 1), 256, 0, st>>>(g);
    };
    // the routed experts' tile in the chunk path by tokens an expert: from NH_EXPT_MIN (default 24) on the 64 x 64 tile, below it the
    // 128 x 16 one (NH_EXPT_MIN=0: always 64 x 64, 100000: always 128 x 16)
    const int expt_min = getenv("NH_EXPT_MIN") ? atoi(getenv("NH_EXPT_MIN")) : 24;
    const bool router_gemm = !(getenv("NH_ROUTER_GEMM") && atoi(getenv("NH_ROUTER_GEMM")) == 0);
    const int attn_tile = getenv("NH_ATTN_TILE") ? atoi(getenv("NH_ATTN_TILE")) : 3;
    if (v4 && attn_tile != 3) die("--v4: only the default prompt attention (NH_ATTN_TILE=3) reads a q4_0 V cache");   // 2: q in registers (v7), 1: v6's tile, 0: v5's block a row
    auto wide = [&](int per_expert) { return per_expert >= expt_min; };
    // one block's work for rows r0 .. r0 + T - 1 of the chunk (positions pbase + r0 ..) on card c
    auto compute = [&](int l, int c, int r0, int T, int pbase) {
                Card& b = C[c];
                Half& h = H[c][l];
                cudaStream_t s = b.st;
                // this half's rows: every row buffer from row r0 (the scratch regions row by row too)
                float* xn = b.xn + (size_t) r0 * E; float* bpart = b.part + (size_t) r0 * E;
                float* zxbcdt = b.zxbcdt + (size_t) r0 * INP2; float* xbc = b.xbc + (size_t) r0 * XBC2; float* yy = b.y + (size_t) r0 * DI2;
                float* qq = b.q + (size_t) r0 * QKV; float* att = b.att + (size_t) r0 * QH2 * AD;
                float* rlog = b.rlog + (size_t) r0 * NX; int* sel = b.sel + (size_t) r0 * NPK; float* wts = b.wts + (size_t) r0 * NPK;
                float* hh = b.h + (size_t) r0 * NPK * FX2;
                const int p0 = pbase + r0;
                if (kind[l] == MAMBA) {
                    gemm(s, h.ssm_in, INP2, E, xn, E, zxbcdt, INP2, T, 0, 0, 1);
                    mark(c, P_MIN);
                    k_conv_batch<<<(XBC2 + 255) / 256, 256, 0, s>>>(zxbcdt, h.conv_state, h.conv_w, h.conv_b, xbc, T);
                    mark(c, P_CONV);
                    k_scan_batch<<<NH2, HD * SCP, 0, s>>>(zxbcdt, xbc, h.ssm_state, h.A, h.D, h.dtb, yy, T);
                    mark(c, P_SCAN);
                    k_rmsnorm<<<NG2 * T, 256, 0, s>>>(yy, h.snorm, yy, DI / NG, NG2);
                    mark(c, P_GNORM);
                    gemm(s, h.ssm_out, E, DI2, yy, DI2, bpart, E, T, 0, 0, 1);
                    mark(c, P_MOUT);
                } else if (kind[l] == ATTN) {
                    gemm(s, h.wqkv, QH2 * AD + 2 * AD, E, xn, E, qq, QH2 * AD + 2 * AD, T, 0, 0, 1);
                    k_kv_store_batch<<<T, AD, 0, s>>>(qq, h.Kq, h.Kd, h.Vq, h.Vd, p0);
                    mark(c, P_QKV);
                    if (attn_tile == 3) k_attn_tile3<<<(T + AT_R - 1) / AT_R, 256, 0, s>>>(qq, h.Kq, h.Kd, h.Vq, h.Vd, p0, T, att);
                    else if (attn_tile == 2) k_attn_tile2<<<(T + AT_R - 1) / AT_R, 256, 0, s>>>(qq, h.Kq, h.Kd, h.Vq, h.Vd, p0, T, att);
                    else if (attn_tile) k_attn_tile<<<(T + AT_R - 1) / AT_R, 256, 0, s>>>(qq, h.Kq, h.Kd, h.Vq, h.Vd, p0, T, att);
                    else k_attn_batch<<<T, QH2 * 32, 0, s>>>(qq, h.Kq, h.Kd, h.Vq, h.Vd, p0, att);
                    mark(c, P_ATT);
                    gemm(s, h.wo, E, QH2 * AD, att, QH2 * AD, bpart, E, T, 0, 0, 1);
                    mark(c, P_AO);
                } else {
                    if (router_gemm) k_router_gemm<<<dim3(NX / 64, (T + 63) / 64), 256, 0, s>>>(h.router, xn, rlog, T);
                    else k_router_mv<<<dim3(NX, T), 128, 0, s>>>(h.router, xn, rlog);
                    k_route<<<T, 32, 0, s>>>(rlog, h.pbias, sel, wts, c == 0 ? ec_tally : nullptr, l);
                    if (c == 0 && tally_d) k_tally<<<T, TOPK, 0, s>>>(sel, l, tally_d);
                    CK(cudaMemsetAsync(b.gcnt, 0, (1 + DG) * (NX + 1) * sizeof(int), s));
                    k_group_count<<<(T * TOPK + 255) / 256, 256, 0, s>>>(sel, T, b.gcnt);
                    k_group_scan<<<1, 32, 0, s>>>(b.gcnt, b.segU, b.segD, b.tiles, b.ntiles);
                    k_group_fill<<<(T * TOPK + 255) / 256, 256, 0, s>>>(sel, T, b.gcnt, b.listU, b.listD);
                    mark(c, P_ROUTE);
                    {   // up: every routed pick by expert -> h row a; the shared expert (all rows) as a dense product -> picks TOPK, TOPK + 1
                        GA g{nullptr, nullptr, FX2, E, xn, E, hh, FX2, 0, b.segU, b.listU, NPK, nullptr, 1, h.eq_up, h.es_up, 1, 0, 0, 0.f};
                        if (wide(T * TOPK / NX) && f16_ok) {
                            g.tiles = b.tiles; g.ntiles = b.ntiles;
                            if (h8) k_q8gemm_h8<<<dim3((FX2 + 127) / 128, 1, std::min(TILE_MAXU, (T * TOPK + 63) / 64 + NX)), 256, 0, s>>>(g);
                            else k_q8gemm_h<<<dim3((FX2 + 63) / 64, 1, std::min(TILE_MAXU, (T * TOPK + 63) / 64 + NX)), 256, 0, s>>>(g);
                        }
                        else if (wide(T * TOPK / NX)) k_q8gemm<4><<<dim3((FX2 + 63) / 64, 1, NX), 256, 0, s>>>(g);
                        else k_q8gemm_t16<<<dim3((FX2 + 127) / 128, NX), 256, 0, s>>>(g);
                        gemm(s, h.sh_up, FS2, E, xn, E, hh + (size_t) TOPK * FX2, NPK * FX2, T, 1, 0, 1);
                    }
                    mark(c, P_EUP);
                    for (int d = 0; d < DG; ++d) {   // down: DGP picks at a time by expert into o's rows, then added in pick order
                        GA g{nullptr, nullptr, E, FX2, hh, FX2, b.o, E, 0, b.segD + d * (NX + 1), b.listD + (size_t) d * T * DGP, 1, wts, 0,
                             h.eq_dn, h.es_dn, 1, 0, DGP, 1.f / 64};
                        if (wide(T * DGP / NX) && f16_ok && f16_down) {
                            g.tiles = b.tiles + 2 * (TILE_MAXU + d * TILE_MAXD); g.ntiles = b.ntiles + 1 + d;
                            if (h8) k_q8gemm_h8<<<dim3((E + 127) / 128, 1, std::min(TILE_MAXD, (T * DGP + 63) / 64 + NX)), 256, 0, s>>>(g);
                            else k_q8gemm_h<<<dim3((E + 63) / 64, 1, std::min(TILE_MAXD, (T * DGP + 63) / 64 + NX)), 256, 0, s>>>(g);
                        }
                        else if (wide(T * DGP / NX)) k_q8gemm<4><<<dim3((E + 63) / 64, 1, NX), 256, 0, s>>>(g);
                        else k_q8gemm_t16<<<dim3((E + 127) / 128, NX), 256, 0, s>>>(g);
                        k_group_sum<<<(T * E + 255) / 256, 256, 0, s>>>(b.o, bpart, T, d == 0);
                    }
                    for (int k = 0; k < FS2 / FX2; ++k)   // the shared expert's two down pieces (weight 1), added last
                        gemm(s, h.sh_dn[k], E, FX2, hh + (size_t) (TOPK + k) * FX2, NPK * FX2, bpart, E, T, 0, 1, f16_down && f16_sh, sh_xsc);
                    mark(c, P_EDN);
                }
    };
    // v7: the chunk in two halves when it is long, so each half's DMA to the other card runs while the other half computes:
    // per card C0(0) D0(0) C1(0) D1(0), then for each block A0(l) C0(l+1) D0(l+1) A1(l) C1(l+1) D1(l+1) (C compute, D the DMA + event,
    // A wait for the other card's half + add). Each step is enqueued on both cards before the next, so no wait precedes its record.
    // NH_SPLIT=1: the halves (the DMA hidden: 0.067 -> 0.006 ms a token) - slower overall (half the tokens an expert a launch, the RAM
    // experts read twice): 7k 1,524 vs 1,660 tok/s, 30k 1,321 vs 1,408. Off by default.
    const bool split = getenv("NH_SPLIT") && atoi(getenv("NH_SPLIT")) == 1;
    // the chunk's partials across in f16 (not with NH_SPLIT: the o buffer holding a half's f16 partial would meet the next block's MoE rows)
    const bool swap16 = !split && !(getenv("NH_SWAP16") && atoi(getenv("NH_SWAP16")) == 0);
    auto enqueue_batch = [&](int T, int p0, bool want_logits, bool want_dump, bool want_rows = false) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpyAsync(C[c].seq_d, seq_h, sizeof(unsigned), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync(C[c].x, C[0].x_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, C[c].st));
            mark(c, -1);
            k_rmsnorm<<<T, 1024, 0, C[c].st>>>(C[c].x, H[c][0].norm, C[c].xn, E, 1);
            mark(c, P_NORM);
        }
        const int nhalf = split && T >= 512 ? 2 : 1;
        const int hr0[2] = {0, nhalf == 2 ? (T / 2 + 63) / 64 * 64 : T};
        const int hT[2] = {hr0[1], T - hr0[1]};
        auto cd = [&](int l, int hf) {   // C and D of block l, half hf, both cards
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                compute(l, c, hr0[hf], hT[hf], p0);
                // the copy on the card's copy stream, after this half's compute; its end (ev / ev2) is what the other card waits for
                if (swap16)   // the partial rounded to f16 in this card's o buffer (free after the MoE step), sent as f16
                    k_tohalf<<<(hT[hf] * E / 2 + 255) / 256, 256, 0, C[c].st>>>(C[c].part + (size_t) hr0[hf] * E,
                                                                              (__half*) C[c].o + (size_t) hr0[hf] * E, hT[hf] * E);
                CK(cudaEventRecord((hf ? C[c].evc2 : C[c].evc)[l], C[c].st));
                CK(cudaStreamWaitEvent(C[c].cs, (hf ? C[c].evc2 : C[c].evc)[l], 0));
                if (swap16)
                    CK(cudaMemcpyAsync((__half*) (C[1 - c].recv + (size_t) (l & 1) * CHK * E) + (size_t) hr0[hf] * E,
                                       (const __half*) C[c].o + (size_t) hr0[hf] * E, (size_t) hT[hf] * E * sizeof(__half), cudaMemcpyDefault, C[c].cs));
                else
                    CK(cudaMemcpyAsync(C[1 - c].recv + (size_t) (l & 1) * CHK * E + (size_t) hr0[hf] * E, C[c].part + (size_t) hr0[hf] * E,
                                       (size_t) hT[hf] * E * sizeof(float), cudaMemcpyDefault, C[c].cs));
                CK(cudaEventRecord((hf ? C[c].ev2 : C[c].ev)[l], C[c].cs));
            }
        };
        auto add = [&](int l, int hf) {   // A of block l, half hf, both cards
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                Card& b = C[c];
                CK(cudaStreamWaitEvent(b.st, (hf ? C[1 - c].ev2 : C[1 - c].ev)[l], 0));   // the other card's half arrived
                CK(cudaStreamWaitEvent(b.st, (hf ? b.ev2 : b.ev)[l], 0));             // and ours left (part's rows are rewritten next)
                const float* nw = l + 1 < NL ? H[c][l + 1].norm : b.onorm;
                const size_t o = (size_t) hr0[hf] * E;
                if (swap16)
                    k_xadd16<<<hT[hf], 1024, 0, b.st>>>(b.x + o, (const __half*) b.o + o, (const __half*) (b.recv + (size_t) (l & 1) * CHK * E) + o,
                                                       c, nw, b.xn + o);
                else k_xadd<<<hT[hf], 1024, 0, b.st>>>(b.x + o, b.part + o, b.recv + (size_t) (l & 1) * CHK * E + o, c, nw, b.xn + o);
                mark(c, P_SWAP);
            }
        };
        for (int hf = 0; hf < nhalf; ++hf) cd(0, hf);
        for (int l = 0; l < NL; ++l) {
            for (int hf = 0; hf < nhalf; ++hf) {
                add(l, hf);
                if (l + 1 < NL) cd(l + 1, hf);
            }
            if (want_dump) {
                CK(cudaSetDevice(0));
                std::vector<float> rows((size_t) T * E);
                CK(cudaMemcpyAsync(rows.data(), C[0].x, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, C[0].st));
                CK(cudaStreamSynchronize(C[0].st));
                dump_blocks[l].insert(dump_blocks[l].end(), rows.begin(), rows.end());
            }
        }
        if (want_dump)
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(c));
                    mv(C[c].st, C[c].ohead, C[c].xn + (size_t) t * E, C[c].logits, V2, E);
                    CK(cudaMemcpyAsync(hlog.data() + (size_t) c * V2, C[c].logits, V2 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
                }
                for (int c = 0; c < 2; ++c) CK(cudaStreamSynchronize(C[c].st));
                dump_logits.insert(dump_logits.end(), hlog.begin(), hlog.end());
            }
        if (want_rows)   // v8: a verify window - every row's logits (one product over the rows) and its argmax
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                gemm(C[c].st, C[c].ohead, V2, E, C[c].xn, E, C[c].wlog, V2, T, 0, 0, 0);
                for (int t = 0; t < T; ++t) k_argmax<<<1, 1024, 0, C[c].st>>>(C[c].wlog + (size_t) t * V2, V2, C[c].wamax + 4 * t);
                CK(cudaMemcpyAsync(C[c].wamax_h, C[c].wamax, (size_t) T * 4 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
            }
        if (want_logits)
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                mv(C[c].st, C[c].ohead, C[c].xn + (size_t) (T - 1) * E, C[c].logits, V2, E);
                k_argmax<<<1, 1024, 0, C[c].st>>>(C[c].logits, V2, C[c].amax);
                CK(cudaMemcpyAsync(C[c].amax_h, C[c].amax, 3 * sizeof(float), cudaMemcpyDeviceToHost, C[c].st));
                mark(c, P_HEAD);
            }
    };
    // the prompt toks[0 .. n) at positions p0 ..: chunks of TB; returns the next token after the last (greedy)
    // NH_ROUTES: the counts so far, added to what the file held when the run started (so runs accumulate a profile)
    std::vector<unsigned> tally_base(NL * NX, 0);
    if (routes_path) {
        if (FILE* f = std::fopen(routes_path, "rb")) {
            if (std::fread(tally_base.data(), sizeof(unsigned), tally_base.size(), f) != tally_base.size()) tally_base.assign(NL * NX, 0);
            std::fclose(f);
        }
    }
    auto tally_write = [&]() {
        if (!tally_d) return;
        std::vector<unsigned> h(NL * NX);
        CK(cudaSetDevice(0));
        CK(cudaMemcpy(h.data(), tally_d, h.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h.size(); ++i) h[i] += tally_base[i];
        const std::string tmp = std::string(routes_path) + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        std::fwrite(h.data(), sizeof(unsigned), h.size(), f);
        std::fclose(f);
        std::rename(tmp.c_str(), routes_path);
    };
    auto read_prompt = [&](const int* tk, int n, int p0, bool want_dump, const std::function<bool(int)>* chunk_done = nullptr,
                           int* nread = nullptr) -> int {
        int next = -1;
        if (nread) *nread = 0;
        for (int c0 = 0; c0 < n; c0 += CHK) {
            const int T = std::min(CHK, n - c0);
            for (int t = 0; t < T; ++t) embed(tk[c0 + t], t);
            ++*seq_h;
            const bool last = c0 + T >= n;
            enqueue_batch(T, p0 + c0, last, want_dump);
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].st)); }
            if (prof) { prof_collect(); --ptoks; ptoks_b += T; }
            for (int c = 0; c < 2; ++c) {
                unsigned err;
                std::memcpy(&err, &C[c].amax_h[2], 4);
                if (err & 1u) die("card " + std::to_string(c) + ": the other card's partial never came (prompt chunk)");
            }
            if (last) {
                int i0, i1;
                std::memcpy(&i0, &C[0].amax_h[1], 4);
                std::memcpy(&i1, &C[1].amax_h[1], 4);
                i1 += V2;
                next = C[1].amax_h[0] > C[0].amax_h[0] ? i1 : i0;
            }
            if (nread) *nread = c0 + T;
            if (chunk_done && !(*chunk_done)(c0 + T) && !last) return -1;
        }
        return next;
    };

    // ---- v8: Scream's serving protocol (q4e::serve: GEN / STOP / QUIT, sampling, stop handling, prompt lookup) over this engine.
    // One conversation; rewinding goes back to a copy of the Mamba / conv states taken after each prompt read (or to 0).
    if (serve_mode) {
        const int eos_id = (int) G->i("tokenizer.ggml.eos_token_id");
        // the snapshot: every Mamba layer's ssm and conv state, both cards (25 MB a card)
        const size_t ssm_n = (size_t) NH2 * DS * HD, conv_n = (size_t) XBC2 * (DC - 1);
        float* snaps[2][2];   // [which][card]: 0 the prompt's (rewind), 1 a verify window's (drafts)
        int n_mamba = 0;
        for (int l = 0; l < NL; ++l) n_mamba += kind[l] == MAMBA;
        // windows only when the server asks for prompt-lookup drafts (--lookup K: windows of K + 1, at most NH_WINDOW / WMAX); else
        // no window snapshot or graphs, and the expert cache keeps that memory
        int lookup_k = 0;
        for (size_t i = 0; i + 1 < q4e_pass.size(); ++i) if (q4e_pass[i] == "--lookup") lookup_k = std::stoi(q4e_pass[i + 1]);
        const int wmax = lookup_k > 0 ? std::max(1, std::min({WMAX, lookup_k + 1, getenv("NH_WINDOW") ? atoi(getenv("NH_WINDOW")) : WMAX})) : 1;
        for (int w = 0; w < (wmax > 1 ? 2 : 1); ++w)
            for (int c = 0; c < 2; ++c) snaps[w][c] = (float*) dmalloc(c, (size_t) n_mamba * (ssm_n + conv_n) * sizeof(float));
        auto states = [&](int mode, int which = 0) {   // 0 save, 1 load, 2 zero
            float* const* snap = snaps[which];
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                size_t o = 0;
                for (int l = 0; l < NL; ++l) {
                    if (kind[l] != MAMBA) continue;
                    Half& h = H[c][l];
                    if (mode == 0) {
                        CK(cudaMemcpyAsync(snap[c] + o, h.ssm_state, ssm_n * 4, cudaMemcpyDeviceToDevice, C[c].st));
                        CK(cudaMemcpyAsync(snap[c] + o + ssm_n, h.conv_state, conv_n * 4, cudaMemcpyDeviceToDevice, C[c].st));
                    } else if (mode == 1) {
                        CK(cudaMemcpyAsync(h.ssm_state, snap[c] + o, ssm_n * 4, cudaMemcpyDeviceToDevice, C[c].st));
                        CK(cudaMemcpyAsync(h.conv_state, snap[c] + o + ssm_n, conv_n * 4, cudaMemcpyDeviceToDevice, C[c].st));
                    } else {
                        CK(cudaMemsetAsync(h.ssm_state, 0, ssm_n * 4, C[c].st));
                        CK(cudaMemsetAsync(h.conv_state, 0, conv_n * 4, C[c].st));
                    }
                    o += ssm_n + conv_n;
                }
            }
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].st)); }
        };
        struct NhServe : q4e::ServeEngine {
            int V_ = 0, ctx_ = 0, eos_ = -1;
            std::vector<int> held;   // positions 0 .. held.size() - 1 are read
            int snap_pos = -1;       // the snapshot's position (-1: none)
            int pending = -1;        // verify's token, kept by commit
            std::vector<float> host_logits;
            std::function<int(const int*, int, int, const std::function<bool(int)>*, int*)> read;
            std::function<int(int, int)> step1;
            std::function<void(const int*, int, int, int*)> window;   // read win[0 .. n) at p0, rows' greedy tokens
            std::function<void(const int*, int, int)> reread;          // read win[0 .. n) at p0 (states only)
            std::function<void(int, int)> states2;                    // (mode, which)
            int wmax_ = 1, last_n = 1;
            std::vector<int> win_;
            std::function<void(int)> states;
            std::function<void(float*, int)> pull_logits;            // row r of the last window (-1: the last token's)
            std::function<int(int, int, float*, int*)> top_k;
            std::function<bool(int, const int*, int, float*)> gather;
            std::function<void()> tally;   // NH_ROUTES: the counts written out (after each prompt read, every 256 tokens written)
            int since_tally = 0;
            std::function<void()> promote;   // the expert cache's promotions (after each prompt read, every 128 tokens written)
            int since_promote = 0;
            const long* promoted = nullptr;
            int vocab() const override { return V_; }
            int max_context() const override { return ctx_; }
            bool is_eos(int t) const override { return t == eos_; }
            int max_window() const override { return wmax_; }
            const std::vector<int>& tokens() const override { return held; }
            int rewind(int p) override {
                if (p >= (int) held.size()) return (int) held.size();
                if (snap_pos >= 0 && snap_pos <= p && snap_pos <= (int) held.size()) {
                    states(1);
                    held.resize(snap_pos);
                } else {
                    states(2);
                    held.clear();
                    snap_pos = -1;
                }
                return (int) held.size();
            }
            int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
                if ((int) held.size() + n > ctx_) throw std::runtime_error("the prompt does not fit the context");
                int got = 0;
                last_n = 1;
                const int nx = read(ids, n, (int) held.size(), &chunk_done, &got);
                held.insert(held.end(), ids, ids + got);
                if (nx >= 0) {   // the whole prompt read: the snapshot moves here
                    states(0);
                    snap_pos = (int) held.size();
                }
                if (tally) tally();
                if (promote) { promote(); since_promote = 0; }
                return nx;
            }
            void verify(const int* win, int n, int* next) override {
                if (n < 1 || n > wmax_) throw std::runtime_error("verify: a window of 1 .. max_window tokens");
                if ((int) held.size() + n > ctx_) throw std::runtime_error("the context is full");
                win_.assign(win, win + n);
                last_n = n;
                if (n == 1) {
                    next[0] = step1(win[0], (int) held.size());
                    return;
                }
                states2(0, 1);   // the states before the window: a partial acceptance goes back to them
                window(win, n, (int) held.size(), next);
            }
            void commit(int a) override {
                if (last_n > 1 && a + 1 < last_n) {   // some drafts refused: the states as before the window, then the kept tokens again
                    states2(1, 1);
                    reread(win_.data(), a + 1, (int) held.size());
                }
                held.insert(held.end(), win_.begin(), win_.begin() + a + 1);
                pending = win_[a];
                if (tally && ++since_tally >= 256) { since_tally = 0; tally(); }
                if (promote && ++since_promote >= 128) { since_promote = 0; promote(); }
            }
            const float* logits(int r) override {
                host_logits.resize((size_t) V_);
                pull_logits(host_logits.data(), last_n > 1 ? r : -1);
                return host_logits.data();
            }
            int top_logits(int r, int k, float* vals, int* ids) override { return top_k(last_n > 1 ? r : -1, k, vals, ids); }
            bool logits_at(int r, const int* ids, int n, float* out) override { return gather(last_n > 1 ? r : -1, ids, n, out); }
            std::string info() const override { return "engine=engine-nh" + (promoted ? " experts_promoted=" + std::to_string(*promoted) : std::string()); }
        };
        NhServe eng;
        eng.V_ = V; eng.ctx_ = ctx; eng.eos_ = eos_id;
        eng.read = [&](const int* ids, int n, int p0, const std::function<bool(int)>* cd, int* got) { return read_prompt(ids, n, p0, false, cd, got); };
        eng.step1 = [&](int tok, int pos) { return step(tok, pos, false); };
        eng.states = [&](int mode) { states(mode, 0); };
        eng.states2 = [&](int mode, int which) { states(mode, which); };
        eng.wmax_ = wmax;
        auto run_rows = [&](const int* w, int n, int p0, bool rows) {
            for (int t = 0; t < n; ++t) { embed(w[t], t); wpos_h[t] = p0 + t; }
            ++*seq_h;
            run_window(n, rows);
        };
        eng.window = [&](const int* w, int n, int p0, int* next) {
            run_rows(w, n, p0, true);
            for (int t = 0; t < n; ++t) {   // each row's argmax: card 0 holds the vocabulary's lower half (ties to it)
                int i0, i1;
                std::memcpy(&i0, &C[0].wamax_h[4 * t + 1], 4);
                std::memcpy(&i1, &C[1].wamax_h[4 * t + 1], 4);
                next[t] = C[1].wamax_h[4 * t] > C[0].wamax_h[4 * t] ? i1 + V2 : i0;
            }
        };
        eng.reread = [&](const int* w, int n, int p0) { run_rows(w, n, p0, false); };
        if (tally_d) eng.tally = tally_write;
        auto row_of = [&](int c, int r) -> const float* { return r < 0 ? C[c].logits : C[c].wlog + (size_t) r * V2; };
        eng.pull_logits = [&](float* out, int r) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(out + (size_t) c * V2, row_of(c, r), V2 * sizeof(float), cudaMemcpyDeviceToHost));
            }
        };
        // the top k of the row on each card (its half of the vocabulary), merged on the host: the picker's order, exact values
        constexpr int TK_MAX = 1024;
        unsigned long long *tk_d[2][2], *tk_h[2];
        int* tg_id[2];
        float *tg_out[2], *tg_hout[2];
        int* tg_hid;
        for (int c = 0; c < 2; ++c) {
            const size_t nkeys = (size_t) ((V2 + 2047) / 2048) * TK_MAX;
            tk_d[c][0] = (unsigned long long*) dmalloc(c, nkeys * 8);
            tk_d[c][1] = (unsigned long long*) dmalloc(c, nkeys * 8);
            CK(cudaHostAlloc((void**) &tk_h[c], TK_MAX * 8, cudaHostAllocPortable));
            tg_id[c] = (int*) dmalloc(c, TK_MAX * 4);
            tg_out[c] = (float*) dmalloc(c, TK_MAX * 4);
            CK(cudaHostAlloc((void**) &tg_hout[c], TK_MAX * 4, cudaHostAllocPortable));
        }
        CK(cudaHostAlloc((void**) &tg_hid, TK_MAX * 4, cudaHostAllocPortable));
        eng.top_k = [&](int r, int k, float* vals, int* ids) -> int {
            if (k < 1 || k > TK_MAX) return -1;
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                int n = V2, blocks = (n + 2047) / 2048, cur = 0;
                k_top_keys<<<blocks, 1024, 0, C[c].st>>>(row_of(c, r), nullptr, n, V2 * c, k, tk_d[c][cur]);
                while (blocks > 1) {
                    n = blocks * k, blocks = (n + 2047) / 2048;
                    k_top_keys<<<blocks, 1024, 0, C[c].st>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                    cur = 1 - cur;
                }
                CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, C[c].st));
            }
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].st)); }
            int a = 0, b = 0;   // both lists descending: the first k of the two
            for (int i = 0; i < k; ++i) {
                const unsigned long long key = (b >= k || (a < k && tk_h[0][a] > tk_h[1][b])) ? tk_h[0][a++] : tk_h[1][b++];
                const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
                std::memcpy(&vals[i], &u, 4);
                ids[i] = (int) ~(uint32_t) key;
            }
            return k;
        };
        eng.gather = [&](int r, const int* ids, int n, float* out) -> bool {
            if (n < 0 || n > TK_MAX) return false;
            if (n == 0) return true;
            std::memcpy(tg_hid, ids, (size_t) n * 4);
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpyAsync(tg_id[c], tg_hid, (size_t) n * 4, cudaMemcpyHostToDevice, C[c].st));
                k_gather_row<<<(n + 255) / 256, 256, 0, C[c].st>>>(row_of(c, r), V2 * c, V2, tg_id[c], n, tg_out[c]);
                CK(cudaMemcpyAsync(tg_hout[c], tg_out[c], (size_t) n * 4, cudaMemcpyDeviceToHost, C[c].st));
            }
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].st)); }
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= V) return false;
                out[i] = tg_hout[ids[i] / V2][i];
            }
            return true;
        };
        // the window graphs first (CUDA takes their memory outside the arena: --reserve-mib keeps room for them)
        if (wmax > 1 && win_graph) {
            for (int T = 2; T <= wmax; ++T) { capture_window(T, true); capture_window(T, false); }
            size_t fr = 0, tt = 0;
            CK(cudaSetDevice(0)); CK(cudaMemGetInfo(&fr, &tt));
            std::fprintf(stderr, "nh: window graphs for 2 .. %d tokens made; %zu MiB free outside the arena\n", wmax, fr >> 20);
        }
        // ---- v8: the expert cache - VRAM slots for the RAM experts this conversation uses most, promoted after each prompt read and
        // every 128 tokens written (counts halved each time; a candidate needs 3 or more and twice its victim's). Only the layer tables'
        // entries change, so the token graph stays as it is.
        const size_t qb = (size_t) FX2 * E, sb = (size_t) FX2 * (E / 32) * 2;           // a matrix half's q and s bytes (up and down alike)
        auto al256 = [](size_t x) { return (x + 255) & ~(size_t) 255; };
        const size_t slot_bytes = 2 * (al256(qb) + al256(sb));
        int n_slots = 0;
        char* slots[2] = {nullptr, nullptr};
        if (ec_on) {
            const long keep = getenv("NH_CACHE_KEEP_MIB") ? atol(getenv("NH_CACHE_KEEP_MIB")) : 24;
            const size_t fr = std::min(dfree(0), dfree(1));
            n_slots = fr > (size_t) keep * 1048576 ? (int) ((fr - (size_t) keep * 1048576) / slot_bytes) : 0;
            if (getenv("NH_CACHE_SLOTS")) n_slots = std::min(n_slots, atoi(getenv("NH_CACHE_SLOTS")));
            for (int c = 0; c < 2 && n_slots > 0; ++c) slots[c] = (char*) dmalloc(c, (size_t) n_slots * slot_bytes);
        }
        std::vector<std::pair<int, int>> slot_owner(n_slots, {-1, -1});   // (layer, expert)
        std::vector<std::vector<int>> slot_of(NL, std::vector<int>(NX, -1));
        std::vector<double> ec_cnt(NL * NX, 0.0);
        std::vector<unsigned> ec_new(NL * NX);
        long n_promoted = 0;
        auto set_entry = [&](int c, int l, int e, const QM& up, const QM& dn) {
            Half& h = H[c][l];
            CK(cudaMemcpyAsync((void*) (h.eq_up + e), &up.q, sizeof(void*), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync((void*) (h.es_up + e), &up.s, sizeof(void*), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync((void*) (h.eq_dn + e), &dn.q, sizeof(void*), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaMemcpyAsync((void*) (h.es_dn + e), &dn.s, sizeof(void*), cudaMemcpyHostToDevice, C[c].st));
            CK(cudaStreamSynchronize(C[c].st));   // the host values must outlive the copies
        };
        auto promote = [&]() {
            if (n_slots == 0) return;
            const long before = n_promoted;
            struct Log { const long& b; const long& n; ~Log() { if (n > b) std::fprintf(stderr, "nh: expert cache: %ld promoted (%ld in all)\n", n - b, n); } } log_{before, n_promoted};
            CK(cudaSetDevice(0));
            CK(cudaMemcpy(ec_new.data(), ec_tally, ec_new.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
            CK(cudaMemset(ec_tally, 0, ec_new.size() * sizeof(unsigned)));
            for (size_t i = 0; i < ec_cnt.size(); ++i) ec_cnt[i] = ec_cnt[i] * 0.5 + ec_new[i];
            std::vector<std::pair<double, int>> cand;
            for (int l = 0; l < NL; ++l)
                for (int e = 0; e < NX; ++e)
                    if (isram[0][l][e] && slot_of[l][e] < 0 && ec_cnt[l * NX + e] >= 3.0) cand.push_back({ec_cnt[l * NX + e], l * NX + e});
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (auto& [cnt, le] : cand) {
                int v = -1;
                double vc = 1e30;
                for (int i = 0; i < n_slots; ++i) {
                    const double oc = slot_owner[i].first < 0 ? -1.0 : ec_cnt[slot_owner[i].first * NX + slot_owner[i].second];
                    if (oc < vc) { vc = oc; v = i; }
                }
                if (v < 0 || (vc >= 0 && cnt <= 2 * vc)) break;
                const int l = le / NX, e = le % NX;
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(c));
                    if (slot_owner[v].first >= 0) {   // the victim back to its host copy
                        const int vl = slot_owner[v].first, ve = slot_owner[v].second;
                        set_entry(c, vl, ve, ramx[c][vl][ve].up, ramx[c][vl][ve].dn);
                    }
                    char* b = slots[c] + (size_t) v * slot_bytes;
                    QM up{(const int8_t*) b, (const uint16_t*) (b + al256(qb))};
                    QM dn{(const int8_t*) (b + al256(qb) + al256(sb)), (const uint16_t*) (b + 2 * al256(qb) + al256(sb))};
                    const RamX& rx = ramx[c][l][e];
                    CK(cudaMemcpyAsync((void*) up.q, rx.up.q, qb, cudaMemcpyDefault, C[c].st));
                    CK(cudaMemcpyAsync((void*) up.s, rx.up.s, sb, cudaMemcpyDefault, C[c].st));
                    CK(cudaMemcpyAsync((void*) dn.q, rx.dn.q, qb, cudaMemcpyDefault, C[c].st));
                    CK(cudaMemcpyAsync((void*) dn.s, rx.dn.s, sb, cudaMemcpyDefault, C[c].st));
                    set_entry(c, l, e, up, dn);
                }
                if (slot_owner[v].first >= 0) slot_of[slot_owner[v].first][slot_owner[v].second] = -1;
                slot_owner[v] = {l, e};
                slot_of[l][e] = v;
                ++n_promoted;
            }
        };
        if (ec_on) std::fprintf(stderr, "nh: expert cache: %d slots a card (%.0f MiB)\n", n_slots, n_slots * slot_bytes / 1048576.0);
        eng.promote = promote;
        eng.promoted = &n_promoted;
        std::vector<std::string> qa = {"nh", "--serve", "--native", model, "--max-context", std::to_string(ctx)};
        qa.insert(qa.end(), q4e_pass.begin(), q4e_pass.end());
        std::vector<char*> qv;
        for (auto& x : qa) qv.push_back(x.data());
        q4e::ServeArgs sa;
        try { sa = q4e::parse_serve_args((int) qv.size(), qv.data()); } catch (const std::exception& e) { die(e.what()); }
        std::fprintf(stderr, "nh: serving (context %d, eos %d)\n", ctx, eos_id);
        return q4e::serve(eng, sa);
    }

    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    const bool step_prompt = getenv("NH_STEP_PROMPT") && atoi(getenv("NH_STEP_PROMPT"));
    if (step_prompt)
        for (int i = 0; i < n_prompt; ++i) next = step(toks[i], i, !dump.empty());
    else
        next = read_prompt(toks.data(), n_prompt, 0, !dump.empty());
    const double psec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "nh: prompt %d tokens in %.2f s (%.1f tok/s, %s)\n", n_prompt, psec, n_prompt / psec,
                 step_prompt ? "one at a time" : (std::to_string(CHK) + " at a time").c_str());
    if (ngen == 0) prof_report();

    if (!dump.empty()) {
        auto wr = [&](const std::string& n, const std::vector<float>& v) {
            FILE* f = std::fopen((dump + "/" + n + ".bin").c_str(), "wb");
            if (!f) die("cannot write " + dump);
            std::fwrite(v.data(), sizeof(float), v.size(), f);
            std::fclose(f);
        };
        wr("logits", dump_logits);
        for (int l = 0; l < NL; ++l) wr("nemotron_h_block_out-" + std::to_string(l), dump_blocks[l]);
        std::fprintf(stderr, "nh: dumped %d positions to %s\n", n_prompt, dump.c_str());
    }

    if (ngen > 0) {
        std::printf("generated:");
        auto tg = std::chrono::steady_clock::now();
        for (int i = 0; i < ngen; ++i) {
            std::printf(" %d", next);
            next = step(next, n_prompt + i, false);
        }
        const double gsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
        std::printf("\n");
        std::fprintf(stderr, "nh: wrote %d tokens in %.2f s (%.1f tok/s)\n", ngen, gsec, ngen / gsec);
        prof_report();
    }
    if (tally_d) {
        tally_write();
        std::fprintf(stderr, "nh: routed picks counted into %s ([%d][%d] u32, added to what it held)\n", routes_path, NL, NX);
    }
    for (int c = 0; c < 2; ++c) {
        size_t fr = 0, tt = 0;
        CK(cudaSetDevice(c));
        CK(cudaMemGetInfo(&fr, &tt));
        std::fprintf(stderr, "nh: card %d at the end: %zu MiB free outside the arena (kept %ld), arena %zu MiB unused\n", c, fr >> 20,
                     g_keep_mib, dfree(c) >> 20);
    }
    return 0;
}
