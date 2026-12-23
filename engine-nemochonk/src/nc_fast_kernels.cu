// nc_fast_kernels.cu — P100 (sm_60) fast decode kernels for Mistral-5-Nano (NemoChonk).
// MXFP4 expert decode: one block handles a whole group (1..4 tokens) with shared half activations,
// a 256-entry half2 E2M1 lookup table, and half2 FMA; fp32 accumulation per 32-weight block.
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"
#include <type_traits>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t i = __float_as_uint(x);
    return (uint16_t)((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ __nv_bfloat16 bf16_from_f32(float x) {
    uint16_t r = f32_to_bf16_bits(x);
    __nv_bfloat16 o; std::memcpy(&o, &r, 2); return o;
}
__device__ __forceinline__ float d_e8m0_to_f32_local(uint8_t e) {
    return e == 0 ? 0.0f : __uint_as_float((uint32_t)e << 23);
}
__device__ __forceinline__ float d_e2m1_2x_local(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float d_bf16_round_local(float x) {
    uint16_t r = f32_to_bf16_bits(x);
    return __uint_as_float((uint32_t)r << 16);
}
__device__ __forceinline__ float d_clamped_relu2_local(float x) {
    if (x <= 0.0f) return 0.0f;
    float c = 16.0f * tanhf(x * (1.0f / 16.0f));
    c = d_bf16_round_local(c);
    return c > 0.0f ? c * c : 0.0f;
}
__device__ __forceinline__ float clamp_relu2_scale(float x, float cs, float inv) {
    if (x <= 0.0f) return 0.0f;
    float c = cs * tanhf(x * inv);
    c = d_bf16_round_local(c);
    return c > 0.0f ? c * c : 0.0f;
}
__device__ __forceinline__ __half e2m1_h(int nib) {
    return __float2half_rn(d_e2m1_2x_local((uint32_t)nib));
}

// W1 (gate|up fused): inter_dim rows x latent_dim cols, 8 lanes per row, 32 rows per 256-thread block.
template <int NT, int CNT>
__global__ __launch_bounds__(NT, 2)
void k_w1_decode(const __nv_bfloat16* __restrict__ latent_in,
                 const GpuExpertGroup* __restrict__ groups,
                 const int32_t* __restrict__ group_tok_ids,
                 __nv_bfloat16* __restrict__ inter_out,
                 int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * (NT / 8) + sub_wid;
    if (row >= inter_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = latent_dim >> 5;
    constexpr int PAD = 34;
    const int x_stride = n_blocks * PAD;
    extern __shared__ uint16_t sx[];
    __shared__ uint32_t shut[256];
    __shared__ int32_t s_toks[8];
    if (tid < CNT) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    for (int i = tid; i < 256; i += NT) {
        __half2 h = __halves2half2(e2m1_h(i & 15), e2m1_h(i >> 4));
        shut[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(latent_in + (int64_t)s_toks[m] * latent_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < latent_dim; j += NT) {
            float f = __uint_as_float((uint32_t)src[j] << 16);
            dst[(j >> 5) * PAD + (j & 31)] = __half_as_ushort(__float2half_rn(f));
        }
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float D = d_e8m0_to_f32_local(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) ah[m] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lb = (p >> (k * 8)) & 0xFFu;
                uint32_t wbits = shut[lb];
                __half2 w2 = *reinterpret_cast<__half2*>(&wbits);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        sx + (size_t)m * x_stride + blk * PAD + (u << 3) + (k << 1));
                    __half2 x2 = *reinterpret_cast<__half2*>(&xb);
                    ah[m] = __hfma2(w2, x2, ah[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(ah[m]);
            acc[m] = fmaf(D, f.x + f.y, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (sub_lane == 0)
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                bf16_from_f32(clamp_relu2_scale(v, clamp_scale, inv_clamp));
    }
}

// W2 (down): latent_dim rows x inter_dim cols, one warp per row, 16 rows per 512-thread block.
template <int NT, int CNT>
__global__ __launch_bounds__(NT, 1)
void k_w2_decode(const __nv_bfloat16* __restrict__ inter_in,
                 const GpuExpertGroup* __restrict__ groups,
                 const int32_t* __restrict__ group_tok_ids,
                 const float* __restrict__ group_weights,
                 float* __restrict__ latent_accum,
                 int latent_dim, int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (NT / 32) + wid;
    if (row >= latent_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = inter_dim >> 5;
    constexpr int PAD = 34;
    const int x_stride = n_blocks * PAD;
    extern __shared__ uint16_t sx[];
    __shared__ uint32_t shut[256];
    __shared__ int32_t s_toks[8];
    if (tid < CNT) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    for (int i = tid; i < 256; i += NT) {
        __half2 h = __halves2half2(e2m1_h(i & 15), e2m1_h(i >> 4));
        shut[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < inter_dim; j += NT) {
            float f = __uint_as_float((uint32_t)src[j] << 16);
            dst[(j >> 5) * PAD + (j & 31)] = __half_as_ushort(__float2half_rn(f));
        }
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float D = d_e8m0_to_f32_local(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) ah[m] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lb = (p >> (k * 8)) & 0xFFu;
                uint32_t wbits = shut[lb];
                __half2 w2 = *reinterpret_cast<__half2*>(&wbits);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        sx + (size_t)m * x_stride + blk * PAD + (u << 3) + (k << 1));
                    __half2 x2 = *reinterpret_cast<__half2*>(&xb);
                    ah[m] = __hfma2(w2, x2, ah[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(ah[m]);
            acc[m] = fmaf(D, f.x + f.y, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            int tok = s_toks[m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row],
                      v * group_weights[grp.tok_offset + m]);
        }
    }
}

template <int CNT>
void launch_bucket(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups,
                   const int32_t* d_tok, const float* d_wt,
                   __nv_bfloat16* inter, float* accum,
                   int n_groups, int latent_dim, int inter_dim, float clamp_scale,
                   cudaStream_t stream) {
    const int w1_smem = CNT * (latent_dim / 32) * 34 * (int)sizeof(uint16_t);
    const int w2_smem = CNT * (inter_dim / 32) * 34 * (int)sizeof(uint16_t);
    dim3 g1((inter_dim + 63) / 64, n_groups);
    k_w1_decode<512, CNT><<<g1, 512, w1_smem, stream>>>(
        latent_in, d_groups, d_tok, inter, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    dim3 g2((latent_dim + 15) / 16, n_groups);
    k_w2_decode<512, CNT><<<g2, 512, w2_smem, stream>>>(
        inter, d_groups, d_tok, d_wt, accum, latent_dim, inter_dim);
}

}  // namespace

// Groups must be sorted by count (1..4); counts[c] = number of groups with count c.
void nc_mxfp4_experts_gpu_decode_fast(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    const int counts[5], cudaStream_t stream) {
    int off = 0;
    for (int c = 1; c <= 4; ++c) {
        int n = counts[c];
        if (n <= 0) continue;
        switch (c) {
            case 1: launch_bucket<1>(latent_in, d_groups + off, d_group_tok_ids, d_group_weights,
                                     inter_scratch, latent_accum, n, latent_dim, inter_dim, clamp_scale, stream); break;
            case 2: launch_bucket<2>(latent_in, d_groups + off, d_group_tok_ids, d_group_weights,
                                     inter_scratch, latent_accum, n, latent_dim, inter_dim, clamp_scale, stream); break;
            case 3: launch_bucket<3>(latent_in, d_groups + off, d_group_tok_ids, d_group_weights,
                                     inter_scratch, latent_accum, n, latent_dim, inter_dim, clamp_scale, stream); break;
            case 4: launch_bucket<4>(latent_in, d_groups + off, d_group_tok_ids, d_group_weights,
                                     inter_scratch, latent_accum, n, latent_dim, inter_dim, clamp_scale, stream); break;
        }
        off += n;
    }
}



// ============================================================================
// Q8_0 dense fast path (M=1..4): Q8_1 activation quantization + software DP4A,
// 4 rows per warp to reuse activations across rows (P100 sm_60 vmad).
// ============================================================================
namespace {

__device__ __forceinline__ float bf16_bits_to_f32_local(uint16_t r) {
    return __uint_as_float((uint32_t)r << 16);
}

__global__ void k_quant_act_q8_1(const __nv_bfloat16* __restrict__ A, int8_t* __restrict__ aq,
                                 float* __restrict__ ad, int M, int K) {
    const int nb = (K + 31) >> 5;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= M * nb) return;
    const int m = warp_global / nb;
    const int blk = warp_global % nb;
    const int j = blk * 32 + lane;
    float x = (j < K) ? bf16_bits_to_f32_local(*reinterpret_cast<const uint16_t*>(A + (size_t)m * K + j)) : 0.0f;
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    int q = (d > 0.0f) ? (int)lrintf(x / d) : 0;
    q = max(-127, min(127, q));
    if (j < K) aq[(size_t)m * K + j] = (int8_t)q;
    if (lane == 0) ad[m * nb + blk] = d;
}

template <typename OutT, int M, int R>
__global__ __launch_bounds__(256)
void k_q8_dense_fast(const int8_t* __restrict__ aq, const float* __restrict__ ad,
                     const uint8_t* __restrict__ W, OutT* __restrict__ C, int N, int K, int ldc) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= N) return;
    const int nblk = (K + 31) >> 5;
    const int sbytes = (nblk * 2 + 15) & ~15;
    const int rbytes = sbytes + nblk * 32;
    const int8_t* qr[R];
    const uint16_t* dr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, N - 1);
        const uint8_t* wr = W + (int64_t)row * rbytes;
        qr[r] = reinterpret_cast<const int8_t*>(wr + sbytes);
        dr[r] = reinterpret_cast<const uint16_t*>(wr);
    }
    float acc[R][M];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    for (int c = lane * 16; c < K; c += 512) {
        const int b = c >> 5;
        int4 a[M];
        float da[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            a[m] = __ldg(reinterpret_cast<const int4*>(aq + (size_t)m * K + c));
            da[m] = ad[m * nblk + b];
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int4 w = __ldg(reinterpret_cast<const int4*>(qr[r] + c));
            const uint16_t sb = __ldg(dr[r] + b);
            float dw;
            __half hs; std::memcpy(&hs, &sb, 2); dw = __half2float(hs);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                int s = STRATA_DP4A(w.x, a[m].x, 0);
                s = STRATA_DP4A(w.y, a[m].y, s);
                s = STRATA_DP4A(w.z, a[m].z, s);
                s = STRATA_DP4A(w.w, a[m].w, s);
                acc[r][m] = fmaf(dw * da[m], (float)s, acc[r][m]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= N) break;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                    C[(size_t)m * ldc + row0 + r] = bf16_from_f32(v);
                } else {
                    C[(size_t)m * ldc + row0 + r] = (OutT)v;
                }
            }
        }
    }
}

template <typename OutT, int M>
void launch_q8_dense_r(const int8_t* aq, const float* ad, const uint8_t* W, OutT* C,
                       int N, int K, int ldc, int rows_per_warp, cudaStream_t stream) {
    const int block_rows = 8 * rows_per_warp;
    const int grid = (N + block_rows - 1) / block_rows;
    if (rows_per_warp == 1)
        k_q8_dense_fast<OutT, M, 1><<<grid, 256, 0, stream>>>(aq, ad, W, C, N, K, ldc);
    else if (rows_per_warp == 2)
        k_q8_dense_fast<OutT, M, 2><<<grid, 256, 0, stream>>>(aq, ad, W, C, N, K, ldc);
    else
        k_q8_dense_fast<OutT, M, 4><<<grid, 256, 0, stream>>>(aq, ad, W, C, N, K, ldc);
}

template <typename OutT>
void nc_q8w_linear_fast_impl(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                             int M, int N, int K, int ldc, cudaStream_t stream, __nv_bfloat16* scratch) {
    if (!scratch || M < 1 || M > 4 || (K & 31) != 0) return; // caller handles fallback
    int8_t* aq = reinterpret_cast<int8_t*>(scratch);
    size_t aq_bytes = ((size_t)M * (size_t)K + 15u) & ~size_t(15u);
    float* ad = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + aq_bytes);
    const int nb = (K + 31) >> 5;
    const int warps = M * nb;
    k_quant_act_q8_1<<<(warps + 7) / 8, 256, 0, stream>>>(A, aq, ad, M, K);
    const int rpw = (N >= 4096) ? 4 : 2;
    const int l = (ldc > 0) ? ldc : N;
    switch (M) {
        case 1: launch_q8_dense_r<OutT, 1>(aq, ad, W, C, N, K, l, rpw, stream); break;
        case 2: launch_q8_dense_r<OutT, 2>(aq, ad, W, C, N, K, l, rpw, stream); break;
        case 3: launch_q8_dense_r<OutT, 3>(aq, ad, W, C, N, K, l, rpw, stream); break;
        case 4: launch_q8_dense_r<OutT, 4>(aq, ad, W, C, N, K, l, rpw, stream); break;
    }
}

}  // namespace

bool nc_q8w_linear_fast_bf16(const __nv_bfloat16* A, const uint8_t* W, __nv_bfloat16* C,
                             int M, int N, int K, cudaStream_t stream, __nv_bfloat16* scratch) {
    if (!scratch || M < 1 || M > 4 || (K & 31) != 0) return false;
    nc_q8w_linear_fast_impl<__nv_bfloat16>(A, W, C, M, N, K, N, stream, scratch);
    return true;
}
bool nc_q8w_linear_fast_f32(const __nv_bfloat16* A, const uint8_t* W, float* C,
                            int M, int N, int K, cudaStream_t stream, __nv_bfloat16* scratch) {
    if (!scratch || M < 1 || M > 4 || (K & 31) != 0) return false;
    nc_q8w_linear_fast_impl<float>(A, W, C, M, N, K, N, stream, scratch);
    return true;
}


// ============================================================================
// GDP fast recurrence: one warp per (head, DV_TILE=2 output rows); each lane owns
// 4 of the 128 dk values, so all reductions are warp shuffles with no shared/sync.
// ============================================================================
namespace {

__device__ __forceinline__ float d_sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus_f(float x) { return (x <= 20.0f) ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <int DV_TILE>
__global__ __launch_bounds__(128, 4)
void k_gdp_recurrence_warp(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k,
                           const __nv_bfloat16* __restrict__ v,
                           const __nv_bfloat16* __restrict__ decay_raw,
                           const __nv_bfloat16* __restrict__ beta_raw,
                           const float* __restrict__ A_log,
                           const float* __restrict__ dt_bias,
                           float* __restrict__ ssm_state,
                           __nv_bfloat16* __restrict__ out,
                           int T, int H, int dv, int n_hh, float decay_lower_bound,
                           float* __restrict__ ssm_hist) {
    const int warp_in_block = threadIdx.x >> 5;
    const int wg = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int warps_per_head = dv / DV_TILE;
    const int h = wg / warps_per_head;
    const int dvt = wg % warps_per_head;
    if (h >= H) return;
    const int lane = threadIdx.x & 31;
    const int dv0 = dvt * DV_TILE;
    float s[DV_TILE][4];
    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    #pragma unroll
    for (int r = 0; r < DV_TILE; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            s[r][i] = head_state[(int64_t)(dv0 + r) * 128 + lane + 32 * i];
    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    for (int t = 0; t < T; ++t) {
        float d_in = bf16_bits_to_f32_local(*reinterpret_cast<const uint16_t*>(&decay_raw[(int64_t)t * H + h])) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus_f(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < DV_TILE; ++r)
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[r][i] *= decay_f;
        const int64_t kh_base = ((int64_t)t * H + h) * n_hh;
        for (int hh = 0; hh < n_hh; ++hh) {
            float kk[4];
            float ksq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint16_t bits = *reinterpret_cast<const uint16_t*>(
                    &k[(kh_base + hh) * 128 + lane + 32 * i]);
                kk[i] = bf16_bits_to_f32_local(bits);
                ksq = fmaf(kk[i], kk[i], ksq);
            }
            ksq = warp_sum_f(ksq);
            const float kinv = rsqrtf(ksq + 1e-6f);
            float khat[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) khat[i] = kk[i] * kinv;
            float vv[DV_TILE];
            #pragma unroll
            for (int r = 0; r < DV_TILE; ++r)
                vv[r] = bf16_bits_to_f32_local(*reinterpret_cast<const uint16_t*>(
                    &v[(kh_base + hh) * 64 + dv0 + r]));
            float p[DV_TILE];
            #pragma unroll
            for (int r = 0; r < DV_TILE; ++r) {
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc = fmaf(s[r][i], khat[i], acc);
                p[r] = warp_sum_f(acc);
            }
            const float beta_f = d_sigmoid_f(bf16_bits_to_f32_local(
                *reinterpret_cast<const uint16_t*>(&beta_raw[kh_base + hh])));
            #pragma unroll
            for (int r = 0; r < DV_TILE; ++r) {
                float delta = (vv[r] - p[r]) * beta_f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) s[r][i] = fmaf(delta, khat[i], s[r][i]);
            }
        }
        float qq[4];
        float qsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t bits = *reinterpret_cast<const uint16_t*>(
                &q[((int64_t)t * H + h) * 128 + lane + 32 * i]);
            qq[i] = bf16_bits_to_f32_local(bits);
            qsq = fmaf(qq[i], qq[i], qsq);
        }
        qsq = warp_sum_f(qsq);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        float qhat[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) qhat[i] = qq[i] * qinv;
        float po[DV_TILE];
        #pragma unroll
        for (int r = 0; r < DV_TILE; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc = fmaf(s[r][i], qhat[i], acc);
            po[r] = warp_sum_f(acc);
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < DV_TILE; ++r)
                out[((int64_t)t * H + h) * 64 + dv0 + r] = bf16_from_f32(po[r]);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < DV_TILE; ++r)
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    hist_h[(int64_t)(dv0 + r) * 128 + lane + 32 * i] = s[r][i];
        }
    }
    #pragma unroll
    for (int r = 0; r < DV_TILE; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            head_state[(int64_t)(dv0 + r) * 128 + lane + 32 * i] = s[r][i];
}

}  // namespace

void nc_gdp_recurrence_fast(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                            const float* A_log, const float* dt_bias,
                            float* ssm_state, __nv_bfloat16* out,
                            int T, int n_heads, int n_hh, int dv, float decay_lower_bound,
                            cudaStream_t stream, float* ssm_hist) {
    constexpr int DV_TILE = 2;
    const int warps = n_heads * (dv / DV_TILE);
    const int blocks = (warps + 3) / 4;
    k_gdp_recurrence_warp<DV_TILE><<<blocks, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
        T, n_heads, dv, n_hh, decay_lower_bound, ssm_hist);
}

bool nc_q8w_linear_fast_f32_stride(const __nv_bfloat16* A, const uint8_t* W, float* C,
                                   int M, int N, int K, int ldc, cudaStream_t stream, __nv_bfloat16* scratch) {
    if (!scratch || M < 1 || M > 4 || (K & 31) != 0) return false;
    nc_q8w_linear_fast_impl<float>(A, W, C, M, N, K, ldc, stream, scratch);
    return true;
}

bool nc_q8w_linear_fast_bf16_stride(const __nv_bfloat16* A, const uint8_t* W, __nv_bfloat16* C,
                                   int M, int N, int K, int ldc, cudaStream_t stream, __nv_bfloat16* scratch) {
    if (!scratch || M < 1 || M > 4 || (K & 31) != 0) return false;
    nc_q8w_linear_fast_impl<__nv_bfloat16>(A, W, C, M, N, K, ldc, stream, scratch);
    return true;
}

}  // namespace strata::nemochonk
