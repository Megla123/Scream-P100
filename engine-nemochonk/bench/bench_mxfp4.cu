#include "nc_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

using namespace strata::nemochonk;
void launch_h2(const __nv_bfloat16*, const GpuExpertGroup*, int, const int32_t*, const float*, __nv_bfloat16*, float*, int, int, float, cudaStream_t);
void launch_h2c(const __nv_bfloat16*, const GpuExpertGroup*, int, const int32_t*, const float*, __nv_bfloat16*, float*, int, int, float, int, cudaStream_t);

__device__ __forceinline__ float b2f(__nv_bfloat16 x){ uint16_t r; memcpy(&r,&x,2); return __uint_as_float((uint32_t)r<<16); }
__device__ __forceinline__ float2 b2f2(uint32_t p){ float2 r; r.x=__uint_as_float((p&0xFFFFu)<<16); r.y=__uint_as_float(p&0xFFFF0000u); return r; }
__device__ __forceinline__ uint16_t f2b(float x){ uint32_t i=__float_as_uint(x); return (uint16_t)((i+((i>>16)&1u)+0x7FFFu)>>16); }
__device__ __forceinline__ float e2m1x2(uint32_t nib){ uint32_t mag=(0xC8643210u>>((nib&7u)<<2))&0xFu; float v=__uint2float_rn(mag); return __uint_as_float(__float_as_uint(v)|((nib&8u)<<28)); }
__device__ __forceinline__ float e8m0(uint8_t e){ return e==0?0.0f:__uint_as_float((uint32_t)e<<23); }
__device__ __forceinline__ __nv_bfloat16 bff(float x){ uint16_t r=f2b(x); __nv_bfloat16 o; memcpy(&o,&r,2); return o; }
__device__ __forceinline__ float clamp_relu2(float x, float cs, float inv){ if(x<=0)return 0; float c=cs*tanhf(x*inv); c=b2f(__float2bfloat16(c)); return c>0?c*c:0; }

template<int NT>
__global__ __launch_bounds__(NT, 2)
void k_w1_fast(const __nv_bfloat16* __restrict__ latent_in,
               const GpuExpertGroup* __restrict__ groups,
               const int32_t* __restrict__ group_tok_ids,
               __nv_bfloat16* __restrict__ inter_out,
               int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int rows_per_block = NT / 8;
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * rows_per_block + sub_wid;
    if (row >= inter_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = latent_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
    extern __shared__ uint16_t sx[];
    __shared__ int32_t s_toks[8];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();
    for (int m = 0; m < cnt; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(latent_in + (int64_t)s_toks[m] * latent_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < latent_dim; j += NT) dst[(j >> 5) * pad + (j & 31)] = src[j];
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
    float acc[4] = {0,0,0,0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc = 0.5f * e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            float w0 = e2m1x2(p)      * sc;
            float w1 = e2m1x2(p>>4)   * sc;
            float w2 = e2m1x2(p>>8)   * sc;
            float w3 = e2m1x2(p>>12)  * sc;
            float w4 = e2m1x2(p>>16)  * sc;
            float w5 = e2m1x2(p>>20)  * sc;
            float w6 = e2m1x2(p>>24)  * sc;
            float w7 = e2m1x2(p>>28)  * sc;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3));
                float2 x0 = b2f2(xp[0]), x1 = b2f2(xp[1]), x2 = b2f2(xp[2]), x3 = b2f2(xp[3]);
                acc[m] = fmaf(w0,x0.x,fmaf(w1,x0.y,fmaf(w2,x1.x,fmaf(w3,x1.y,
                         fmaf(w4,x2.x,fmaf(w5,x2.y,fmaf(w6,x3.x,fmaf(w7,x3.y,acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0)
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] = bff(clamp_relu2(s, clamp_scale, inv_clamp));
    }
}

template<int NT>
__global__ __launch_bounds__(NT, 1)
void k_w2_fast(const __nv_bfloat16* __restrict__ inter_in,
               const GpuExpertGroup* __restrict__ groups,
               const int32_t* __restrict__ group_tok_ids,
               const float* __restrict__ group_weights,
               float* __restrict__ latent_accum,
               int latent_dim, int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int rows_per_block = NT / 32;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * rows_per_block + wid;
    if (row >= latent_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = inter_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
    extern __shared__ uint16_t sx[];
    __shared__ int32_t s_toks[8];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();
    for (int m = 0; m < cnt; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < inter_dim; j += NT) dst[(j >> 5) * pad + (j & 31)] = src[j];
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
    float acc[4] = {0,0,0,0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc = 0.5f * e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            float w0 = e2m1x2(p)      * sc;
            float w1 = e2m1x2(p>>4)   * sc;
            float w2 = e2m1x2(p>>8)   * sc;
            float w3 = e2m1x2(p>>12)  * sc;
            float w4 = e2m1x2(p>>16)  * sc;
            float w5 = e2m1x2(p>>20)  * sc;
            float w6 = e2m1x2(p>>24)  * sc;
            float w7 = e2m1x2(p>>28)  * sc;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3));
                float2 x0 = b2f2(xp[0]), x1 = b2f2(xp[1]), x2 = b2f2(xp[2]), x3 = b2f2(xp[3]);
                acc[m] = fmaf(w0,x0.x,fmaf(w1,x0.y,fmaf(w2,x1.x,fmaf(w3,x1.y,
                         fmaf(w4,x2.x,fmaf(w5,x2.y,fmaf(w6,x3.x,fmaf(w7,x3.y,acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) {
            int tok = s_toks[m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * group_weights[grp.tok_offset + m]);
        }
    }
}

__global__ void k_bw_test(const uint8_t* __restrict__ w, const uint4* __restrict__ dummy, float* out, size_t n_u4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = {0,0,0,0};
    for (; i < n_u4; i += stride) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(w) + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0xdeadbeef) out[0] = (float)acc.y;
}

void launch_fast(const __nv_bfloat16* lat, const GpuExpertGroup* d_groups, int n_groups,
                 const int32_t* d_tok, const float* d_wt, __nv_bfloat16* inter, float* accum,
                 int L, int I, float cs, cudaStream_t st) {
    int nb = I / 32; (void)nb;
    int w1_smem = 4 * (L/32) * 34 * sizeof(uint16_t);
    int w2_smem = 4 * (I/32) * 34 * sizeof(uint16_t);
    dim3 g1((I + 31) / 32, n_groups);
    k_w1_fast<256><<<g1, 256, w1_smem, st>>>(lat, d_groups, d_tok, inter, I, L, cs, 1.0f/cs);
    dim3 g2((L + 15) / 16, n_groups);
    k_w2_fast<512><<<g2, 512, w2_smem, st>>>(inter, d_groups, d_tok, d_wt, accum, L, I);
}

static float e8m0_host(uint8_t e){ uint32_t u=(uint32_t)e<<23; float f; memcpy(&f,&u,4); return f; }



// ---- half2 LUT variant ----
__device__ __forceinline__ __half e2m1_h(int nib) {
    return __float2half_rn(e2m1x2((uint32_t)nib));
}
template<int NT>
__global__ __launch_bounds__(NT, 2)
void k_w1_h2(const __nv_bfloat16* __restrict__ latent_in,
             const GpuExpertGroup* __restrict__ groups,
             const int32_t* __restrict__ group_tok_ids,
             __nv_bfloat16* __restrict__ inter_out,
             int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int rows_per_block = NT / 8;
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * rows_per_block + sub_wid;
    if (row >= inter_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = latent_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
    extern __shared__ uint16_t sx[];
    __shared__ uint32_t shut[256];
    __shared__ int32_t s_toks[8];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    for (int i = tid; i < 256; i += NT) {
        __half2 h = __halves2half2(e2m1_h(i & 15), e2m1_h(i >> 4));
        shut[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    __syncthreads();
    for (int m = 0; m < cnt; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(latent_in + (int64_t)s_toks[m] * latent_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < latent_dim; j += NT) {
            float f = __uint_as_float((uint32_t)src[j] << 16);
            dst[(j >> 5) * pad + (j & 31)] = __half_as_ushort(__float2half_rn(f));
        }
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
    float acc[4] = {0,0,0,0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float D = e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[4];
        ah[0] = __float2half2_rn(0.f); ah[1] = ah[0]; ah[2] = ah[0]; ah[3] = ah[0];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lane_byte = (p >> (k * 8)) & 0xFFu;
                uint32_t wbits = shut[lane_byte];
                __half2 w2 = *reinterpret_cast<__half2*>(&wbits);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m >= cnt) break;
                    uint32_t xbits = *reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3) + (k << 1));
                    __half2 x2 = *reinterpret_cast<__half2*>(&xbits);
                    ah[m] = __hfma2(w2, x2, ah[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= cnt) break;
            float2 f = __half22float2(ah[m]);
            acc[m] = fmaf(D, f.x + f.y, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0)
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] = bff(clamp_relu2(s, clamp_scale, inv_clamp));
    }
}

template<int NT>
__global__ __launch_bounds__(NT, 1)
void k_w2_h2(const __nv_bfloat16* __restrict__ inter_in,
             const GpuExpertGroup* __restrict__ groups,
             const int32_t* __restrict__ group_tok_ids,
             const float* __restrict__ group_weights,
             float* __restrict__ latent_accum,
             int latent_dim, int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int rows_per_block = NT / 32;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * rows_per_block + wid;
    if (row >= latent_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = inter_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
    extern __shared__ uint16_t sx[];
    __shared__ uint32_t shut[256];
    __shared__ int32_t s_toks[8];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    for (int i = tid; i < 256; i += NT) {
        __half2 h = __halves2half2(e2m1_h(i & 15), e2m1_h(i >> 4));
        shut[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    __syncthreads();
    for (int m = 0; m < cnt; ++m) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim);
        uint16_t* dst = sx + (size_t)m * x_stride;
        for (int j = tid; j < inter_dim; j += NT) {
            float f = __uint_as_float((uint32_t)src[j] << 16);
            dst[(j >> 5) * pad + (j & 31)] = __half_as_ushort(__float2half_rn(f));
        }
    }
    __syncthreads();
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
    float acc[4] = {0,0,0,0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float D = e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[4];
        ah[0] = __float2half2_rn(0.f); ah[1] = ah[0]; ah[2] = ah[0]; ah[3] = ah[0];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = ww[u];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lane_byte = (p >> (k * 8)) & 0xFFu;
                uint32_t wbits = shut[lane_byte];
                __half2 w2 = *reinterpret_cast<__half2*>(&wbits);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m >= cnt) break;
                    uint32_t xbits = *reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3) + (k << 1));
                    __half2 x2 = *reinterpret_cast<__half2*>(&xbits);
                    ah[m] = __hfma2(w2, x2, ah[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= cnt) break;
            float2 f = __half22float2(ah[m]);
            acc[m] = fmaf(D, f.x + f.y, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) {
            int tok = s_toks[m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * group_weights[grp.tok_offset + m]);
        }
    }
}

void launch_h2(const __nv_bfloat16* lat, const GpuExpertGroup* d_groups, int n_groups,
               const int32_t* d_tok, const float* d_wt, __nv_bfloat16* inter, float* accum,
               int L, int I, float cs, cudaStream_t st) {
    int w1_smem = 4 * (L/32) * 34 * sizeof(uint16_t);
    int w2_smem = 4 * (I/32) * 34 * sizeof(uint16_t);
    dim3 g1((I + 31) / 32, n_groups);
    k_w1_h2<256><<<g1, 256, w1_smem, st>>>(lat, d_groups, d_tok, inter, I, L, cs, 1.0f/cs);
    dim3 g2((L + 15) / 16, n_groups);
    k_w2_h2<512><<<g2, 512, w2_smem, st>>>(inter, d_groups, d_tok, d_wt, accum, L, I);
}

template<int NT, int CNT>
__global__ __launch_bounds__(NT, 2)
void k_w1_h2c(const __nv_bfloat16* __restrict__ latent_in,
              const GpuExpertGroup* __restrict__ groups,
              const int32_t* __restrict__ group_tok_ids,
              __nv_bfloat16* __restrict__ inter_out,
              int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int rows_per_block = NT / 8;
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * rows_per_block + sub_wid;
    if (row >= inter_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = latent_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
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
            dst[(j >> 5) * pad + (j & 31)] = __half_as_ushort(__float2half_rn(f));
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
        float D = e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) ah[m] = __float2half2_rn(0.f);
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
                    uint32_t xb = *reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3) + (k << 1));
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
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] = bff(clamp_relu2(v, clamp_scale, inv_clamp));
    }
}

template<int NT, int CNT>
__global__ __launch_bounds__(NT, 1)
void k_w2_h2c(const __nv_bfloat16* __restrict__ inter_in,
              const GpuExpertGroup* __restrict__ groups,
              const int32_t* __restrict__ group_tok_ids,
              const float* __restrict__ group_weights,
              float* __restrict__ latent_accum,
              int latent_dim, int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int rows_per_block = NT / 32;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * rows_per_block + wid;
    if (row >= latent_dim) return;
    const int tid = threadIdx.x;
    const int n_blocks = inter_dim >> 5;
    const int pad = 34;
    const int x_stride = n_blocks * pad;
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
            dst[(j >> 5) * pad + (j & 31)] = __half_as_ushort(__float2half_rn(f));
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
        float D = e8m0(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 ah[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) ah[m] = __float2half2_rn(0.f);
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
                    uint32_t xb = *reinterpret_cast<const uint32_t*>(sx + (size_t)m * x_stride + blk * pad + (u << 3) + (k << 1));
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
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], v * group_weights[grp.tok_offset + m]);
        }
    }
}

void launch_h2c(const __nv_bfloat16* lat, const GpuExpertGroup* d_groups, int n_groups,
                const int32_t* d_tok, const float* d_wt, __nv_bfloat16* inter, float* accum,
                int L, int I, float cs, int cnt, cudaStream_t st) {
    int w1_smem = cnt * (L/32) * 34 * sizeof(uint16_t);
    int w2_smem = cnt * (I/32) * 34 * sizeof(uint16_t);
    dim3 g1((I + 31) / 32, n_groups);
    if (cnt == 1) {
        k_w1_h2c<256,1><<<g1, 256, w1_smem, st>>>(lat, d_groups, d_tok, inter, I, L, cs, 1.0f/cs);
        dim3 g2((L + 15) / 16, n_groups);
        k_w2_h2c<512,1><<<g2, 512, w2_smem, st>>>(inter, d_groups, d_tok, d_wt, accum, L, I);
    } else if (cnt == 4) {
        k_w1_h2c<256,4><<<g1, 256, w1_smem, st>>>(lat, d_groups, d_tok, inter, I, L, cs, 1.0f/cs);
        dim3 g2((L + 15) / 16, n_groups);
        k_w2_h2c<512,4><<<g2, 512, w2_smem, st>>>(inter, d_groups, d_tok, d_wt, accum, L, I);
    }
}

int main(int argc, char** argv) {
    int ngroups = argc > 1 ? atoi(argv[1]) : 40;
    int cnt = argc > 2 ? atoi(argv[2]) : 1;
    int T = argc > 3 ? atoi(argv[3]) : 4;
    const int L = 768, I = 4096, E = 64;
    std::mt19937 rng(123);
    const size_t w1p = (size_t)I * (L/2), w1s = (size_t)I * (L/32);
    const size_t w2p = (size_t)L * (I/2), w2s = (size_t)L * (I/32);
    const size_t eb = w1p + w1s + w2p + w2s;
    std::vector<uint8_t> host((size_t)E * eb);
    for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t)(rng() & 0xFF);
    // tame scales: positions in each row scale arrays set ~120..126
    for (int e = 0; e < E; ++e) {
        uint8_t* b = host.data() + (size_t)e * eb;
        for (size_t i = 0; i < w1s; ++i) b[w1p + i] = (uint8_t)(120 + (rng() & 3));
        for (size_t i = 0; i < w2s; ++i) b[w1p + w1s + w2p + i] = (uint8_t)(120 + (rng() & 3));
    }
    std::vector<__nv_bfloat16> hlat((size_t)T * L);
    for (auto& v : hlat) v = __float2bfloat16((float)((int)(rng()%1000)-500) / 4000.0f);
    std::vector<GpuExpertGroup> hg((size_t)ngroups);
    std::vector<int32_t> htok((size_t)ngroups * cnt);
    std::vector<float> hwt((size_t)ngroups * cnt, 1.0f);
    for (int g = 0; g < ngroups; ++g) {
        hg[g].w1_packed = nullptr; // fill below with device ptrs
        hg[g].w1_scale = nullptr; hg[g].w2_packed = nullptr; hg[g].w2_scale = nullptr;
        hg[g].tok_offset = g * cnt; hg[g].count = cnt;
        for (int j = 0; j < cnt; ++j) htok[(size_t)g*cnt+j] = (g * 7 + j) % T;
    }
    uint8_t* dW = nullptr;
    cudaMalloc(&dW, host.size());
    cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice);
    for (int g = 0; g < ngroups; ++g) {
        uint8_t* b = dW + (size_t)(g % E) * eb;
        hg[g].w1_packed = b; hg[g].w1_scale = b + w1p;
        hg[g].w2_packed = b + w1p + w1s; hg[g].w2_scale = b + w1p + w1s + w2p;
    }
    GpuExpertGroup* dgrp; int32_t* dtok; float* dwt;
    cudaMalloc(&dgrp, hg.size()*sizeof(GpuExpertGroup));
    cudaMalloc(&dtok, htok.size()*4); cudaMalloc(&dwt, hwt.size()*4);
    cudaMemcpy(dgrp, hg.data(), hg.size()*sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, htok.data(), htok.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwt, hwt.data(), hwt.size()*4, cudaMemcpyHostToDevice);
    __nv_bfloat16 *dlat, *dinter; float* dacc;
    cudaMalloc(&dlat, hlat.size()*2); cudaMalloc(&dinter, (size_t)T * 10 * I * 2);
    // inter_scratch indexed by task offset up to T*K=40 or cnt*ngroups
    size_t max_tasks = (size_t)std::max(ngroups * cnt, T * 10) + 8;
    cudaMalloc(&dinter, max_tasks * I * 2);
    cudaMalloc(&dacc, (size_t)T * L * 4);
    cudaMemcpy(dlat, hlat.data(), hlat.size()*2, cudaMemcpyHostToDevice);
    cudaMemset(dacc, 0, (size_t)T*L*4);

    // reference old grouped
    std::vector<float> ref_acc((size_t)T*L), new_acc((size_t)T*L);
    auto bench = [&](const char* name, bool use_new){
        cudaMemset(dacc, 0, (size_t)T*L*4);
        cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
        for(int i=0;i<3;++i){
            if(use_new) launch_fast(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.0f,0);
            else nc_mxfp4_experts_gpu_grouped(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.0f,0);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        const int iters=20;
        for(int i=0;i<iters;++i){
            if(use_new) launch_fast(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.0f,0);
            else nc_mxfp4_experts_gpu_grouped(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.0f,0);
        }
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms,a,b);
        ms/=iters;
        double wbytes=(double)ngroups*eb;
        printf("%-10s ngroups=%d cnt=%d T=%d: %.3f ms  (%.1f GB/s effective weight)\n",name,ngroups,cnt,T,ms,wbytes/ms/1e6);
        cudaEventDestroy(a); cudaEventDestroy(b);
        std::vector<float> out((size_t)T*L);
        cudaMemcpy(out.data(), dacc, out.size()*4, cudaMemcpyDeviceToHost);
        return out;
    };
    ref_acc = bench("old", false);
    new_acc = bench("new", true);
    // h2 timing & parity
    std::vector<float> h2_acc((size_t)T*L);
    {
        cudaMemset(dacc, 0, (size_t)T*L*4);
        cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
        for(int i=0;i<3;++i) launch_h2(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.f,0);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for(int i=0;i<20;++i) launch_h2(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.f,0);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms,a,b); ms/=20;
        printf("h2         ngroups=%d cnt=%d T=%d: %.3f ms\n",ngroups,cnt,T,ms);
        cudaMemcpy(h2_acc.data(), dacc, h2_acc.size()*4, cudaMemcpyDeviceToHost);
        cudaEventDestroy(a); cudaEventDestroy(b);
        if (cnt == 1 || cnt == 4) {
            cudaMemset(dacc, 0, (size_t)T*L*4);
            cudaEventCreate(&a); cudaEventCreate(&b);
            for(int i=0;i<3;++i) launch_h2c(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.f,cnt,0);
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for(int i=0;i<20;++i) launch_h2c(dlat,dgrp,ngroups,dtok,dwt,dinter,dacc,L,I,16.f,cnt,0);
            cudaEventRecord(b); cudaEventSynchronize(b);
            cudaEventElapsedTime(&ms,a,b); ms/=20;
            printf("h2c        ngroups=%d cnt=%d T=%d: %.3f ms\n",ngroups,cnt,T,ms);
            cudaMemcpy(h2_acc.data(), dacc, h2_acc.size()*4, cudaMemcpyDeviceToHost);
            cudaEventDestroy(a); cudaEventDestroy(b);
            // try alternate block sizes for cnt==1
            if (cnt == 1) {
                auto time_pair = [&](const char* nm, auto w1fn, auto w2fn) {
                    cudaMemset(dacc, 0, (size_t)T*L*4);
                    cudaEvent_t e1,e2; cudaEventCreate(&e1); cudaEventCreate(&e2);
                    for(int i=0;i<3;++i){ w1fn(); w2fn(); }
                    cudaDeviceSynchronize();
                    cudaEventRecord(e1); for(int i=0;i<20;++i){ w1fn(); w2fn(); } cudaEventRecord(e2); cudaEventSynchronize(e2);
                    float tm; cudaEventElapsedTime(&tm,e1,e2); tm/=20;
                    printf("  %-10s ngroups=%d: %.3f ms\n", nm, ngroups, tm);
                    cudaEventDestroy(e1); cudaEventDestroy(e2);
                };
                int w1s=1*(L/32)*34*2, w2s=1*(I/32)*34*2;
                dim3 gg1((I+63)/64, ngroups), gg2((L+31)/32, ngroups);
                time_pair("w1=512", [&]{ k_w1_h2c<512,1><<<gg1,512,w1s,0>>>(dlat,dgrp,dtok,dinter,I,L,16.f,1.f/16.f); },
                                    [&]{ k_w2_h2c<512,1><<<gg2,512,w2s,0>>>(dinter,dgrp,dtok,dwt,dacc,L,I); });
                dim3 g2b((L+15)/16, ngroups);
                time_pair("w2=1024", [&]{ k_w1_h2c<512,1><<<gg1,512,w1s,0>>>(dlat,dgrp,dtok,dinter,I,L,16.f,1.f/16.f); },
                                     [&]{ k_w2_h2c<1024,1><<<g2b,1024,w2s,0>>>(dinter,dgrp,dtok,dwt,dacc,L,I); });
                dim3 g1b((I+15)/16, ngroups);
                time_pair("w1=128", [&]{ k_w1_h2c<128,1><<<g1b,128,w1s,0>>>(dlat,dgrp,dtok,dinter,I,L,16.f,1.f/16.f); },
                                    [&]{ k_w2_h2c<512,1><<<gg2,512,w2s,0>>>(dinter,dgrp,dtok,dwt,dacc,L,I); });
            }
        }
    }
    // w1 and w2 individually for new kernels (40 groups count1)
    {
        auto time_it=[&](auto fn, const char* nm){
            cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
            fn(); cudaDeviceSynchronize();
            cudaEventRecord(a); for(int i=0;i<20;++i) fn(); cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms,a,b); ms/=20;
            printf("  part %-8s %.3f ms\n", nm, ms); cudaEventDestroy(a); cudaEventDestroy(b);
        };
        int w1sm=4*(L/32)*34*2, w2sm=4*(I/32)*34*2;
        dim3 g1((I+31)/32, ngroups), g2((L+15)/16, ngroups);
        time_it([&]{ k_w1_fast<256><<<g1,256,w1sm,0>>>(dlat,dgrp,dtok,dinter,I,L,16.f,1.f/16.f); }, "w1");
        time_it([&]{ k_w2_fast<512><<<g2,512,w2sm,0>>>(dinter,dgrp,dtok,dwt,dacc,L,I); }, "w2");
        // pure read bandwidth over same number of bytes: ngroups*eb (approx, all weights)
        uint4* dummy=nullptr; float* dout=nullptr; cudaMalloc(&dout,4);
        size_t bytes=(size_t)ngroups*eb;
        time_it([&]{ k_bw_test<<<256,256,0,0>>>(dW,nullptr,dout,bytes/16); }, "pure_bw");
        cudaFree(dout);
    }
    double dot=0,na=0,nb=0,md=0;
    for(size_t i=0;i<ref_acc.size();++i){dot+=ref_acc[i]*new_acc[i];na+=ref_acc[i]*ref_acc[i];nb+=new_acc[i]*new_acc[i];md=fmax(md,fabs(ref_acc[i]-new_acc[i]));}
    printf("parity new cos=%.7f max_abs=%g\n", dot/std::sqrt(na*nb+1e-30), md);
    dot=na=nb=md=0;
    for(size_t i=0;i<ref_acc.size();++i){dot+=ref_acc[i]*h2_acc[i];na+=ref_acc[i]*ref_acc[i];nb+=h2_acc[i]*h2_acc[i];md=fmax(md,fabs(ref_acc[i]-h2_acc[i]));}
    printf("parity h2  cos=%.7f max_abs=%g\n", dot/std::sqrt(na*nb+1e-30), md);
    return 0;
}
