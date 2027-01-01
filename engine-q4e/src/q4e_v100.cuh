// q4e_v100.cuh: Volta (sm_70, Tesla V100) Tensor Core prompt-reading kernels for engine-q4e.
//
// Replaces the P100 HFMA2 vector MAC loops in q4e_pf.cuh / q4e_g3.cuh with Volta hardware Tensor Cores:
//   - k_gemm_mma: fused on-the-fly weight dequantization (Q8_0, Q4_K, Q5_K, Q6_K, Q6_KX, IQ3_S, IQ4_XS) into
//     bank-conflict-free FP16 shared tiles, multiplied via HMMA.884 (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32)
//     with exact FP32 accumulation on every MAC, feeding q4e's existing fused epilogues (Dense8, HcUp, MoeGU, MoeDown).
//   - k_pf_idx_score_tc: Volta WMMA 16x16x16 Tensor Core QSA indexer scoring (FP16 hi+lo split of q against FP16 Kpool
//     for full FP32 accuracy, including optional k_sel_bound group maxima).
//
// Controlled at runtime by Q4E_V100_TC (default 1; set Q4E_V100_TC=0 to fall back to k_gemm3/k_gemm for A/B benchmarking
// and logit comparison, or Q4E_V100_TC=2 for GEMMs only without TC indexer scoring).
#pragma once
#if Q4E_V100
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace q4e {
namespace pf {

// Q4E_V100_TC: 1 (default) = HMMA.884 GEMMs + WMMA QSA indexer, 0 = off (P100 k_gemm3/k_gemm fallback),
// 2 = HMMA.884 GEMMs only, 4 = WMMA QSA indexer only.
inline int v100_tc_mode() {
    static const int v = [] {
        const char* e = std::getenv("Q4E_V100_TC");
        const int x = (e && *e) ? std::atoi(e) : 1;
        const bool gemm = (x & 1) || (x & 2);
        const bool idx = (x & 1) || (x & 4);
        std::fprintf(stderr, "q4e-v100: sm_70 Tensor Cores: HMMA.884 GEMMs %s, WMMA indexer %s (Q4E_V100_TC=%d)\n",
                     gemm ? "on" : "off", idx ? "on" : "off", x);
        return x;
    }();
    return v;
}
inline bool v100_gemm_on() { const int m = v100_tc_mode(); return (m & 1) || (m & 2); }
inline bool v100_idx_on() { const int m = v100_tc_mode(); return (m & 1) || (m & 4); }

// Volta HMMA.884: d (each quad-pair's 8x8 f32 tile) += a (8x4 row-major f16) * b (4x8 col-major f16)
__device__ __forceinline__ void v100_mma_884(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

// Fused dequant + HMMA.884 Tensor Core GEMM for any q4e problem struct P (Dense8, HcUp, MoeGU<TY>, MoeDown<TY>).
// Shared memory layout during K-loop:
//   sw[BM][72] halves (9 uint4/row) and sx[BT][72] halves (9 uint4/row).
//   Row stride 72 halves = 144 bytes = 36 banks (+4 banks/row):
//     - weight stores use (lr, h) = ((u & 7) | ((u >> 4) << 3), (u >> 3) & 1): 8 consecutive rows per quarter-warp -> 0 conflicts
//     - activation stores write 8 contiguous uint4s per row -> 0 conflicts
//     - HMMA.884 LDS.128 loads: A broadcasts across q&1, B XOR-swizzles by sw4=(q&1)<<2 -> 0 conflicts
// Epilogue reuses the same shared memory as float so[EP_BT][BM + 4] (1 pass for BT <= 64, 2 passes for BT == 128),
// so total static SMEM stays <= 36 KB (no dynamic SMEM attribute needed) and every thread feeds RL=8 rows directly
// into P::epi(c, tl0, lr0, s) unmodified.
template <class P, int BM, int BT, int NT>
__global__ void __launch_bounds__(NT) k_gemm_mma(const P p) {
    constexpr int LD = KS + 8;            // 72 halves = 9 uint4 per row
    constexpr int LD4 = LD / 8;           // 9
    constexpr int NW = NT / 32;
    constexpr int WR = BM / 32;           // warps along M (32 rows per warp)
    constexpr int WT = NW / WR;           // warps along T
    constexpr int TT = (BT / WT) / 16;    // 8-token tiles per quad-pair col-half (each warp covers 16 * TT tokens)
    constexpr int UPT = (2 * BM) / NT;    // 32-weight units decoded per thread per k-step
    constexpr int XPT = (BT * 8) / NT;    // activation uint4s loaded per thread per k-step
    constexpr int PASSES = (BT > 64) ? 2 : 1;
    constexpr int EP_BT = BT / PASSES;
    constexpr int SLD = BM + 4;           // epilogue row stride in floats (multiple of 4 for float4 loads)
    constexpr int RL = 8;
    constexpr int RG = BM / RL;
    constexpr int EP_TL = EP_BT / (NT / RG);

    static_assert(KS == 64 && BM % 32 == 0 && BT % 16 == 0 && NT % 32 == 0, "k_gemm_mma: tile alignment");
    static_assert(WR * WT == NW && (BT / WT) == 16 * TT && TT >= 1, "k_gemm_mma: warp layout");
    static_assert((2 * BM) % NT == 0 && (BT * 8) % NT == 0, "k_gemm_mma: load distribution");
    static_assert(PASSES == 1 || WT == 2, "k_gemm_mma: 2-pass epilogue expects WT == 2");
    static_assert(NT % RG == 0 && EP_BT % (NT / RG) == 0 && EP_TL >= 1, "k_gemm_mma: epilogue layout");

    constexpr size_t SM_K = sizeof(__half) * (size_t) (BM + BT) * LD;
    constexpr size_t SM_E = sizeof(float) * (size_t) EP_BT * SLD;
    constexpr size_t SM_U = (SM_K > SM_E ? SM_K : SM_E);
    static_assert(SM_U <= 48 * 1024, "k_gemm_mma: static shared memory past 48 KB");

    __shared__ __align__(16) uint4 smem[(SM_U + 15) / 16];
    uint4* const sw4 = smem;
    uint4* const sx4 = smem + BM * LD4;
    __half* const sw = reinterpret_cast<__half*>(sw4);
    __half* const sx = reinterpret_cast<__half*>(sx4);

    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rg = warp % WR, tg = warp / WR;
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int sw4_tok = (q & 1) << 2;
    const int wtok0 = tg * 16 * TT;

    const __half* const arow = sw + (rg * 32 + (q >> 1) * 16 + rl) * LD;
    const __half* const bcol = sx + (wtok0 + (q & 1) * 8 * TT + (rl ^ sw4_tok)) * LD;

    const uint4* xp[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) xp[j] = p.xrow(c, (tid + j * NT) >> 3);

    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            const int lr = (u & 7) | ((u >> 4) << 3);
            const int h = (u >> 3) & 1;
            p.wload(c, lr, h, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            xv[j] = xp[j] ? __ldg(xp[j] + (k0 >> 3) + (v & 7)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc[2][TT][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.f;

    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        // Decode weights in registers before the barrier (hides ALU latency behind prior MMA/barrier)
        uint4 dec[UPT][4];
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            const int h = (u >> 3) & 1;
            p.wdec(c, raw[j], k0, h, dec[j]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            const int lr = (u & 7) | ((u >> 4) << 3);
            const int h = (u >> 3) & 1;
            uint4* dst = sw4 + lr * LD4;
            dst[2 * h] = dec[j][0];
            dst[2 * h + 1] = dec[j][1];
            dst[4 + 2 * h] = dec[j][2];
            dst[5 + 2 * h] = dec[j][3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx4[(v >> 3) * LD4 + (v & 7)] = xv[j];
        }
        // Issue next k-step global loads before the barrier so they overlap with HMMA.884 math
        if (k0 + KS < p.K) fetch(k0 + KS);
        __syncthreads();

        // Warp-uniform skip for empty token warps (tail tiles / sparse MoE tiles)
        if (wtok0 < c.nt) {
#pragma unroll
            for (int k16 = 0; k16 < KS; k16 += 16) {
                uint4 a[2][2], b[TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        a[r][h] = *reinterpret_cast<const uint4*>(arow + r * 8 * LD + k16 + h * 8);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (wtok0 + 8 * t < c.nt) {
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            b[t][h] = *reinterpret_cast<const uint4*>(bcol + t * 8 * LD + k16 + h * 8);
                    }
                }
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint4& A = a[r][k4 >> 1];
                        const unsigned a0 = (k4 & 1) ? A.z : A.x;
                        const unsigned a1 = (k4 & 1) ? A.w : A.y;
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            if (wtok0 + 8 * t < c.nt) {
                                const uint4& B = b[t][k4 >> 1];
                                v100_mma_884(acc[r][t], a0, a1, (k4 & 1) ? B.z : B.x, (k4 & 1) ? B.w : B.y);
                            }
                        }
                    }
                }
            }
        }
    }

    // Epilogue: stage accumulators through shared memory -> read RL=8 contiguous rows per thread -> P::epi
    float* const so = reinterpret_cast<float*>(smem);
    const int r0_acc = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb_acc = lane & 2;
    const int ni = tid % RG, ti = tid / RG;

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass * EP_BT >= c.nt) break;
        __syncthreads();
        if (PASSES == 1 || tg == pass) {
            const int row_base = rg * 32 + (q >> 1) * 16;
            const int tok_base = (PASSES == 1 ? wtok0 : 0) + (q & 1) * 8 * TT;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (wtok0 + 8 * t < c.nt) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int local_row = row_base + r * 8 + r0_acc + ((j >> 1) & 1) * 2;
                            const int local_tok = tok_base + t * 8 + ((cb_acc + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4_tok);
                            so[local_tok * SLD + local_row] = acc[r][t][j];
                        }
                    }
                }
            }
        }
        __syncthreads();
        float s[EP_TL][RL];
#pragma unroll
        for (int i = 0; i < EP_TL; ++i) {
            const float* src = so + (ti * EP_TL + i) * SLD + ni * RL;
            const float4 v0 = *reinterpret_cast<const float4*>(src);
            const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
            s[i][0] = v0.x; s[i][1] = v0.y; s[i][2] = v0.z; s[i][3] = v0.w;
            s[i][4] = v1.x; s[i][5] = v1.y; s[i][6] = v1.z; s[i][7] = v1.w;
        }
        p.epi(c, pass * EP_BT + ti * EP_TL, ni * RL, s);
    }
}

// ---------------------------------------------------------------- Volta WMMA QSA Indexer Scoring (k_pf_idx_score_tc)
// Scores 64 tokens x 64 pooled key blocks (4 heads x 128 dims) on Tensor Cores using FP16 hi+lo split of q against
// FP16 Kpool for full FP32 accuracy, then writes sc and optional k_sel_bound group maxima gm with the exact same
// layout and reduction order as k_pf_idx_score<4>.
__global__ void __launch_bounds__(256) k_pf_idx_score_tc(const float* __restrict__ iq, const __half* __restrict__ Kpool, int r0, int T,
                                                         float* __restrict__ sc, int scs, float* __restrict__ gm = nullptr, int gms = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int NB = 64, DK = 32, KLD = DK + 8, SLD = 16 + 4;   // 40 halves, 20 floats
    __shared__ __align__(16) __half qh[64][KLD];
    __shared__ __align__(16) __half ql[64][KLD];
    __shared__ __align__(16) __half kh[NB][KLD];
    __shared__ __align__(16) float st[8][16][SLD];
    __shared__ __align__(16) float tot[64][NB + 4];   // total SMEM: (5120*3 + 10240 + 17408) = 43,008 B <= 48 KB

    const int j0 = blockIdx.x * NB, t0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tn = min(64, T - t0);
    const int nvt = (r0 + t0 + tn) >> 2;
    if (j0 >= nvt) return;

    const int warp = tid >> 5, lane = tid & 31;
    const int rt = warp >> 1;   // token tile 0..3 (16 tokens each)

    for (int e = tid; e < 64 * NB; e += 256) tot[e >> 6][e & 63] = 0.f;
    __syncthreads();

    for (int h = 0; h < IDX_H; ++h) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.f);
        wmma::fill_fragment(acc[1], 0.f);

        for (int d0 = 0; d0 < IDX_D; d0 += DK) {
            __syncthreads();
            // Load 64 x 32 floats of iq -> split into FP16 hi + lo
            for (int e = tid; e < 64 * 8; e += 256) {
                const int row = e >> 3, c4 = e & 7;
                const int t = min(t0 + row, T - 1);
                const float4 v = *reinterpret_cast<const float4*>(iq + (size_t) t * IDX_H * IDX_D + h * IDX_D + d0 + 4 * c4);
                const __half h0 = __float2half_rn(v.x), h1 = __float2half_rn(v.y), h2 = __float2half_rn(v.z), h3 = __float2half_rn(v.w);
                const __half l0 = __float2half_rn(v.x - __half2float(h0)), l1 = __float2half_rn(v.y - __half2float(h1));
                const __half l2 = __float2half_rn(v.z - __half2float(h2)), l3 = __float2half_rn(v.w - __half2float(h3));
                qh[row][4 * c4] = h0; qh[row][4 * c4 + 1] = h1; qh[row][4 * c4 + 2] = h2; qh[row][4 * c4 + 3] = h3;
                ql[row][4 * c4] = l0; ql[row][4 * c4 + 1] = l1; ql[row][4 * c4 + 2] = l2; ql[row][4 * c4 + 3] = l3;
            }
            // Load 64 x 32 halves of Kpool (4 uint4 per row)
            for (int e = tid; e < NB * 4; e += 256) {
                const int row = e >> 2, c8 = e & 3;
                const int j = min(j0 + row, nvt - 1);
                *reinterpret_cast<uint4*>(&kh[row][8 * c8]) = __ldg(reinterpret_cast<const uint4*>(Kpool + (size_t) j * IDX_D + d0 + 8 * c8));
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fah, fal;
                wmma::load_matrix_sync(fah, &qh[rt * 16][ks * 16], KLD);
                wmma::load_matrix_sync(fal, &ql[rt * 16][ks * 16], KLD);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kt = (warp & 1) * 2 + kk;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &kh[kt * 16][ks * 16], KLD);
                    wmma::mma_sync(acc[kk], fah, fb, acc[kk]);
                    wmma::mma_sync(acc[kk], fal, fb, acc[kk]);
                }
            }
        }
        // Accumulate relu(acc) * rsqrt(128) into tot[64][64]
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int kt = (warp & 1) * 2 + kk;
            wmma::store_matrix_sync(&st[warp][0][0], acc[kk], SLD, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 16 * 16; e += 32) {
                const int r = e >> 4, c = e & 15;
                tot[rt * 16 + r][kt * 16 + c] += fmaxf(st[warp][r][c], 0.f) * 0.08838834764831845f;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Identical writeback and group-max reduction as k_pf_idx_score<4>
    const int tj = tid & 15, ti = tid >> 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ti + 16 * i;
        const int nv = (r0 + t + 1) >> 2;
        float gmax = -1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int jj = j0 + tj + 16 * j;
            if (t < T && jj < nv) {
                const float v = tot[ti + 16 * i][tj + 16 * j];
                sc[(size_t) t * scs + jj] = v;
                gmax = fmaxf(gmax, v);
            }
        }
        if (gm) {
            float v = gmax;
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            if (t < T && (tj & 3) == 0 && (j0 / 64) * 4 < gms) gm[(size_t) t * gms + (j0 / 64) * 4 + (tj >> 2)] = v;
        }
    }
#else
    (void) iq; (void) Kpool; (void) r0; (void) T; (void) sc; (void) scs; (void) gm; (void) gms;
#endif
}

// ---------------------------------------------------------------- V100 dispatchers (tuned for 80 SMs)
inline bool dense8_v100(const Dense8& p, int splits, cudaStream_t st) {
    if (!v100_gemm_on()) return false;
    const int cdiv_m128 = (p.M + 127) / 128, cdiv_t128 = (p.T + 127) / 128;
    const int cdiv_t64 = (p.T + 63) / 64;
    if (p.M >= 128 && p.T >= 128 && cdiv_m128 * cdiv_t128 * splits >= 80) {
        k_gemm_mma<Dense8, 128, 128, 256><<<dim3(cdiv_m128, cdiv_t128, splits), 256, 0, st>>>(p);
    } else if (p.M >= 128 && cdiv_m128 * cdiv_t64 * splits >= 40) {
        k_gemm_mma<Dense8, 128, 64, 256><<<dim3(cdiv_m128, cdiv_t64, splits), 256, 0, st>>>(p);
    } else {
        k_gemm_mma<Dense8, 64, 64, 128><<<dim3((p.M + 63) / 64, cdiv_t64, splits), 128, 0, st>>>(p);
    }
    return true;
}

inline bool hcup_v100(const HcUp& p, cudaStream_t st) {
    if (!v100_gemm_on()) return false;
    if (p.T >= 128) k_gemm_mma<HcUp, 128, 64, 256><<<dim3(D / 128, (p.T + 63) / 64), 256, 0, st>>>(p);
    else k_gemm_mma<HcUp, 64, 64, 128><<<dim3(D / 64, (p.T + 63) / 64), 128, 0, st>>>(p);
    return true;
}

template <int TY>
inline bool moe_gu_v100(const MoeGU<TY>& p, int maxt, int mbt, cudaStream_t st) {
    if (!v100_gemm_on()) return false;
    if (mbt == 64) {
        k_gemm_mma<MoeGU<TY>, 64, 64, 128><<<dim3(maxt, 2 * FFH / 64), 128, 0, st>>>(p);
        return true;
    }
    if (mbt == 32) {
        k_gemm_mma<MoeGU<TY>, 128, 32, 128><<<dim3(maxt, FFH / 64), 128, 0, st>>>(p);
        return true;
    }
    return false;
}

template <int TY>
inline bool moe_down_v100(const MoeDown<TY>& p, int maxt, int mbt, cudaStream_t st) {
    if (!v100_gemm_on()) return false;
    if (mbt == 64) {
        k_gemm_mma<MoeDown<TY>, 64, 64, 128><<<dim3(maxt, N / 64), 128, 0, st>>>(p);
        return true;
    }
    if (mbt == 32) {
        k_gemm_mma<MoeDown<TY>, 128, 32, 128><<<dim3(maxt, N / 128), 128, 0, st>>>(p);
        return true;
    }
    return false;
}

}  // namespace pf
}  // namespace q4e
#endif  // Q4E_V100
