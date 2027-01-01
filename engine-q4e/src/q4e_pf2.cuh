// q4e_pf2.cuh (1 Jan 2027): the read's kernels in shapes that keep both cards busy: the same sums in the same order as the kernels of
// q4e_pf.cuh they stand for, so the same bits. What changed is who makes them: denser blocks, finer tiles, each input read once.
#pragma once
#include "q4e_pf.cuh"

namespace q4e {
namespace pf {

// k_pf_gdn_core4's recurrence with Q quarters (32 columns each) of a head in one block: 16 heads x 4 / Q blocks of 128 Q threads.
// Q 1 is k_pf_gdn_core4: its 64 blocks sit on every SM for the whole recurrence (one chain of dependent sums, the SM mostly idle), and a
// block of the 128 x 128 products (all of an SM's registers) cannot start beside one, so the main stream stood still for two thirds of
// every recurrence. With Q 4 it takes 16 SMs, full, and the products go on over the other 40
template <int Q>
__global__ void __launch_bounds__(128 * Q) k_pf_gdn_coreq(float* __restrict__ S, const float* __restrict__ cy, const float2* __restrict__ gb,
                                                          float* __restrict__ o, int T) {
    constexpr int TB = 16, KP = 4 * 36, NB = 4 / Q, NT = 128 * Q;
    __shared__ __align__(16) float ks[TB][KP], qs[TB][KP];
    __shared__ float vs[TB][32 * Q];
    __shared__ float2 gs[TB];
    const int h = blockIdx.x / NB, kh = h & 7, tid = threadIdx.x, wq = tid >> 7, tl = tid & 127, q0 = (blockIdx.x % NB) * Q;
    const int jl = tl >> 2, r = tl & 3, jb = wq * 32 + jl, j = q0 * 32 + jb;
    float st[32];
    float* Sh = S + (size_t) h * 128 * 128 + (size_t) 32 * r * 128 + j;
#pragma unroll
    for (int m = 0; m < 32; ++m) st[m] = Sh[m * 128];
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int nt = min(TB, T - t0);
        __syncthreads();
        for (int e = tid; e < nt * 64; e += NT) {   // k (c < 32) and q (c >= 32), a float4 each
            const int tt = e >> 6, c = e & 63, i4 = c & 31;
            const float* src = cy + (size_t) (t0 + tt) * 4096 + (c < 32 ? 1024 : 0) + kh * 128 + 4 * i4;
            float* dst = (c < 32 ? ks[tt] : qs[tt]) + (i4 >> 3) * 36 + 4 * (i4 & 7);
            *(float4*) dst = __ldg((const float4*) src);
        }
        for (int e = tid; e < nt * 32 * Q; e += NT) {
            const int tt = e / (32 * Q), c = e % (32 * Q);
            vs[tt][c] = __ldg(cy + (size_t) (t0 + tt) * 4096 + 2048 + h * 128 + q0 * 32 + c);
        }
        if (tid < nt) gs[tid] = gb[(t0 + tid) * 16 + h];
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            const float2 g = gs[tt];
            const float* kr = ks[tt] + 36 * r;
            const float* qr = qs[tt] + 36 * r;
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
            float4 kk[8];   // the token's k rows, kept for the update
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) kk[m4] = *(const float4*) (kr + 4 * m4);
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) {
                const float4 k4 = kk[m4];
                st[4 * m4] *= g.x;
                st[4 * m4 + 1] *= g.x;
                st[4 * m4 + 2] *= g.x;
                st[4 * m4 + 3] *= g.x;
                p0 += st[4 * m4] * k4.x;
                p1 += st[4 * m4 + 1] * k4.y;
                p2 += st[4 * m4 + 2] * k4.z;
                p3 += st[4 * m4 + 3] * k4.w;
            }
            float sk = (p0 + p1) + (p2 + p3);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            const float dlt = (vs[tt][jb] - sk) * g.y;
            p0 = p1 = p2 = p3 = 0.f;
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) {
                const float4 k4 = kk[m4], qv = *(const float4*) (qr + 4 * m4);
                st[4 * m4] += k4.x * dlt;
                st[4 * m4 + 1] += k4.y * dlt;
                st[4 * m4 + 2] += k4.z * dlt;
                st[4 * m4 + 3] += k4.w * dlt;
                p0 += st[4 * m4] * qv.x;
                p1 += st[4 * m4 + 1] * qv.y;
                p2 += st[4 * m4 + 2] * qv.z;
                p3 += st[4 * m4 + 3] * qv.w;
            }
            float sq = (p0 + p1) + (p2 + p3);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (r == 0) o[(size_t) (t0 + tt) * 2048 + h * 128 + j] = sq * 0.08838834764831845f;
        }
    }
#pragma unroll
    for (int m = 0; m < 32; ++m) Sh[m * 128] = st[m];
}

// k_pf_gdn_conv with every input read once: a block takes a head's 128 channels over CB tokens in a row, the last three inputs stay in
// registers (k_pf_gdn_conv reads each token's four). The norm's sums are block_sum's: a warp's five steps, then (p0 + p2) + (p1 + p3)
template <int CB>
__global__ void __launch_bounds__(128) k_pf_gdn_convs(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ st,
                                                      float* __restrict__ y, float eps, int T) {
    const int t0 = blockIdx.y * CB, nt = min(CB, T - t0), c = blockIdx.x * 128 + threadIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    __shared__ float part[CB][4];
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    auto xin = [&](int tt) { return tt >= 0 ? x[(size_t) tt * ldx + c] : st[3 * c + 3 + tt]; };
    float a = xin(t0 - 3), b = xin(t0 - 2), d = xin(t0 - 1), o[CB];
#pragma unroll
    for (int i = 0; i < CB; ++i) {
        const float v = i < nt ? x[(size_t) (t0 + i) * ldx + c] : 0.f;
        o[i] = silu(fmaf(w3, v, fmaf(w2, d, fmaf(w1, b, __fmul_rn(w0, a)))));   // the order of k_pf_gdn_conv's code
        a = b, b = d, d = v;
    }
    if (blockIdx.x < 16) {
        float s[CB];
#pragma unroll
        for (int i = 0; i < CB; ++i) s[i] = __fmul_rn(o[i], o[i]);   // (never one FMA with the first step of the sum, as there)
#pragma unroll
        for (int q = 16; q; q >>= 1)
#pragma unroll
            for (int i = 0; i < CB; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], q);
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < CB; ++i) part[i][wp] = s[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < CB; ++i) {
            const float4 p = *(const float4*) part[i];
            o[i] = o[i] * rsqrtf(((p.x + p.z) + (p.y + p.w)) + eps);
        }
    }
#pragma unroll
    for (int i = 0; i < CB; ++i)
        if (i < nt) y[(size_t) (t0 + i) * 4096 + c] = o[i];
}

// k_pf_sgemm (Y[t][r] = W[r] . X[t] in f32, a sum one chain over the columns) in tiles of SR RG rows x ST TG tokens on RG TG threads, SR x ST
// sums a thread: the same bits in every shape. k_pf_sgemm's 64 x 64 on 256 threads leaves most SMs idle where a product has few of them
// (the router over a card's own rows, short pieces). The next columns are loaded while these are used. Rows [0, M), tokens [0, T)
template <class TW, int RG, int TG, int SR = 4, int ST = 4>
__global__ void __launch_bounds__(RG * TG) k_pf_sgt(const TW* __restrict__ W, int M, int K, const float* __restrict__ X, int ldx, int T,
                                                    float* __restrict__ Y, int ldy) {
    constexpr int NT = RG * TG, BM = SR * RG, BT = ST * TG, KS = 16, L = (BM + BT) * 4 / NT;   // L: 4-value loads a thread a step
    static_assert((BM + BT) * 4 % NT == 0, "k_pf_sgt: whole loads a thread");
    __shared__ float ws[KS][BM + 1], xs[KS][BT + 1];   // (+ 1: the four columns of a load land in four banks)
    const int r0 = blockIdx.x * BM, t0 = blockIdx.y * BT, tid = threadIdx.x, tr = tid % RG, tt = tid / RG;
    float4 nx[L];
    float acc[ST][SR] = {};
    auto load = [&](int k0) {   // entry e: row e / 4 of the tile's rows, then its tokens; columns 4 (e % 4) .. + 3 of the step
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const int e = tid + NT * l, row = e >> 2, c = 4 * (e & 3);
            if (row < BM) {
                const TW* wp = W + (size_t) min(r0 + row, M - 1) * K + k0 + c;
                if constexpr (sizeof(TW) == 2) {
                    const uint2 b = __ldg((const uint2*) wp);
                    nx[l] = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u));
                } else nx[l] = __ldg((const float4*) wp);
            } else nx[l] = __ldg((const float4*) (X + (size_t) min(t0 + row - BM, T - 1) * ldx + k0 + c));
        }
    };
    load(0);
    for (int k0 = 0; k0 < K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const int e = tid + NT * l, row = e >> 2, c = 4 * (e & 3);
            float* p = row < BM ? &ws[c][row] : &xs[c][row - BM];
            const int s = row < BM ? BM + 1 : BT + 1;
            p[0] = nx[l].x, p[s] = nx[l].y, p[2 * s] = nx[l].z, p[3 * s] = nx[l].w;
        }
        __syncthreads();
        if (k0 + KS < K) load(k0 + KS);
#pragma unroll
        for (int k = 0; k < KS; ++k) {
            float a[SR], b[ST];
#pragma unroll
            for (int j = 0; j < SR; ++j) a[j] = ws[k][tr + RG * j];
#pragma unroll
            for (int i = 0; i < ST; ++i) b[i] = xs[k][tt + TG * i];
#pragma unroll
            for (int i = 0; i < ST; ++i)
#pragma unroll
                for (int j = 0; j < SR; ++j) acc[i][j] += b[i] * a[j];
        }
    }
#pragma unroll
    for (int i = 0; i < ST; ++i) {
        const int t = t0 + tt + TG * i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < SR; ++j) {
            const int r = r0 + tr + RG * j;
            if (r < M) Y[(size_t) t * ldy + r] = acc[i][j];
        }
    }
}
// one row of k_pf_sgemm (the shared expert's gate, row 256 of the router): Y[t ldy] = w . X[t], a token a thread, the same chain
__global__ void k_pf_sgrow(const float* __restrict__ w, int K, const float* __restrict__ X, int ldx, int T, float* __restrict__ Y, int ldy) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* x = X + (size_t) t * ldx;
    float a = 0.f;
#pragma unroll 4
    for (int k = 0; k < K; k += 4) {
        const float4 wv = __ldg((const float4*) (w + k)), xv = *(const float4*) (x + k);
        a += xv.x * wv.x;
        a += xv.y * wv.y;
        a += xv.z * wv.z;
        a += xv.w * wv.w;
    }
    Y[(size_t) t * ldy] = a;
}

// ---------------------------------------------------------------- the mixer's first part in one kernel
// The exchange's sum (k_pf_add), the residual's new sum with the next mixer's norm and input (k_pf_cxn) and that mixer's four inject rows
// (k_pf_inject) for the rows a card has: the residual, which the memory's bandwidth bounds all three by, is read once. Blocks (stream s,
// token t) of 256; a thread has columns 4 tid .. + 3 and 1024 + 4 tid .. + 3 of the stream. a + b: the cards' parts [t][N]; li: the last
// mixer's gates (its inject rows LR ..), read here and written again by k_pf_lo2 from ip [t][row j][stream]. The squares' sums as
// block_sum adds them (a warp's five steps: here over the lanes' low bits, then the values of a thread; the pairs halve what is sent), the
// inject rows' chains over the steps of 128 columns as k_pf_inject's lanes
__global__ void __launch_bounds__(256) k_pf_cxi(const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ res,
                                                const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ w,
                                                const float* __restrict__ li, float* __restrict__ sqp, __half* __restrict__ xn,
                                                float* __restrict__ rs, float* __restrict__ ip, float eps) {
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) float ps[8][8];   // [256 columns c][their warp of 32]
    __shared__ float cs[8];
    __shared__ float dt[4][16][32];            // [inject row][step][lane]
    const float g = sigm(li[(size_t) t * (LR + HC) + LR + s]);
    float r[2][4], sq[2][4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        float4* rp = (float4*) (res + (size_t) t * D + s * N) + tid + 256 * u;
        const float4 rv = *rp, av = *((const float4*) (a + (size_t) t * N) + tid + 256 * u), bv = *((const float4*) (b + (size_t) t * N) + tid + 256 * u);
        const float f0 = av.x + bv.x, f1 = av.y + bv.y, f2 = av.z + bv.z, f3 = av.w + bv.w;
        r[u][0] = rv.x + f0 * 2.f * g, r[u][1] = rv.y + f1 * 2.f * g, r[u][2] = rv.z + f2 * 2.f * g, r[u][3] = rv.w + f3 * 2.f * g;
        *rp = make_float4(r[u][0], r[u][1], r[u][2], r[u][3]);
#pragma unroll
        for (int e = 0; e < 4; ++e) sq[u][e] = __fmul_rn(r[u][e], r[u][e]);
    }
    {   // column 4 tid + e of 1024 u: chunk (tid >> 6) + 4 u, its warp (tid >> 3) & 7, its lane 4 (tid & 7) + e
        const bool b2 = tid & 4, b1 = tid & 2, b0 = tid & 1;
        float k[4], m[2], v;
#pragma unroll
        for (int e = 0; e < 4; ++e) k[e] = __fadd_rn(b2 ? sq[1][e] : sq[0][e], __shfl_xor_sync(0xffffffffu, b2 ? sq[0][e] : sq[1][e], 4));
#pragma unroll
        for (int h = 0; h < 2; ++h) m[h] = __fadd_rn(b1 ? k[2 * h + 1] : k[2 * h], __shfl_xor_sync(0xffffffffu, b1 ? k[2 * h] : k[2 * h + 1], 2));
        v = __fadd_rn(b0 ? m[1] : m[0], __shfl_xor_sync(0xffffffffu, b0 ? m[0] : m[1], 1));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
        if ((tid & 3) == 0) ps[(tid >> 6) + (b2 ? 4 : 0)][(tid >> 3) & 7] = v;
    }
    __syncthreads();
    if (tid < 8) {
        const float4 p = *(const float4*) ps[tid], o = *(const float4*) (ps[tid] + 4);
        const float v = __fadd_rn(__fadd_rn(__fadd_rn(p.x, o.x), __fadd_rn(p.z, o.z)), __fadd_rn(__fadd_rn(p.y, o.y), __fadd_rn(p.w, o.w)));
        cs[tid] = v, sqp[(size_t) t * 32 + 8 * s + tid] = v;
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) sum += cs[c];
    const float rsq = rsqrtf(sum / N + eps);
    if (tid == 0) rs[(size_t) t * HC + s] = rsq;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int c = s * N + 4 * tid + 1024 * u;
        const float4 wv = __ldg((const float4*) (w + c));
        const float x0 = r[u][0] * rsq * wv.x, x1 = r[u][1] * rsq * wv.y, x2 = r[u][2] * rsq * wv.z, x3 = r[u][3] * rsq * wv.w;
        *(uint2*) (xn + (size_t) t * D + c) = make_uint2(h2u(__floats2half2_rn(x0, x1)), h2u(__floats2half2_rn(x2, x3)));
#pragma unroll
        for (int j = 0; j < 4; ++j) dt[j][warp + 8 * u][lane] = dot_s8x4((uint32_t) __ldg((const int*) (q + (size_t) (LR + j) * D + c)), x0, x1, x2, x3);
    }
    __syncthreads();
    if (warp < 4) {   // row j = warp: the steps' dots times their scales, in order
        const __half* dr = d + (size_t) (LR + warp) * (D >> 5) + s * (N >> 5) + (lane >> 3);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += __half2float(__ldg(dr + 4 * k)) * dt[warp][k][lane];
        acc = warp_sum(acc);
        if (lane == 0) ip[(size_t) t * 16 + 4 * warp + s] = acc;
    }
}
// k_pf_lo, and li's inject rows from k_pf_cxi's partials (the four streams' added in order, times 1 / HC, as k_pf_inject ends): blocks T of 256
__global__ void k_pf_lo2(const float* __restrict__ p, size_t pst, const float* __restrict__ ip, float* __restrict__ li, __half* __restrict__ lo) {
    const int t = blockIdx.x, r = threadIdx.x;
    const size_t e = (size_t) t * LR + r;
    const float v = ((p[e] + p[pst + e]) + p[2 * pst + e]) + p[3 * pst + e];
    li[(size_t) t * (LR + HC) + r] = v;
    lo[e] = __float2half_rn(silu(v));
    if (r < 4) {
        const float4 i4 = *(const float4*) (ip + (size_t) t * 16 + 4 * r);
        li[(size_t) t * (LR + HC) + LR + r] = (((i4.x + i4.y) + i4.z) + i4.w) * (1.f / HC);
    }
}
// the shared expert's gate a token (the router's row NEXP) by itself: one block, T tokens
__global__ void k_pf_gate(const float* __restrict__ rlog, int ld, float* __restrict__ gate, int T) {
    for (int t = threadIdx.x; t < T; t += blockDim.x) gate[t] = rlog[(size_t) t * ld + ld - 1];
}

// ---------------------------------------------------------------- QSA's lists between the cards
// A token's list is QSA_TOP blocks of 4 positions, ascending, then the open block's 0 .. 3 positions (k_idx_sel): over the link go the
// blocks' numbers alone (2 KB a token instead of 8). Blocks T of 256 / 128; the token at row t of pl is at position r0 + t
__global__ void k_pf_sel_pack(const int* __restrict__ pl, int* __restrict__ pk) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < QSA_TOP; i += blockDim.x) pk[(size_t) t * QSA_TOP + i] = pl[(size_t) t * QSA_PL + 4 * i] >> 2;
}
__global__ void k_pf_sel_open(const int* __restrict__ pk, int r0, int* __restrict__ pl, int* __restrict__ pln) {
    const int t = blockIdx.x, r = r0 + t, nt = (r + 1) & 3;
    int* out = pl + (size_t) t * QSA_PL;
    for (int i = threadIdx.x; i < QSA_TOP; i += blockDim.x) {
        const int b = 4 * pk[(size_t) t * QSA_TOP + i];
        *((int4*) out + i) = make_int4(b, b + 1, b + 2, b + 3);
    }
    if (threadIdx.x < nt) out[4 * QSA_TOP + threadIdx.x] = r - nt + 1 + threadIdx.x;
    if (threadIdx.x == 0) pln[t] = 4 * QSA_TOP + nt;
}

// ---------------------------------------------------------------- a short piece at depth: only the blocks the cards do not hold
// The read's attention takes K and V from a staging of every position before it: a long chunk hides that copy, a short one waits for it
// (10 layers x 1 KB a position a card). Here: the blocks the lists of T tokens hold, as bits (blocks T of 256) ...
__global__ void k_pf_cover4(const int* __restrict__ pl, const int* __restrict__ pln, int plstride, unsigned* __restrict__ bits) {
    const int t = blockIdx.x;
    const int* p = pl + (size_t) t * plstride;
    auto set = [&](int b) {
        const unsigned m = 1u << (b & 31);
        if (!(((volatile unsigned*) bits)[b >> 5] & m)) atomicOr(bits + (b >> 5), m);
    };
    for (int i = threadIdx.x; i < QSA_TOP; i += blockDim.x) set(p[4 * i] >> 2);
    if (threadIdx.x == 0 && pln[t] > 4 * QSA_TOP) set(p[4 * QSA_TOP] >> 2);
}
// ... then for each of them among blocks [0, nb): its slot in the card's cache (bt), or -1 - its place in list, the ones only host memory
// holds (cnt[0] of them, k_seg_gather's order). One block of 1024 threads, a word of bits a thread and round
__global__ void __launch_bounds__(1024) k_pf_miss(const unsigned* __restrict__ need, int nb, const int* __restrict__ bt, int* __restrict__ rt,
                                                  int* __restrict__ list, int* __restrict__ cnt) {
    __shared__ int ws[33];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (nb + 31) >> 5;
    int base = 0;
    for (int w0 = 0; w0 < nw; w0 += 1024) {
        const int w = w0 + tid;
        unsigned mb = 0;
        for (unsigned m = w < nw ? need[w] : 0u; m; m &= m - 1u) {
            const int j = __ffs(m) - 1, sl = bt[w * 32 + j];
            if (sl >= 0) rt[w * 32 + j] = sl;
            else mb |= 1u << j;
        }
        const int c = __popc(mb);
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        __syncthreads();
        if (lane == 31) ws[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int v = ws[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += y;
            }
            ws[lane] = v;
        }
        __syncthreads();
        int k = base + x - c + (warp ? ws[warp - 1] : 0);
        for (unsigned m = mb; m; m &= m - 1u, ++k) {
            const int j = w * 32 + __ffs(m) - 1;
            rt[j] = -1 - k;
            list[k] = j;
        }
        base += ws[31];
    }
    if (tid == 0) cnt[0] = base;
}

}  // namespace pf
}  // namespace q4e
