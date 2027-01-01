// q4e_long.cuh (28 Dec 2026, 404 Engine; Q4E_ON=lqsa): the attention of a long context (QSA: the 512 blocks of 4 positions with the best scores, and the tail) in three launches made for a P100, one
// chat, one tier, windows of 1 to 5 rows, contexts up to 64K. Stock (nvprof, 3 rows, 4K / 32K): k_w_attn_prep 8 beside k_idx_kpq 8, k_idx_score_p 11 / 21, k_idx_selq 25, k_sel_bound 3, k_sel_fin 3,
// then k_w_attn3p 51 / 54 us a layer. Here, the same bits, the same lists, the same parts:
//   k_l_score  every norm and turn of the layer (the attention's q and new K / V rows, the index's q and new keys) and the scores: a warp a tile of 32 keys, a key widened once for all heads and tokens
//   k_l_top    a token's 512 best: a histogram of 2,048 bins between the smallest and the largest score still open, again inside the bin the 512th falls into, until it is settled (mostly twice)
//   k_l_att    the parts of k_w_attn3c: an SM the same share of every token; two warps a tile score 16 positions each, two add up half of the values' columns each, the rows asked for ahead
#pragma once
#include "q4e_attn1.cuh"
#include "q4e_meet.cuh"
namespace q4e {
constexpr int LQ_T = 5, LQ_NB = 56, LQ_NV = 16384;   // rows a window, blocks, visible blocks at most

// ---- the 512 largest of a token's scores (ties: the lower block first), as k_idx_selq: positions ascending, the tail behind them. Blocks (T) of 1024; key 1024 i + thread is thread's i-th
constexpr int LT_BINS = 2048, LT_PER = LQ_NV / 1024;
__device__ __forceinline__ int lt_up(int v, int lane) {   // the sum of the lanes up to this one
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
}
struct LtShared {
    int hb[LT_BINS], cw[LT_PER][32], ws[32], bs, nd, fu;
    float wr[32][2];
};
#ifdef Q4E_STAMP
#define LT_ST(i) do { if (threadIdx.x < 640) Q4E_ST(i); } while (0)
#else
#define LT_ST(i) ((void) 0)
#endif
template <int PER>   // keys a thread
__device__ __forceinline__ void lt_body(LtShared& S, const float* st, int nv, int* out) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float s[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        s[i] = 0.f;   // (past the last block: a score of 0 behind all others, never taken)
        if (1024 * i + tid < nv) s[i] = st[1024 * i];
    }
    LT_ST(1);
    int it = 2; (void) it;
    int k[PER];   // a key's bin; -1 - what became of it: -1 out, -2 taken
#pragma unroll
    for (int i = 0; i < PER; ++i) k[i] = 0;
    int need = QSA_TOP, B = 0;
    bool ties = false;
#pragma unroll 1
    for (;;) {   // the open keys are those of bin B: the smallest and the largest of them
        float mx = -1.f, mn = INFINITY;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const bool o = k[i] == B;
            if (!o && k[i] >= 0) k[i] = k[i] > B ? -2 : -1;
            mx = o ? fmaxf(mx, s[i]) : mx, mn = o ? fminf(mn, s[i]) : mn;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o)), mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        if (lane == 0) S.wr[w][0] = mx, S.wr[w][1] = mn;
        __syncthreads();   // (the bins are 0 again too)
        mx = S.wr[lane][0], mn = S.wr[lane][1];
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o)), mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        ties = mx == mn;
        LT_ST(it); ++it;
        if (ties) break;
        const float f = (LT_BINS - 1) / (mx - mn);
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (k[i] >= 0) {
                k[i] = min(max((int) ((s[i] - mn) * f), 0), LT_BINS - 1);   // (never falls when s grows, and mx is in another bin than mn)
                atomicAdd(&S.hb[k[i]], 1);
            }
        __syncthreads();
        LT_ST(it); ++it;
        const int b1 = LT_BINS - 1 - 2 * tid, c1 = S.hb[b1], c0 = S.hb[b1 - 1], c = c1 + c0;   // (from the top)
        const int up = lt_up(c, lane);
        if (lane == 31) S.ws[w] = up;
        __syncthreads();
        const int all = lt_up(S.ws[lane], lane), before = (w ? __shfl_sync(0xffffffffu, all, w - 1) : 0) + up - c;
        if (before < need && before + c >= need) {
            const bool hi = before + c1 >= need;
            const int n = need - before - (hi ? 0 : c1);
            S.bs = hi ? b1 : b1 - 1, S.nd = n, S.fu = n == (hi ? c1 : c0);
        }
        __syncthreads();
        LT_ST(it); ++it;
        B = S.bs, need = S.nd;
        S.hb[b1] = 0, S.hb[b1 - 1] = 0;
        if (S.fu) {   // all of the bin
#pragma unroll
            for (int i = 0; i < PER; ++i) k[i] = k[i] >= B ? -2 : k[i] >= 0 ? -1 : k[i];
            break;
        }
    }
    LT_ST(17);
    // places in block order: of the equal ones first, if the line runs through them (its first `need` are taken), then of the taken
#pragma unroll 1
    for (int pass = ties ? 0 : 1; pass < 2; ++pass) {
        unsigned b[PER];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            b[i] = __ballot_sync(0xffffffffu, pass ? k[i] == -2 : k[i] >= 0);
            if (lane == 0) S.cw[i][w] = __popc(b[i]);
        }
        __syncthreads();
        if (w < PER) {   // (warp i: row i)
            const int v = S.cw[w][lane], up = lt_up(v, lane);
            S.cw[w][lane] = up - v;
            if (lane == 31) S.ws[w] = up;
        }
        __syncthreads();
        LT_ST(18);
        const int rows = PER == 1 ? 0 : lt_up(lane < PER ? S.ws[lane] : 0, lane);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int at = (i ? __shfl_sync(0xffffffffu, rows, i - 1) : 0) + S.cw[i][w] + __popc(b[i] & ((1u << lane) - 1u));
            if (b[i] >> lane & 1u) {
                if (pass) {
                    const int p = 4 * (1024 * i + tid);
                    *(int4*) (out + 4 * at) = make_int4(p, p + 1, p + 2, p + 3);
                } else k[i] = at < need ? -2 : -1;
            }
        }
    }
}
__global__ void __launch_bounds__(1024) k_l_top(const float* sc, int scs, const int* ppos, int* pl, int* pln) {
    __shared__ LtShared S;
    const int t = blockIdx.x, tid = threadIdx.x, r = ppos[0] + t, nv = (r + 1) >> 2;
    LT_ST(0);
    S.hb[tid] = 0, S.hb[tid + 1024] = 0;
    if (nv <= QSA_TOP) {
        if (tid == 0) pln[t] = 0;
        return;
    }
    const float* const st = sc + (size_t) t * scs + tid;
    int* const out = pl + (size_t) t * QSA_PL;
    const int ntail = (r + 1) & 3;
    if (tid < ntail) out[4 * QSA_TOP + tid] = r - ntail + 1 + tid;
    if (tid == 0) pln[t] = 4 * QSA_TOP + ntail;
    if (nv <= 1024) lt_body<1>(S, st, nv, out);   // (a body for each size: a thread's keys are in its registers, and none it does not have cost it anything)
    else if (nv <= 2048) lt_body<2>(S, st, nv, out);
    else if (nv <= 4096) lt_body<4>(S, st, nv, out);
    else if (nv <= 8192) lt_body<8>(S, st, nv, out);
    else lt_body<16>(S, st, nv, out);
    LT_ST(19);
    Q4E_ST_SYNC();
}

// ---- (1 Jan 2027, Q4E_ON=lidx) the same lists from a histogram that k_l_score<T, false> makes on the way, all of the card's blocks at once: LH_BINS bins a token over [1/8, 32), 256 an octave (the scores'
// own bits, so no bound of them is needed first; real ones: the 512th between 2.6 and 12, up to 28 keys in its bin). Here: the bin it falls into, the keys of that bin against each other, the places. Fewer
// than 512 keys counted, or more than LH_CAP in the line's bin: lt_body over all the scores. Blocks (T) of 1024
constexpr int LH_BINS = 2048, LH_S = 15, LH_OFF = 0x3E000000 >> LH_S, LH_CAP = 64;
__device__ __forceinline__ int lh_bin(float s) { return min((int) (__float_as_uint(s) >> LH_S) - LH_OFF, LH_BINS - 1); }   // (s >= 0; 0 and less: not counted)
struct LhShared {
    int ws[32], cw[LT_PER][32];
    unsigned bl[LT_PER][32];   // row i (keys 1024 i ..), warp w: its keys above the line
    uint2 cand[LH_CAP];
    int nc, bin, need, cnt;
};
template <int PER>
__device__ __forceinline__ bool lh_body(LhShared& S, const float* st, int nv, int2 c, int* out) {   // c: the thread's two bins (x: the lower one)
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    unsigned u[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        u[i] = 0u;   // (past the last block: below every line)
        if (1024 * i + tid < nv) u[i] = __float_as_uint(st[1024 * i]);
    }
    const int b1 = LH_BINS - 1 - 2 * tid, cc = c.x + c.y, up = lt_up(cc, lane);
    if (lane == 31) S.ws[w] = up;
    __syncthreads();
    const int all = lt_up(S.ws[lane], lane), before = (w ? __shfl_sync(0xffffffffu, all, w - 1) : 0) + up - cc, total = __shfl_sync(0xffffffffu, all, 31);
    if (total < QSA_TOP) return false;
    if (before < QSA_TOP && before + cc >= QSA_TOP) {   // one thread
        const bool hi = before + c.y >= QSA_TOP;
        S.bin = hi ? b1 : b1 - 1, S.need = QSA_TOP - before - (hi ? 0 : c.y), S.cnt = hi ? c.y : c.x;
    }
    __syncthreads();
    const int B = S.bin, need = S.need, m = S.cnt;   // of the m keys in bin B the first `need` are taken, and every key above it
    if (m > need && m > LH_CAP) return false;
    const unsigned lo = (unsigned) (B + LH_OFF) << LH_S, hi = B == LH_BINS - 1 ? 0xFFFFFFFFu : lo + (1u << LH_S);
    unsigned own = 0u;   // the thread's keys from bin B up, a bit each
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const bool g = u[i] >= lo;
        const unsigned b = __ballot_sync(0xffffffffu, g);
        if (g) own |= 1u << i;
        if (lane == 0) S.bl[i][w] = b;
    }
    if (m > need) {
#pragma unroll 1
        for (unsigned z = own; z; z &= z - 1u) {
            const int i = __ffs((int) z) - 1;
            unsigned v = u[0];
#pragma unroll
            for (int k = 1; k < PER; ++k) v = i == k ? u[k] : v;
            if (v < hi) S.cand[atomicAdd(&S.nc, 1)] = make_uint2(v, 1024u * i + tid);
        }
        __syncthreads();
        if (tid < m) {   // each against all: those behind the line lose their bit (of equal ones the lower block goes first)
            const uint2 a = S.cand[tid];
            int r = 0;
#pragma unroll 1
            for (int j = 0; j < m; ++j) {
                const uint2 b = S.cand[j];
                r += b.x > a.x || (b.x == a.x && b.y < a.y);
            }
            if (r >= need) atomicAnd(&S.bl[a.y >> 10][(a.y >> 5) & 31], ~(1u << (a.y & 31)));
        }
    }
    __syncthreads();
    if (w < PER) {   // the places before each warp's keys: warp i row i
        const int v = __popc(S.bl[w][lane]), s = lt_up(v, lane);
        S.cw[w][lane] = s - v;
        if (lane == 31) S.ws[w] = s;
    }
    __syncthreads();
    if (PER > 1 && w < PER) {
        const int rows = lt_up(lane < PER ? S.ws[lane] : 0, lane);
        if (w) S.cw[w][lane] += __shfl_sync(0xffffffffu, rows, w - 1);
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned z = own; z; z &= z - 1u) {
        const int i = __ffs((int) z) - 1;
        const unsigned b = S.bl[i][w];
        if (!(b >> lane & 1u)) continue;
        const int at = S.cw[i][w] + __popc(b & ((1u << lane) - 1u)), p = 4 * (1024 * i + tid);
        *(int4*) (out + 4 * at) = make_int4(p, p + 1, p + 2, p + 3);
    }
    return true;
}
#ifdef LH_COUNT
__device__ int g_lh_slow;   // (the microbenchmark: how often lt_body had to do it)
#endif
__global__ void __launch_bounds__(1024) k_l_pick(const float* sc, int scs, const int* ppos, int* hist, int* pl, int* pln) {
    __shared__ union {
        LhShared h;
        LtShared t;
    } S;
    const int t = blockIdx.x, tid = threadIdx.x, r = ppos[0] + t, nv = (r + 1) >> 2;
    int2* const hp = (int2*) (hist + (size_t) t * LH_BINS) + (LH_BINS / 2 - 1 - tid);   // (from the top)
    const int2 c = *hp;
    *hp = make_int2(0, 0);   // for the next window
    if (tid == 0) S.h.nc = 0;
    if (nv <= QSA_TOP) {
        if (tid == 0) pln[t] = 0;
        return;
    }
    const float* const st = sc + (size_t) t * scs + tid;
    int* const out = pl + (size_t) t * QSA_PL;
    const int ntail = (r + 1) & 3;
    if (tid < ntail) out[4 * QSA_TOP + tid] = r - ntail + 1 + tid;
    if (tid == 0) pln[t] = 4 * QSA_TOP + ntail;
    bool ok;
    if (nv <= 1024) ok = lh_body<1>(S.h, st, nv, c, out);
    else if (nv <= 2048) ok = lh_body<2>(S.h, st, nv, c, out);
    else if (nv <= 3072) ok = lh_body<3>(S.h, st, nv, c, out);
    else if (nv <= 4096) ok = lh_body<4>(S.h, st, nv, c, out);
    else if (nv <= 6144) ok = lh_body<6>(S.h, st, nv, c, out);
    else if (nv <= 8192) ok = lh_body<8>(S.h, st, nv, c, out);
    else if (nv <= 10240) ok = lh_body<10>(S.h, st, nv, c, out);
    else if (nv <= 12288) ok = lh_body<12>(S.h, st, nv, c, out);
    else ok = lh_body<16>(S.h, st, nv, c, out);
    if (ok) return;
#ifdef LH_COUNT
    if (tid == 0) atomicAdd(&g_lh_slow, 1);
#endif
    __syncthreads();
    S.t.hb[tid] = 0, S.t.hb[tid + 1024] = 0;   // (lt_body waits for all of them before it counts)
    if (nv <= 1024) lt_body<1>(S.t, st, nv, out);
    else if (nv <= 4096) lt_body<4>(S.t, st, nv, out);
    else lt_body<16>(S.t, st, nv, out);
}

// a lane's 4 values (columns lane + 32 i of a vector of 128): idx_prep_head's norm, weight and turn
__device__ __forceinline__ void lq_norm4(float (&v)[4], const float (&wn)[4], float2 r, float eps) {
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = __fmul_rn(v[i], v[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, s[i], o));
    const float n = rsqrtf(fmaf(__fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3])), 1.f / 128.f, eps));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], n), wn[i]);
    const float x = v[0], y = v[1];
    v[0] = fmaf(x, r.x, -__fmul_rn(r.y, y));
    v[1] = fmaf(r.y, x, __fmul_rn(y, r.x));
}

// ---- (1 Jan 2027, Q4E_ON=lidx) the index's projection, k_bbf16's sums: LP_R rows of N BF16 weights, a warp a row and a block an SM, a row's 4 KB in flight at once (k_bbf16 asks for a quarter at a
// time and stages x as often), x staged once. Blocks (LP_B) of LP_W warps
constexpr int LP_R = 640, LP_W = 12, LP_B = (LP_R + LP_W - 1) / LP_W;
template <int TT>
__global__ void __launch_bounds__(LP_W * 32, 1) k_l_proj(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, const int* __restrict__ ppos = nullptr,
                                                         const __half* __restrict__ Kraw = nullptr, __half* __restrict__ tail = nullptr) {
    constexpr int KP = N + N / 8, NT = LP_W * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    if (blockIdx.x == LP_B) {   // one block more: the raw keys of the open block of four positions, from host memory while the others work; k_l_score finds them on the card
        const int pos0 = ppos[0], m = threadIdx.x >> 4, p = (pos0 & ~3) + m;
        if (m < 3 && p < pos0) ((uint4*) tail)[threadIdx.x] = ((const uint4*) (Kraw + (size_t) p * 128))[threadIdx.x & 15];
        return;
    }
    __shared__ __align__(16) float xs[TT * KP];
    const int tid = threadIdx.x, lane = tid & 31, r = blockIdx.x * LP_W + (tid >> 5);
    const bool mine = r < LP_R;
    const uint2* const p = (const uint2*) (W + (size_t) min(r, LP_R - 1) * N) + lane;
    uint2 q[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int u = 0; u < 4; ++u) q[c][u] = p[128 * c + 32 * u];
    {
        float4 v[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j)
            if (tid + j * NT < NX) v[j] = ((const float4*) X)[tid + j * NT];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = v[j];
        }
    }
    __syncthreads();
    const float* const xb = xs + 4 * lane + 4 * (lane >> 3);
    float a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4 wv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            wv[u] = make_float4(__uint_as_float(q[c][u].x << 16), __uint_as_float(q[c][u].x & 0xFFFF0000u), __uint_as_float(q[c][u].y << 16), __uint_as_float(q[c][u].y & 0xFFFF0000u));
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float s = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float4 x0 = *(const float4*) (xb + t * KP + 576 * c + 144 * u);
                s = __fadd_rn(s, fmaf(wv[u].w, x0.w, fmaf(wv[u].z, x0.z, fmaf(wv[u].x, x0.x, __fmul_rn(wv[u].y, x0.y)))));
            }
            a[t] += s;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
    if (lane == 0 && mine)
#pragma unroll
        for (int t = 0; t < TT; ++t) Y[(size_t) t * LP_R + r] = a[t];
}

// ---- the layer's norms and the scores. iqk [t][640]: the index's projection (q 4 x 128, k 128); qkv [t][4608]: the attention's (its q are turned in place). Blocks (LQ_NB) of LS_W warps:
// warps 0 .. LS_S - 1 score 16 keys at a time (lanes 0 - 15 heads 0 and 1, 16 - 31 heads 2 and 3), warp LS_S makes the window's new keys, the last one the attention's q (or its K / V row)
constexpr int LS_S = 12, LS_W = LS_S + 2, LS_KR = 68, LS_QR = 132;   // scoring warps, warps, halves a staged row of 64 columns, floats a q
struct LongBuf {   // the layer's caches and norms
    const float *iqn, *ikn, *aqn, *akn;
    __half *Kraw, *Kpool, *K, *V;
};
// PREP false (1 Jan 2027, Q4E_ON=lidx): without the attention's q, K and V: the index's part alone, for the side stream of any window (two tiers too); rot null: the turns made here
// (idx_prep_head's own expression), so no launch before this one has to make them
__device__ __forceinline__ float2 lq_turn(const float2* rot, int row, int pos, int p, float base) {
    if (rot) return rot[row * 32 + p];
    const float th = (float) rot_pos(pos, p, rot_tab()) * powf(base, -(float) (2 * p) / 64.f);
    float sn, cs;
    sincosf(th, &sn, &cs);
    return make_float2(cs, sn);
}
// PREP 2 (1 Jan 2027, Q4E_ON=lline): the index's part and the attention's q, K and V (two tiers too: a position's block has its slot already), the turns made here: no stream beside the other
template <int TT, int PREP = 1>
__global__ void __launch_bounds__((LS_S + 1 + (PREP != 0)) * 32, 1) k_l_score(const float* iqk, float* qkv, LongBuf L, const float2* rot, const int* ppos, float eps, float* sc, int scs, float base = 0.f,
                                                                         int* hist = nullptr, const __half* tail = nullptr, KvTier kt = KvTier{}) {   // hist: k_l_pick's; tail: k_l_proj's raw keys
    constexpr int LS_W = LS_S + 1 + (PREP != 0);
    constexpr int NN = (TT + 3) / 4;   // new keys at most
    __shared__ __align__(16) float qs[TT * 4 * LS_QR];
    __shared__ __align__(16) __half ks[LS_S][16 * LS_KR];
    __shared__ __align__(16) __half nk[NN][128];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, b = blockIdx.x, pos0 = ppos[0], nold = pos0 >> 2, nvl = (pos0 + TT) >> 2;
    Q4E_ST(0);
    const bool score = w < LS_S;
    int unit = b + LQ_NB * w;   // 16 keys
    uint4 kr[2][4];
    auto ask = [&](int h) {   // half h of the unit's columns: 4 keys a load, 8 lanes a key
        const uint4* const p = (const uint4*) (L.Kpool + (size_t) unit * 16 * 128 + (lane >> 3) * 128 + 64 * h + 8 * (lane & 7));
#pragma unroll
        for (int u = 0; u < 4; ++u) kr[h][u] = p[64 * u];   // (4 keys of 256 bytes further)
    };
    bool go = score && 16 * unit < nvl;
    if (go) ask(0), ask(1);
    // the index's q: every block norms all of them
#pragma unroll 1
    for (int n = w; n < 4 * TT; n += LS_W) {
        const float* const p = iqk + (size_t) (n >> 2) * 640 + (n & 3) * 128 + lane;
        float v[4], wn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[32 * i], wn[i] = L.iqn[32 * i + lane];
        lq_norm4(v, wn, lq_turn(PREP == 1 ? rot : nullptr, (n >> 2) + 3, pos0 + (n >> 2), lane, base), eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) qs[n * LS_QR + 32 * i + lane] = v[i];
    }
    Q4E_ST(1);
    if (w == LS_S) {   // the blocks of positions that this window completes, and its raw keys
#pragma unroll 1
        for (int j = nold; j < nvl; ++j) {
            if ((j >> 4) % LQ_NB != b) continue;   // (1 Jan 2027: the block that scores it, alone: the raw keys lie in host memory, and 56 blocks asking for them took 90 us)
            float k4[4][4], v[4], wn[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int p = 4 * j + m;
                const bool mine = p >= pos0;
                const float* const pf = iqk + (size_t) (mine ? p - pos0 : 0) * 640 + 512 + lane;
                const __half* const ph = (tail ? tail + m * 128 : L.Kraw + (size_t) p * 128) + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) k4[m][i] = mine ? f16r(pf[32 * i]) : __half2float(ph[32 * i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (((k4[0][i] + k4[1][i]) + k4[2][i]) + k4[3][i]) * 0.25f, wn[i] = L.ikn[32 * i + lane];
            lq_norm4(v, wn, lq_turn(PREP == 1 ? rot : nullptr, 4 * j - pos0 + 3, 4 * j, lane, base), eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half a = __float2half_rn(v[i]);
                nk[j - nold][32 * i + lane] = a;
                L.Kpool[(size_t) j * 128 + 32 * i + lane] = a;
            }
        }
        if (b == 0)
#pragma unroll 1
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) L.Kraw[(size_t) (pos0 + t) * 128 + 32 * i + lane] = __float2half_rn(iqk[(size_t) t * 640 + 512 + 32 * i + lane]);
    }
    Q4E_ST(2);
    __syncthreads();
    Q4E_ST(3);
    if (score) {
        const int j16 = lane & 15, hg = lane >> 4;
        __half* const st = ks[w];
#pragma unroll 1
        while (go) {
            const int mine = unit;
            unit += LQ_NB * LS_S;
            const bool more = 16 * unit < nvl;
            float d[TT][2];
#pragma unroll
            for (int t = 0; t < TT; ++t) d[t][0] = d[t][1] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int row = 4 * u + (lane >> 3), j = mine * 16 + row;
                    uint4 v = kr[h][u];
                    if (j >= nold && j < nvl) v = *(const uint4*) (nk[j - nold] + 64 * h + 8 * (lane & 7));
                    uint2* const o = (uint2*) (st + row * LS_KR + 8 * (lane & 7));
                    o[0] = make_uint2(v.x, v.y), o[1] = make_uint2(v.z, v.w);
                }
                if (more) ask(h);
                __syncwarp();
#pragma unroll 1
                for (int c = 0; c < 16; c += 2) {   // (all loads of a step before its products: ptxas would do head after head, each waiting for its own load)
                    const uint2* const kp = (const uint2*) (st + j16 * LS_KR + 4 * c);
                    const uint2 r0 = kp[0], r1 = kp[1];
                    float4 q[2][TT][2];
                    float a[2][TT][2];
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int t = 0; t < TT; ++t)
#pragma unroll
                            for (int e = 0; e < 2; ++e) q[z][t][e] = *(const float4*) (qs + (t * 4 + 2 * hg + e) * LS_QR + 64 * h + 4 * (c + z));
                    const float4 kk[2] = {h4f(r0), h4f(r1)};
#pragma unroll
                    for (int y = 0; y < 4; ++y)   // the products in the stock's order: y, x, z, w
#pragma unroll
                        for (int z = 0; z < 2; ++z)
#pragma unroll
                            for (int t = 0; t < TT; ++t)
#pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    const float4 u = q[z][t][e];
                                    float& g = a[z][t][e];
                                    g = y == 0 ? __fmul_rn(u.y, kk[z].y) : y == 1 ? fmaf(u.x, kk[z].x, g) : y == 2 ? fmaf(u.z, kk[z].z, g) : fmaf(u.w, kk[z].w, g);
                                }
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int t = 0; t < TT; ++t)
#pragma unroll
                            for (int e = 0; e < 2; ++e) d[t][e] = __fadd_rn(d[t][e], a[z][t][e]);
                }
                __syncwarp();
            }
            const int j = mine * 16 + j16;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                constexpr float C = 0.08838834764831845f;
                const float lo = fmaf(fmaxf(d[t][1], 0.f), C, fmaf(fmaxf(d[t][0], 0.f), C, 0.f)), z = __shfl_xor_sync(0xffffffffu, lo, 16);
                if (hg && j < (pos0 + t + 1) >> 2) {
                    const float v = fmaf(fmaxf(d[t][1], 0.f), C, fmaf(fmaxf(d[t][0], 0.f), C, z));
                    sc[(size_t) t * scs + j] = v;
                    if constexpr (PREP != 1) {
                        const int hb = lh_bin(v);
                        if (hb > 0) atomicAdd(hist + t * LH_BINS + hb, 1);
                    }
                }
            }
            go = more;
            Q4E_ST(4);
        }
        Q4E_ST(5);
    } else if (PREP && w == LS_W - 1)
#pragma unroll 1
        for (int n = b; n < 9 * TT; n += LQ_NB) {   // k_w_attn_prep
            const int t = n / 9, h = n - 9 * t;
            float* const p = qkv + (size_t) t * 4608 + 512 * h + lane;
            const float* const pn = (h == 8 ? L.akn : L.aqn) + lane;
            float v[8], wn[8], x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = p[32 * i], wn[i] = pn[32 * i], x[i] = p[256 + 32 * i];   // (a head's: its gate, not needed)
            a1_norm(v, wn, lq_turn(PREP == 1 ? rot : nullptr, t + 3, pos0 + t, lane, base), eps);
            if (h < 8)
#pragma unroll
                for (int i = 0; i < 8; ++i) p[32 * i] = v[i];
            else {
                const int p0 = pos0 + t, r = PREP == 2 && kt.bt ? 4 * kt.bt[p0 >> 2] + (p0 & 3) : p0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const size_t o = (size_t) r * 256 + 32 * i + lane;
                    L.K[o] = __float2half_rn(v[i]), L.V[o] = __float2half_rn(x[i]);
                }
                if (PREP == 2 && kt.bt)   // (.. and host memory's)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const size_t o = (size_t) p0 * 256 + 32 * i + lane;
                        kt.Kh[o] = __float2half_rn(v[i]), kt.Vh[o] = __float2half_rn(x[i]);
                    }
            }
            Q4E_ST(6);
        }
    Q4E_ST_SYNC();
}

// ---- (1 Jan 2027, Q4E_ON=a3f) the parts of the attention for any window, one K / V tier or two: k_w_attn3p's products and sums in the same order, into the same slots. There a warp a head
// reads q and every row of a tile from shared memory for its own products and widens the row's f16 values again: eight times the same work, and that memory's width is what the launch waits for.
// Here a block takes two tiles of a token at once, two warps with four heads each (as 404 Engine's k_l_att has them):
//   - scores: a lane has two positions and four heads, so a column's q is read once for two products a head and a K value twice, not eight times;
//   - values: a lane has 8 columns and four heads; a row comes straight from global memory, eight rows ahead;
//   - the tiles i and i + 56 (behind 1,792 positions), one part, always lie in one block, in its order.
// Positions come in blocks of four (QSA's lists and the dense ones), so a row number for four is enough. Blocks (LP_GX, tokens) of 64. MS: a window of several conversations
constexpr int LP_GX = 33;
template <bool MS>
__global__ void __launch_bounds__(64, 4) k_l_parts(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ ppos,
                                                   const int* __restrict__ pl, const int* __restrict__ pln, int plstride, float scale, float* __restrict__ part, const int* __restrict__ pT, KvTier kt,
                                                   const MTab* __restrict__ mt, const SPtr* __restrict__ sp) {
    constexpr int SR = 68, G = ATT_G;   // halves a staged row of 64 columns (4 more: other banks)
    __shared__ __align__(16) float qs[8][256];
    __shared__ __align__(16) __half ks[64 * SR];
    __shared__ __align__(16) float es[2][32][4];
    __shared__ int gs[2][8];
    const int t = blockIdx.y, x = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int T = pT[0], c = pl ? pln[t] : 0;
    int pos;
    if constexpr (MS) {
        if (t >= T) return;
        const int e = mt->re[t], z = mt->slot[e];
        pos = mt->pos[e] + t - mt->o[e];
        K = sp[z].Kc, V = sp[z].Vc;
        kt = sp[z].kt;
    } else {
        pos = ppos[0] + t;
    }
    const int idn = kt.bt ? *(volatile int*) kt.idn : 1;
    float4 q4[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q4[i] = ((const float4*) (qkv + (size_t) t * 4608 + 512 * i))[tid];
    if (t >= T) return;
    const bool sparse = c > 0;
    const int n = sparse ? c : pos + 1, ntile = (n + 31) >> 5;
    const bool pairs = ntile > G, each = ntile <= LP_GX;   // 0 and 56, 1 and 57 .. 8 and 64, then 9 and 10 ..; up to 33 tiles a block each
    const int ta = each || (pairs && x < 9) ? x : pairs ? 2 * x - 9 : 2 * x, tb = pairs && x < 9 ? x + G : ta + 1;
    if (ta >= ntile) return;
    const bool two = !each && tb < (pairs && x >= 9 ? G : ntile), join = two && tb >= G;
    // where the positions are: a row of the card's, or ~position in host memory; past the list its last ones again, never used
    if (tid < 16) {
        const int j = min(32 * (tid < 8 ? ta : tb) + 4 * (tid & 7), (n - 1) & ~3);
        int r = sparse ? pl[(size_t) t * plstride + j] : j;
        if (!idn) {
            const int b = kt.bt[r >> 2];
            if (b >= 0 && kt.ref) kt.ref[b] = 1;
            r = b >= 0 ? 4 * b : ~r;
        }
        gs[tid >> 3][tid & 7] = r;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ((float4*) qs[i])[tid] = q4[i];
    __syncthreads();
    auto row = [&](const __half* C, const __half* H, int z, int i) {   // positions 4 i .. 4 i + 3 of tile z
        const int r = gs[z][i];
        return (const uint4*) (r >= 0 ? C + (size_t) r * 256 : H + (size_t) ~r * 256);
    };
    const uint4* kp[8];   // a warp brings a tile's rows, 64 columns at a time: a lane 16 bytes of eight rows
#pragma unroll
    for (int i = 0; i < 8; ++i) kp[i] = row(K, kt.Kh, w, i) + 32 * (lane >> 3) + (lane & 7);
    uint4 kr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kr[i] = kp[i][0];
    float v[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint2* const o = (uint2*) (ks + (32 * w + 4 * i + (lane >> 3)) * SR + 8 * (lane & 7));
            o[0] = make_uint2(kr[i].x, kr[i].y), o[1] = make_uint2(kr[i].z, kr[i].w);
        }
        if (u < 3)
#pragma unroll
            for (int i = 0; i < 8; ++i) kr[i] = kp[i][8 * (u + 1)];
        __syncthreads();
        const __half *const k0 = ks + lane * SR, *const k1 = k0 + 32 * SR;
        const float* const qp = qs[4 * w] + 64 * u;
#pragma unroll 4
        for (int d = 0; d < 64; d += 4) {
            const uint2 h0 = *(const uint2*) (k0 + d), h1 = *(const uint2*) (k1 + d);
            float4 y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) y[e] = *(const float4*) (qp + 256 * e + d);
            const float4 a0 = h4f(h0), a1 = h4f(h1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int e = 0; e < 4; ++e) v[0][e] = i == 0 ? fmaf(y[e].x, a0.x, v[0][e]) : i == 1 ? fmaf(y[e].y, a0.y, v[0][e]) : i == 2 ? fmaf(y[e].z, a0.z, v[0][e]) : fmaf(y[e].w, a0.w, v[0][e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) v[1][e] = i == 0 ? fmaf(y[e].x, a1.x, v[1][e]) : i == 1 ? fmaf(y[e].y, a1.y, v[1][e]) : i == 2 ? fmaf(y[e].z, a1.z, v[1][e]) : fmaf(y[e].w, a1.w, v[1][e]);
            }
        }
        if (u < 3) __syncthreads();
    }
    uint4 vr[8];
    auto askv = [&](int z, int i) {   // rows 4 i .. 4 i + 7
        const uint4 *const o0 = row(V, kt.Vh, z, i) + lane, *const o1 = row(V, kt.Vh, z, i + 1) + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) vr[k] = o0[32 * k], vr[4 + k] = o1[32 * k];
    };
    askv(0, 0);
    float m[4], l[4], acc[4][8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        m[e] = -INFINITY, l[e] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[e][i] = 0.f;
    }
#pragma unroll 1
    for (int z = 0; z < 2; ++z) {
        const int tile = z ? tb : ta, jn = min(32, n - 32 * tile);
        const bool in = lane < jn;
        float a[4], mx[4], lt[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) a[e] = z ? v[1][e] : v[0][e];
#pragma unroll
        for (int e = 0; e < 4; ++e) mx[e] = a[e] = in ? __fmul_rn(a[e], scale) : -INFINITY;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int e = 0; e < 4; ++e) mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], o));
#pragma unroll
        for (int e = 0; e < 4; ++e) lt[e] = a[e] = in ? __expf(a[e] - mx[e]) : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int e = 0; e < 4; ++e) lt[e] = __fadd_rn(lt[e], __shfl_xor_sync(0xffffffffu, lt[e], o));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float nm = fmaxf(m[e], mx[e]), fo = __expf(m[e] - nm), fc = __expf(mx[e] - nm);
            l[e] = fmaf(l[e], fo, __fmul_rn(lt[e], fc));
            m[e] = nm;
            a[e] = __fmul_rn(a[e], fc);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[e][i] = __fmul_rn(acc[e][i], fo);
        }
        *(float4*) es[w][lane] = make_float4(a[0], a[1], a[2], a[3]);
        __syncwarp();
#pragma unroll 1
        for (int j0 = 0; j0 < 32; j0 += 8) {
            uint4 r[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // (a row past the list: zeros of the sign that changes no sum; its share is 0)
                const uint4 none = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
                r[j] = j0 + j < jn ? vr[j] : none;
            }
            if (j0 < 24) askv(z, (j0 >> 2) + 2);
            else if (two && z == 0) askv(1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 e4 = *(const float4*) es[w][j0 + j], y0 = h4f(make_uint2(r[j].x, r[j].y)), y1 = h4f(make_uint2(r[j].z, r[j].w));
                const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w}, e[4] = {e4.x, e4.y, e4.z, e4.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 4; ++h) acc[h][i] = fmaf(e[h], y[i], acc[h][i]);
            }
        }
        if (join && z == 0) continue;   // the pair goes on
        float* const pp = part + ((size_t) t * G + (tile >= G ? tile - G : tile)) * 8 * 258 + 4 * w * 258;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float2* const o = (float2*) (pp + 258 * h + 2 + 8 * lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = make_float2(acc[h][2 * i], acc[h][2 * i + 1]);
            if (lane == 0) *(float2*) (pp + 258 * h) = make_float2(m[h], l[h]);
        }
        if (!two || z) break;
#pragma unroll
        for (int e = 0; e < 4; ++e) m[e] = -INFINITY;   // the other tile is a part of its own (its share of what was: 0)
    }
}

// ---- the parts of the attention, as k_w_attn3p's: [t][LQ_NB][8 heads][m, l, 256]. Grid (LQ_NB, LA::NG): a block has tiles s and s + LQ_NB of each of its up to three tokens (s another one for
// each: 9 of a token's shares have two tiles). A token's four warps: 0, 1 score 16 positions of the tile each (a lane a position and four heads), 2, 3 add up the values of 128 columns each
// (a lane 8 columns and four heads); each of these two makes the softmax for itself, so nobody waits for it
template <int TT>
struct LA {
    static constexpr int NG = TT <= 3 ? 1 : 2, TB = (TT + NG - 1) / NG, NW = 4 * TB, NT = 32 * NW, SR = 36;   // token groups, tokens and warps a block, halves a staged row of 32 columns
};
template <int TT>
__global__ void __launch_bounds__(LA<TT>::NT, 1) k_l_att(const float* qkv, const __half* K, const __half* V, const int* ppos, const int* pl, const int* pln, float scale, float* part) {
    constexpr int TB = LA<TT>::TB, SR = LA<TT>::SR;
    __shared__ __align__(16) float qs[TB][8][256];
    __shared__ float sv[TB][2][8][32];               // a tile's scores
    __shared__ __align__(16) float es[TB][2][32][8];   // a warp's own softmax
    __shared__ __align__(16) __half ks[TB][2][16 * SR];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, k = w & 3, tb = w >> 2, t = blockIdx.y * TB + tb;
    const bool mine = t < TT, val = k >= 2;
    const int s = (blockIdx.x + 9 * t) % LQ_NB, half = k & 1, hg = lane >> 4, l16 = lane & 15;
    Q4E_ST(0);
    int n = 0, two = 0;   // the token's list, whether anybody here has a second tile
    const int* list = nullptr;
    {
        const int p0 = ppos[0];
#pragma unroll
        for (int i = 0; i < TB; ++i) {
            const int u = blockIdx.y * TB + i;
            if (u >= TT) continue;
            const int c = pln[u], m = c > 0 ? c : p0 + u + 1;
            two |= (blockIdx.x + 9 * u) % LQ_NB + LQ_NB < (m + 31) >> 5;
            if (i == tb) n = m, list = c > 0 ? pl + (size_t) u * QSA_PL : nullptr;
        }
    }
    const int nt = (n + 31) >> 5;   // tiles of the token
    Q4E_ST(1);
    auto place = [&](int i) { return list ? list[min(i, n - 1)] : min(i, n - 1); };
    float4 q4[4];
    const float4* const q0 = (const float4*) (qkv + (size_t) t * 4608) + 128 * 2 * k;   // heads 2 k, 2 k + 1
#pragma unroll
    for (int i = 0; i < 4; ++i) q4[i] = mine ? q0[128 * (i >> 1) + 32 * (i & 1) + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    // K: a unit is 32 columns of 16 positions (two loads); four are under way
    uint4 kr[4][2];
    size_t kp[2] = {0, 0};
    auto rows = [&](int tile) {
#pragma unroll
        for (int u = 0; u < 2; ++u) kp[u] = (size_t) place(32 * tile + 16 * half + 8 * u + (lane >> 2)) * 256 + 8 * (lane & 3);
    };
    auto askk = [&](int u) {
#pragma unroll
        for (int i = 0; i < 2; ++i) kr[u & 3][i] = *(const uint4*) (K + kp[i] + 32 * u);
    };
    // V: a row's 128 columns a load; eight rows are under way
    uint4 vr[8];
    int vp[8];
    auto vrows = [&](int tile) {
#pragma unroll
        for (int g = 0; g < 8; ++g) vp[g] = place(32 * tile + 4 * g);
    };
    auto askv = [&](int j) { vr[j & 7] = *(const uint4*) (V + (size_t) (vp[j >> 2] + (j & 3)) * 256 + 128 * half + 8 * l16); };
    const bool any = mine && s < nt;
    if (any && !val) {
        rows(s);
#pragma unroll
        for (int u = 0; u < 4; ++u) askk(u);
    } else if (any) {
        vrows(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) askv(j);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) *(float4*) &qs[tb][2 * k + (i >> 1)][128 * (i & 1) + 4 * lane] = q4[i];
    __syncthreads();
    Q4E_ST(2);
    float m[8], l[8], acc[4][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) m[h] = -INFINITY, l[h] = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
    auto score = [&](int tile, int nx) {   // the tile's scores into sv[nx]
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        __half* const st = ks[tb][half];
        const float* const q = qs[tb][4 * hg];
#pragma unroll 1
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint2* const o = (uint2*) (st + (8 * i + (lane >> 2)) * SR + 8 * (lane & 3));
                    o[0] = make_uint2(kr[u][i].x, kr[u][i].y), o[1] = make_uint2(kr[u][i].z, kr[u][i].w);
                }
                if (h == 0) askk(4 + u);
                __syncwarp();
                const int d0 = 32 * (4 * h + u);
#pragma unroll
                for (int d = 0; d < 32; d += 8) {   // (the loads of a step before its products)
                    const uint2* const kp = (const uint2*) (st + l16 * SR + d);
                    const uint2 r0 = kp[0], r1 = kp[1];
                    float4 y[2][4];
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int e = 0; e < 4; ++e) y[z][e] = *(const float4*) (q + 256 * e + d0 + d + 4 * z);
                    const float4 x[2] = {h4f(r0), h4f(r1)};
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int c = 0; c < 4; ++c)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                v[e] = c == 0 ? fmaf(y[z][e].x, x[z].x, v[e]) : c == 1 ? fmaf(y[z][e].y, x[z].y, v[e]) : c == 2 ? fmaf(y[z][e].z, x[z].z, v[e]) : fmaf(y[z][e].w, x[z].w, v[e]);
                }
                __syncwarp();
            }
        const int j = 16 * half + l16;
        const bool in = 32 * tile + j < n;
#pragma unroll
        for (int e = 0; e < 4; ++e) sv[tb][nx][4 * hg + e][j] = in ? __fmul_rn(v[e], scale) : -INFINITY;
    };
    auto sum = [&](int tile, int nx) {   // the softmax of the scores in sv[nx], merged with what the token's first tile left, and the values
        const int jn = min(32, n - 32 * tile);
        const bool in = lane < jn;
        float a[8], mt[8], lt[8], fo[8];
        float* const eo = es[tb][half][lane];
#pragma unroll
        for (int h = 0; h < 8; ++h) mt[h] = a[h] = sv[tb][nx][h][lane];
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int h = 0; h < 8; ++h) mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], o));
#pragma unroll
        for (int h = 0; h < 8; ++h) lt[h] = a[h] = in ? __expf(a[h] - mt[h]) : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int h = 0; h < 8; ++h) lt[h] = __fadd_rn(lt[h], __shfl_xor_sync(0xffffffffu, lt[h], o));
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float nm = fmaxf(m[h], mt[h]), fc = __expf(mt[h] - nm);
            fo[h] = __expf(m[h] - nm);
            l[h] = fmaf(l[h], fo[h], __fmul_rn(lt[h], fc));
            m[h] = nm;
            eo[h] = __fmul_rn(a[h], fc);
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float f = hg ? fo[4 + h] : fo[h];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = __fmul_rn(acc[h][i], f);
        }
        Q4E_ST(5 + 2 * nx);
        const float4* const ep = (const float4*) es[tb][half][0] + hg;
#pragma unroll 1
        for (int j0 = 0; j0 < 32; j0 += 8)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 r = vr[j];
                if (j0 < 24) askv(j0 + 8 + j);
                if (j0 + j >= jn) continue;
                const float4 e4 = ep[2 * (j0 + j)], x = h4f(make_uint2(r.x, r.y)), y = h4f(make_uint2(r.z, r.w));
                const float v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, e[4] = {e4.x, e4.y, e4.z, e4.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 4; ++h) acc[h][i] = fmaf(e[h], v[i], acc[h][i]);
            }
        __syncwarp();   // (nobody reads es any more when the next tile's come)
        Q4E_ST(6 + 2 * nx);
    };
    if (any && !val) score(s, 0);
    if (!val) Q4E_ST(3);
    __syncthreads();
    Q4E_ST(4);
    const bool b2 = any && s + LQ_NB < nt;
    if (val) {
        if (any) sum(s, 0);
        if (b2) {
            vrows(s + LQ_NB);
#pragma unroll
            for (int j = 0; j < 8; ++j) askv(j);
        }
    } else if (b2) {
        rows(s + LQ_NB);
#pragma unroll
        for (int u = 0; u < 4; ++u) askk(u);
        score(s + LQ_NB, 1);
    }
    if (two) {
        __syncthreads();
        if (b2 && val) sum(s + LQ_NB, 1);
    }
    if (any && val) {
        float* const pp = part + ((size_t) t * LQ_NB + s) * 8 * 258 + 4 * hg * 258;
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 8; i += 2) *(float2*) (pp + 258 * h + 2 + 128 * half + 8 * l16 + i) = make_float2(acc[h][i], acc[h][i + 1]);
        if (half == 0 && l16 == 0)
#pragma unroll
            for (int h = 0; h < 4; ++h) *(float2*) (pp + 258 * h) = hg ? make_float2(m[4 + h], l[4 + h]) : make_float2(m[h], l[h]);
    }
    Q4E_ST(9);
    Q4E_ST_SYNC();
}
}  // namespace q4e
