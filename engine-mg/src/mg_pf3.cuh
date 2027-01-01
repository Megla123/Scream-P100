// mg_pf3.cuh (22 Dec 2026): reading's product once more, with fewer instructions beside the HFMA2. The cards are busy all through a read, so
// what counts is how many of the issue slots are products: in k_gemm 2048 of ~2490 a k-step. Here
//   - NB (superblocks a row) is a template parameter: the tokens of a thread lie at constant distances (one pointer, immediate offsets),
//     the weights' pointer moves by a constant, so a k-step's loads need ~15 integer instructions instead of ~70;
//   - the weights are staged a quarter turn on instead of x (the decoder writes any order for nothing: 16 MOV less);
//   - FS 1: a sum's two f16 halves are added and converted by one HADD2.F32 (one more f16 rounding every 64 columns), FS 0 as before.
// The same tiles and products as k_gemm<DenseKT<true>, NT, RG, RL, TL>; FS 0 with XO 0: the same bits. The engine runs FS 1, XO 1, PD 1.
// Needs M a multiple of BM, IL32 rows, and X readable up to a whole tile of tokens (their sums are not written).
// Included by mg_pf.cuh, behind k_gemm.
#pragma once
#include <cmath>
#include <mutex>
#include <vector>

namespace mg {

// The Q4_K unit decoder with 16 instructions less (SD 1): a nibble in bits 4-7 of a half is the f16 subnormal v 2^-20, so the masked bytes
// go straight into the HFMA2 (no 1024 + v - 1024) and the scale carries 2^20: d sc must stay under 65504 / 2^20 = 0.0624 (checked at load)
__device__ __forceinline__ void q4k_dec_sub(const Raw& r, int k0, uint4* out) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    const int j = (k0 >> 6) & 3;
    int sc0, m0, sc1, m1;
    q4k_scales(r.c, j, sc0, m0, sc1, m1);
    __half_raw dr, mr;
    dr.x = (unsigned short) (r.c.x & 0xFFFFu);
    mr.x = (unsigned short) (r.c.x >> 16);
    const float d = __half2float(__half(dr)) * 1048576.f, dm = __half2float(__half(mr));
    const half2 a0 = dupf(d * (float) sc0), b0 = dupf(-dm * (float) m0), a1 = dupf(d * (float) sc1), b1 = dupf(-dm * (float) m1);
    auto cv = [&](uint32_t v, half2 a, half2 b, uint32_t sel) { return h2u(__hfma2(u2h(__byte_perm(v, 0u, sel)), a, b)); };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = (wa[k] << 4) & 0xF0F0F0F0u, hi = wa[k] & 0xF0F0F0F0u;
        uint32_t* o0 = (uint32_t*) &out[k >> 1] + 2 * (k & 1);
        uint32_t* o1 = (uint32_t*) &out[2 + (k >> 1)] + 2 * (k & 1);
        o0[0] = cv(lo, a0, b0, 0x4140u), o0[1] = cv(lo, a0, b0, 0x4342u);
        o1[0] = cv(hi, a1, b1, 0x4140u), o1[1] = cv(hi, a1, b1, 0x4342u);
    }
}
// Compact uniform Q4_K unit decoder for k_gemm3 (MG_Q4C=1, 136 B/block): SD=0 plain (1024 + v), SD=1 subnormal (d*sc < 0.0624)
template <int SD>
__device__ __forceinline__ void q4k_dec_c(const RawC& r, uint4* out) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    if constexpr (SD) {
        const half2 a0 = dupf(r.c.x * 1048576.f), b0 = dupf(-r.c.y);
        auto cv = [&](uint32_t v, uint32_t sel) { return h2u(__hfma2(u2h(__byte_perm(v, 0u, sel)), a0, b0)); };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = (wa[k] << 4) & 0xF0F0F0F0u, hi = wa[k] & 0xF0F0F0F0u;
            uint32_t* o0 = (uint32_t*) &out[k >> 1] + 2 * (k & 1);
            uint32_t* o1 = (uint32_t*) &out[2 + (k >> 1)] + 2 * (k & 1);
            o0[0] = cv(lo, 0x4140u), o0[1] = cv(lo, 0x4342u);
            o1[0] = cv(hi, 0x4140u), o1[1] = cv(hi, 0x4342u);
        }
    } else {
        const half2 a0 = dupf(r.c.x), b0 = dupf(-r.c.y), o = u2h(0x64006400u);
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k] = wa[k] & 0x0F0F0F0Fu;
            hi[k] = (wa[k] >> 4) & 0x0F0F0F0Fu;
        }
        auto cv = [&](uint32_t v, uint32_t sel) { return h2u(__hfma2(__hsub2(b2h(v, sel), o), a0, b0)); };
        out[0] = make_uint4(cv(lo[0], 0x4140u), cv(lo[0], 0x4342u), cv(lo[1], 0x4140u), cv(lo[1], 0x4342u));
        out[1] = make_uint4(cv(lo[2], 0x4140u), cv(lo[2], 0x4342u), cv(lo[3], 0x4140u), cv(lo[3], 0x4342u));
        out[2] = make_uint4(cv(hi[0], 0x4140u), cv(hi[0], 0x4342u), cv(hi[1], 0x4140u), cv(hi[1], 0x4342u));
        out[3] = make_uint4(cv(hi[2], 0x4140u), cv(hi[2], 0x4342u), cv(hi[3], 0x4140u), cv(hi[3], 0x4342u));
    }
}
// where column group cu of a row lies: XO 0 turned by the row (swz), XO 1 its number xor the row's: a thread that starts at group tid & 7 and
// goes by xor finds its eight addresses with one xor each (the sums' order differs from k_gemm's, so the last bits do)
template <int XO> __device__ __forceinline__ int swp(int row, int cu) { return XO ? row * 8 + (cu ^ (row & 7)) : swz(row, cu); }

// XO 2: group cu of row ni RL + r lies at cu ^ (ni & 7): all threads go through the groups 0..7 in order, a warp's 16 ni still read 8 bank
// groups, and one address serves all rows of a thread (2 xor a step, 2 registers instead of 16)
// UR: how many of the 8 steps are unrolled. CL: the clock at the phases of block 0 (bench)
static __device__ int g_clk[8 * 64 * 4];
template <int NB, int NT, int RG, int RL, int TL, int FS, int XO = 0, int SD = 0, int UR = 8, int CL = 0, int PD = 0, int LO = 0, int CM = 0>
__global__ void __launch_bounds__(NT) k_gemm3(const uint8_t* __restrict__ W, const __half* __restrict__ X, int T, float* __restrict__ Y, int ldy) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT, KH = NB * QK;
    constexpr int XSTEP = NT / 8 * KH / 8;   // uint4s between a thread's token rows
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8 && BM % 32 == 0 && NT % 64 == 0, "mg_pf3: tile shape");
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG, h = tid & 1;
    const int t0 = blockIdx.y * BT, r0 = blockIdx.x * BM;
    // this thread's units: rows (tid >> 1) + j NT / 2 of the tile, half h; NT / 2 is a multiple of 32: whole groups
    const size_t gidx = (size_t) ((r0 + (tid >> 1)) >> 5) * NB;
    const int lane32 = (tid >> 1) & 31;
    const uint4* xp = (const uint4*) (X + (size_t) (t0 + (tid >> 3)) * KH) + (tid & 7);
    using WRaw = std::conditional_t<CM == 0, Raw, RawC>;
    using HPtr = std::conditional_t<CM == 0, const uint4*, const float2*>;
    constexpr int NSTRIDE = CM ? 272 : 288, HSTRIDE = CM ? 544 : 288, HO_BYTES = CM ? 256 : 0;
    constexpr int NSTEP = NT / 64 * NB * NSTRIDE, HSTEP = NT / 64 * NB * HSTRIDE;
    HPtr hp = (HPtr) W + gidx * HSTRIDE + lane32;
    const uint4* np = (const uint4*) (W + HO_BYTES) + gidx * NSTRIDE + lane32;
    const int ho = CM ? 32 * h : 32 * (1 + h);
    WRaw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int ks) {   // k-step ks: hp/np at its superblock, xp at its columns
        const uint4* q = np + (ho + 64 * (ks & 3));
#pragma unroll
        for (int j = 0; j < UPT; ++j) raw[j].c = __ldg(hp + j * HSTEP), raw[j].a = __ldg(q + j * NSTEP);
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = __ldg(xp + j * XSTEP);
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    // the MAC's addresses: column group (tid + m) & 7 of the thread's first weight row and token row
    const uint4 *wa[8], *xa[8];
    const uint32_t wb = (uint32_t) (ni * RL * 8 + (ni & 7)) * 16, xb = (uint32_t) (ti * TL * 8 + (ti & 7)) * 16;   // XO 2
    if (XO != 2)
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int cu = XO ? (tid & 7) ^ m : (tid + m) & 7;
        wa[m] = sw + (XO ? (ni * RL * 8 + (tid & 7)) ^ m : ni * RL * 8 + cu);
        xa[m] = sx + (XO ? (ti * TL * 8 + (tid & 7)) ^ m : ti * TL * 8 + cu);
    }
    fetch(0);
#define MG_CLK(P) \
    if (CL && blockIdx.x == 0 && blockIdx.y == 0 && (tid & 31) == 0 && ks < 64) g_clk[(ks * 8 + (tid >> 5)) * 4 + (P)] = clock();
    for (int ks = 0; ks < NB * 4; ++ks) {
        MG_CLK(3)   // done with the last k-step (its fold included)
        uint4 dec[UPT][4];
        auto decode = [&]() {
#pragma unroll
            for (int j = 0; j < UPT; ++j)
                if constexpr (CM) q4k_dec_c<SD>(raw[j], dec[j]);
                else if constexpr (SD) q4k_dec_sub(raw[j], ks << 6, dec[j]);
                else q4k_dec(raw[j], ks << 6, dec[j]);
        };
        if (PD) decode();   // before the barrier: registers only, so a warp that is done with its products decodes while others still multiply
        __syncthreads();
        MG_CLK(0)
        if (!PD) decode();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int lr = (tid >> 1) + j * (NT / 2);
            const uint4* o = dec[j];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cu = (q & 1) + 2 * h + 4 * (q >> 1);
                sw[XO == 2 ? lr * 8 + (cu ^ ((lr / RL) & 7)) : swp<XO>(lr, cu)] = make_uint4(o[q].w, o[q].x, o[q].y, o[q].z);   // a quarter turn (the MAC below)
            }
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[XO == 2 ? (v >> 3) * 8 + ((v & 7) ^ (((v >> 3) / TL) & 7)) : XO ? (v >> 3) * 8 + ((v & 7) ^ ((v >> 3) % TL)) : swz(v >> 3, v & 7)] = xv[j];   // (XO: by the row within its lane's TL)
        }
        if (ks + 1 < NB * 4) {
            xp += 8;
            if (((ks + 1) & 3) == 0) hp += HSTRIDE, np += NSTRIDE;
            fetch(ks + 1);
        }
        __syncthreads();
        MG_CLK(1)
#pragma unroll UR
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
            const uint4 *w2 = (const uint4*) ((const char*) sw + (wb ^ (st << 4))), *x2 = (const uint4*) ((const char*) sx + (xb ^ (st << 4)));
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = XO == 2 ? w2[r * 8] : wa[XO ? st ^ r : (st + r) & 7][r * 8];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = XO == 2 ? x2[i * 8] : xa[XO ? st ^ i : (st + i) & 7][i * 8];
#define MG_PF_MAC(F, G)             \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
#define MG_PF_MACR(F, G)            \
    _Pragma("unroll") for (int r = 0; r < RL; ++r) _Pragma("unroll") for (int i = 0; i < TL; ++i) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
            if constexpr (LO) {
                MG_PF_MACR(y, x) MG_PF_MACR(z, y) MG_PF_MACR(w, z) MG_PF_MACR(x, w)
            } else {
                MG_PF_MAC(y, x) MG_PF_MAC(z, y) MG_PF_MAC(w, z) MG_PF_MAC(x, w)
            }
#undef MG_PF_MACR
#undef MG_PF_MAC
        }
        MG_CLK(2)
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                if constexpr (FS) {
                    s[i][r] += __half2float(__hadd(__low2half(a[i][r]), __high2half(a[i][r])));   // one HADD2.F32
                } else {
                    const float2 f = __half22float2(a[i][r]);
                    s[i][r] += f.x + f.y;
                }
                a[i][r] = u2h(0u);
            }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + ti * TL + i;
        if (t >= T) break;
        float* y = Y + (size_t) t * ldy + r0 + ni * RL;
        static_assert(RL == 8, "mg_pf3: 8 rows a lane");
        *(float4*) y = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
        *(float4*) (y + 4) = make_float4(s[i][4], s[i][5], s[i][6], s[i][7]);
    }
}

// --nll: rows of (softcapped) logits, one card's half -> 4 floats a row: sum of exp(l - 20), the largest, its token, the logit of token
// tgt[row] when this half has it (else -inf). Blocks of 256, a block a row
__global__ void __launch_bounds__(256) k_nll(const float* __restrict__ l0, int n, int base, const int* __restrict__ tgt, float* __restrict__ out) {
    const float* l = l0 + (size_t) blockIdx.x * n;
    __shared__ double S[256];
    __shared__ float X[256];
    __shared__ int I[256];
    const int t = threadIdx.x;
    double s = 0;
    float x = -INFINITY;
    int im = -1;
    for (int i = t; i < n; i += 256) {
        s += (double) expf(l[i] - 20.f);
        if (l[i] > x) x = l[i], im = i;
    }
    S[t] = s, X[t] = x, I[t] = im;
    for (int d = 128; d > 0; d >>= 1) {
        __syncthreads();
        if (t < d) {
            S[t] += S[t + d];
            if (X[t + d] > X[t] || (X[t + d] == X[t] && I[t + d] < I[t])) X[t] = X[t + d], I[t] = I[t + d];
        }
    }
    if (t == 0) {
        const int g = tgt[blockIdx.x] - base;
        float* o = out + 4 * blockIdx.x;
        o[0] = (float) S[0], o[1] = X[0], o[2] = (float) (base + I[0]), o[3] = g >= 0 && g < n ? l[g] : -INFINITY;
    }
}
// MG_PF3 (reading's product): 4 (default, 22 Dec 2026) k_gemm3 with the short decoder where the scales allow it, 3 with the plain one everywhere, 0 k_gemm
inline int g_pf3 = std::getenv("MG_PF3") ? std::atoi(std::getenv("MG_PF3")) : 4;
#ifdef MG_PF3_BENCH
inline bool gemm3(const uint8_t*, int, int, const __half*, int, float*, int, cudaStream_t, int = 0) { return false; }
#else
template <int NB, int FS, int XO, int SD, int PD, int CM = 0>
inline void gemm3_nb(const uint8_t* W, int M, const __half* X, int T, float* Y, int ldy, cudaStream_t st) {
    // tiles of 128 tokens; a rest of up to 64 in tiles of its size: the same bits in every tile
    static const bool rests = !(std::getenv("MG_REST") && std::atoi(std::getenv("MG_REST")) == 0);
    const int rest = T % 128, big = rests && rest > 0 && rest <= 64 ? T - rest : T, KH = NB * QK, m = M / 128;
    if (big > 0) k_gemm3<NB, 256, 16, 8, 8, FS, XO, SD, 8, 0, PD, 0, CM><<<dim3(m, (big + 127) / 128), 256, 0, st>>>(W, X, big, Y, ldy);
    if (big == T) return;
    X += (size_t) big * KH, Y += (size_t) big * ldy;
    if (T - big > 32) k_gemm3<NB, 256, 16, 8, 4, FS, XO, SD, 8, 0, PD, 0, CM><<<dim3(m, 1), 256, 0, st>>>(W, X, T - big, Y, ldy);
    else k_gemm3<NB, 128, 16, 8, 4, FS, XO, SD, 8, 0, PD, 0, CM><<<dim3(m, 1), 128, 0, st>>>(W, X, T - big, Y, ldy);
}
// The short decoder writes d sc 2^20 in f16: d sc >= 0.0624 would be infinite (Glimmer: 2 of ffn_down's blocks in layer 2). g_wide remembers the
// matrices with such a block when they are uploaded; they keep the plain decoder
struct Wide {
    std::mutex mu;
    std::vector<std::pair<const uint8_t*, const uint8_t*>> r;
};
inline Wide g_wide;
// the largest d sc of n Q4_K blocks (ggml's order: d, dmin, scales[12], qs[128])
inline float q4k_scmax(const uint8_t* b, size_t n) {
    float mx = 0.f;
    for (size_t i = 0; i < n; ++i, b += QB) {
        const uint16_t h = (uint16_t) (b[0] | b[1] << 8);
        const int e = (h >> 10) & 31, m = h & 1023;
        const float d = e == 31 ? INFINITY : e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
        int sc = 0;
        for (int j = 0; j < 4; ++j) sc = std::max(sc, std::max((int) b[4 + j] & 63, ((int) b[12 + j] & 15) | ((int) b[4 + j] >> 6) << 4));
        mx = std::max(mx, d * (float) sc);
    }
    return mx;
}
inline void wide_add(const uint8_t* d, size_t bytes, float scmax) {
    if (scmax < 0.0624f) return;
    std::lock_guard<std::mutex> l(g_wide.mu);
    g_wide.r.push_back({d, d + bytes});
}
inline bool is_wide(const uint8_t* W) {
    for (const auto& x : g_wide.r)
        if (W >= x.first && W < x.second) return true;
    return false;
}
template <int NB, int CM> inline bool gemm3_mode(const uint8_t* W, int M, const __half* X, int T, float* Y, int ldy, cudaStream_t st) {
    if (g_pf3 == 3 || is_wide(W)) gemm3_nb<NB, 1, 1, 0, 1, CM>(W, M, X, T, Y, ldy, st);
    else gemm3_nb<NB, 1, 1, 1, 1, CM>(W, M, X, T, Y, ldy, st);
    return true;
}
template <int NB> inline bool gemm3_cm(const uint8_t* W, int M, const __half* X, int T, float* Y, int ldy, cudaStream_t st, int compact) {
    return compact ? gemm3_mode<NB, 1>(W, M, X, T, Y, ldy, st) : gemm3_mode<NB, 0>(W, M, X, T, Y, ldy, st);
}
// true: launched. Only the layers' three row lengths and whole tiles of rows
inline bool gemm3(const uint8_t* W, int M, int nb, const __half* X, int T, float* Y, int ldy, cudaStream_t st, int compact = 0) {
    if (g_pf3 <= 0 || M % 128) return false;
    if (nb == NBN) return gemm3_cm<NBN>(W, M, X, T, Y, ldy, st, compact);
    if (nb == NBO) return gemm3_cm<NBO>(W, M, X, T, Y, ldy, st, compact);
    if (nb == NBD) return gemm3_cm<NBD>(W, M, X, T, Y, ldy, st, compact);
    return false;
}
#endif

}  // namespace mg
