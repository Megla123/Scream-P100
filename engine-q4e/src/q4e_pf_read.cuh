// q4e_pf_read.cuh: reading a prompt in chunks on both cards (4 Dec 2026), the kernels of q4e_pf.cuh around Engine's cards.
//
// Engine::pf (when Q4E_PF is not 0) reads a prompt but its last token in chunks of Q4E_PF_CHUNK tokens (2048), each as two
// halves; the last token then goes through a window as before (its logits, the MTP layer's first draft). A chunk leaves the
// same states the windows leave: K / V at their positions, QSA's raw and pooled keys, the GDN states and conv states, PLE's
// history and Engine::hist, so window() goes on from there; with the drafter, the MTP layer's K / V and QSA keys of the pairs
// (token at p + 1, h of p) over the chunk too. Tokens at QSA_LONG and after attend to QSA's selection (k_idx_sel's rules).
//
// A half's partial sums go to the other card over the bus (cudaMemcpyPeerAsync on each card's exchange stream) and are added in
// card order there; meanwhile the compute stream goes on with the other half. Per layer, on each compute stream: [take A] mix A,
// [take B] mix B, [take A] MoE A, [take B] MoE B. Half B's token mixer runs after half A's (the GDN states, the KV cache and PLE's
// history go on from A).
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <type_traits>
#ifdef Q4E_PF_CUBLAS
#ifndef Q4E_TITAN
#error "Q4E_PF_CUBLAS is for the f32 prompt path only (Q4E_TITAN: sm_52, sm_61 Titan Xp, sm_35, sm_37); build with CUBLAS=1 and one of those ARCH"
#endif
#include <cublas_v2.h>
#include <map>
#endif

#include "q4e_pf.cuh"
#if !Q4E_F32 && !defined(Q4E_TITAN)   // the P100's f16 prompt path (and V100 fallback when Q4E_V100_TC=0)
#include "q4e_g3.cuh"
#include "q4e_pf2.cuh"
#define Q4E_G3 1
#endif
#if Q4E_V100
#include "q4e_v100.cuh"
#endif

namespace q4e {
namespace pf {

// ---------------------------------------------------------------- Q4E_READ_POWER (16 Dec 2026)
// Q4E_READ_POWER=W[:MIN]: while a prompt read of MIN or more tokens (default 8192) runs, the cards' power limit is W watts. At 125 W
// a P100 reading runs at ~1,122 MHz (power-bound) against 1,328 at 185 W: the 36k read took 1,724 -> 2,000 tok/s (7 Dec), the same
// bits. Writing is bound by memory and gains little, so the limit goes back 2 s after the last long read ends (several reads in a
// row keep it up). The limit before is read with nvidia-smi when a raised stretch begins (Q4E_READ_POWER_BASE, default 125, if it
// gives nothing); a limit already at W or above is left alone. The command is
// Q4E_READ_POWER_CMD W (default "sudo -n nvidia-smi -pl": password-less sudo, every NVIDIA card of the machine), run on a worker
// thread, so a read never waits for it. Off without Q4E_READ_POWER.
struct ReadPower {
    int w = 0, min_tok = 8192, base_def = 125;
    std::string cmd = "sudo -n nvidia-smi -pl";
    std::mutex mu;
    std::condition_variable cv;
    int active = 0, applied = 0, base = 0;
    std::chrono::steady_clock::time_point last_end{};
    bool stop = false;
    std::thread th;
    static ReadPower& get() {
        static ReadPower p;
        return p;
    }
    ReadPower() {
        const char* e = std::getenv("Q4E_READ_POWER");
        if (!e || !*e) return;
        w = std::atoi(e);
        if (const char* c = std::strchr(e, ':')) min_tok = std::max(1, std::atoi(c + 1));
        if (const char* b = std::getenv("Q4E_READ_POWER_BASE")) base_def = std::atoi(b);
        if (const char* c = std::getenv("Q4E_READ_POWER_CMD")) cmd = c;
        if (w <= 0) return;
        std::fprintf(stderr, "q4e: Q4E_READ_POWER: %d W while reading %d+ tokens (%s)\n", w, min_tok, cmd.c_str());
        th = std::thread([this] { loop(); });
    }
    ~ReadPower() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu);
            stop = true, active = 0;
        }
        cv.notify_all();
        th.join();
    }
    // the limit before a raised stretch is kept in a file while the stretch lasts: an engine killed mid-read leaves it for the next
    // start, which sets that limit again. One name for all our engines: the next one started may be another (26 Dec)
    static std::string mark_path() { return "/dev/shm/p100-read-power-" + std::to_string(getuid()); }
    void at_start() {
        if (w <= 0) return;
        FILE* f = std::fopen(mark_path().c_str(), "r");
        if (!f) return;
        int b = 0;
        if (std::fscanf(f, "%d", &b) != 1) b = 0;
        std::fclose(f);
        std::remove(mark_path().c_str());
        if (b > 0) {
            std::fprintf(stderr, "q4e: Q4E_READ_POWER: an engine stopped while reading left the limit raised; ");
            apply(b);
        }
    }
    static int limit_now() {
        FILE* f = popen("nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null", "r");
        if (!f) return 0;
        char buf[64] = {};
        const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
        pclose(f);
        return ok ? (int) std::lround(std::atof(buf)) : 0;
    }
    // keep > 0: raising, the limit to go back to written to the mark file first; 0: going back, the mark removed after
    void apply(int watts, int keep = 0) {
        if (keep > 0)
            if (FILE* f = std::fopen(mark_path().c_str(), "w")) std::fprintf(f, "%d\n", keep), std::fclose(f);
        const std::string c = cmd + " " + std::to_string(watts) + " > /dev/null 2>&1";
        const int rc = std::system(c.c_str());
        if (keep <= 0) std::remove(mark_path().c_str());
        std::fprintf(stderr, "q4e: power limit %d W%s\n", watts, rc == 0 ? "" : " (the command failed)");
    }
    void loop() {
        std::unique_lock<std::mutex> g(mu);
        while (true) {
            const bool want = active > 0 || std::chrono::steady_clock::now() - last_end < std::chrono::seconds(2);
            if (stop && applied == 1 && base) {   // the engine ends: back to the limit before
                const int b = base;
                applied = 0;
                g.unlock();
                apply(b);
                g.lock();
            }
            if (stop) return;
            if (want && !applied) {
                g.unlock();
                int now = limit_now();
                g.lock();
                if (now <= 0) now = base_def;   // nvidia-smi gave nothing: the default limit to go back to
                base = now;
                applied = now < w ? 1 : -1;   // -1: the limit is at W or higher already, left alone
                if (applied == 1) {
                    const int b = base;
                    g.unlock();
                    apply(w, b);
                    g.lock();
                }
            } else if (!want && applied) {
                const int b = applied == 1 ? base : 0;
                applied = 0;
                if (b) {
                    g.unlock();
                    apply(b);
                    g.lock();
                    continue;   // a read that began while the command ran has notified nobody: look again before the wait (23 Dec)
                }
            }
            if (active > 0 || !applied) cv.wait(g);
            else cv.wait_for(g, std::chrono::milliseconds(500));
        }
    }
    struct Hold {   // a read's stretch: raised while any hold of a long read is alive
        bool on = false;
        explicit Hold(int n) {
            ReadPower& p = get();
            if (p.w <= 0 || n < p.min_tok) return;
            on = true;
            {
                std::lock_guard<std::mutex> g(p.mu);
                ++p.active;
            }
            p.cv.notify_all();
        }
        ~Hold() {
            if (!on) return;
            ReadPower& p = get();
            {
                std::lock_guard<std::mutex> g(p.mu);
                --p.active;
                p.last_end = std::chrono::steady_clock::now();
            }
            p.cv.notify_all();
        }
    };
};

inline int g_cfg = 2, g_fold = 0, g_mbt = 32, g_qg = 8;   // dense tiles, f16 fold, expert tile slots, QSA attention blocks a token
inline int g_qk = 2;   // k_pf_qsa's blocks a token (Q4E_PF_QK)
// two tiers (6 Dec): the chunk queued now is read while the cache is the identity (KvTier::idn): its attention reads the card's rows as
// in one tier (no staging from host memory); the claims and attn_prep keep the tiers (rows written through to host memory)
inline bool g_kid = false;
inline float g_hscale = 1.f;
// Q4E_PF_OWN=percent (1 Jan 2027): card 0's share of the rows the cards divide (own rows; default 50). For cards that do not run at one
// speed (a warmer card clocks lower at the same power limit): the faster one waited for the other at every exchange. The same bits
inline int g_own = 50;
inline int g_two = 448, g_ownmin = 64;    // own_chunk: the fewest tokens that go in two halves; that the cards divide between them
inline int cdiv(int a, int b) { return (a + b - 1) / b; }

template <class T>
T* dmal(size_t n, const char* who = __builtin_FUNCTION()) {
    T* p;
    dev_malloc((void**) &p, (n ? n : 1) * sizeof(T), who);
    CK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}

#if Q4E_F32 && Q4E_P5000
// Q4E_PF_DP4A=1: the sm_61 prompt-path products with int8 activations (q8 per 32 values) and native DP4A instead of f32
// activations and FMAs (lossy; default off).  =2: only the expert products (MoeGU/MoeDown), Dense8/HcUp stay f32.  Only the
// 32-token-tile shapes (all the P5000 production shapes except the 64-slot expert tile) have a DP4A kernel; others stay f32.
inline int pf_dp4a_mode() {
    static const int v = [] { const char* e = std::getenv("Q4E_PF_DP4A"); return e ? std::atoi(e) : 0; }();
    return v;
}
#endif
template <class P, int NT, int RG, int RL, int TL>
void run_gemm(const P& p, dim3 g, cudaStream_t st) {
#if Q4E_F32
#if Q4E_P5000
    constexpr int BT = (NT / RG) * TL;
    if constexpr (BT == 32) {
        const int dm = pf_dp4a_mode();
        constexpr bool dense_prod = std::is_same<P, Dense8>::value || std::is_same<P, HcUp>::value;
        if (dm && (dm != 2 || !dense_prod)) {
            k_gemm32_dp4a<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);
            return;
        }
    }
#endif
    k_gemm32<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);   // f32 (GP104's FP16 is 1/64 of its f32)
#else
#ifdef Q4E_TITAN
    if constexpr ((RG * RL + (NT / RG) * TL) * 256 <= 49152) {   // the f32 product (Q4E_PF32=0: the f16 one)
        if (titan_pf32()) {
            k_gemm32<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);
            return;
        }
    }
#endif
    if (g_fold == 1) k_gemm<P, NT, RG, RL, TL, 1><<<g, NT, 0, st>>>(p);
    else if (g_fold == 2) k_gemm<P, NT, RG, RL, TL, 2><<<g, NT, 0, st>>>(p);
    else k_gemm<P, NT, RG, RL, TL, 0><<<g, NT, 0, st>>>(p);
#endif
}
#ifdef Q4E_G3
// ---------------------------------------------------------------- Q4E_PF_G3 (23 Dec 2026): the products through k_gemm3 (q4e_g3.cuh)
// Bits: 1 the Q8_0 matrices, 2 the mixers' up, 4 the experts (tiles of 128 x 32 as before: 256 x 64 with a rest of 128 x 32 was +3-11 %
// in bench/mb_g3.cu and nothing in the engine); 0: k_gemm. Tiles of 128 x 128 (P100 at 125 W: 6176 x 2048 +24 %,
// 2048 x 2048 +12 %) where they are three or more for each of the 56 SMs, else 64 x 64 (+4-7 %; 64 big tiles leave SMs idle).
// Only matrices the short decoders fit (g3_fit). The f16 sums go to f32 every 64 columns (every 128: 1 % faster, farther from the sums). A sum's bits do not depend on the tile
inline int g_g3 = 7;
// Q4E_PF_RD=mask (1 Jan 2027; q4e_pf2.cuh, Reader): the read's work in other shapes, the same sums and so the same bits; default all.
//   1 the recurrence packed on 16 SMs (k_pf_gdn_coreq), 2 its inputs' convolution with every input read once (k_pf_gdn_convs),
//   4 tiles of a few tokens for few tokens (a tile of 64 tokens or 32 slots with 20 in it costs the whole tile),
//   8 a short piece's attention takes the blocks the card holds from there and gathers only the others (k_pf_miss), instead of a copy
//     of every position before it,
//   16 the chunk's flow over each card's own rows (Reader::own_chunk, q4e_pf_own.cuh), 32 there: the experts of a chunk of up to a
//     half's buffers in one pass (an expert's weights are decoded once, not once a half)
// (off by itself with experts of other types than UD-Q4_K_XL's: make_reader)
enum : int { RD_CORE = 1, RD_CONV = 2, RD_TILE = 4, RD_MISS = 8, RD_OWN = 16, RD_JOIN = 32, RD_ALL = 63 };
inline int g_rd = RD_ALL;
inline int g_t8gu = 220, g_t8dn = 320;   // RD_TILE: the experts' tiles of 8 slots up to so many tokens (gate and up of Q4_K; down)
inline int g_sgt = 1;                    // RD_TILE: the small f32 products in tiles of fewer than 4 x 4 sums a thread too

template <class P, class F, int NT, int RG, int RL, int TL>
void run_g3(const P& p, dim3 g, cudaStream_t st) {
    k_gemm3<P, F, NT, RG, RL, TL, 1><<<g, NT, 0, st>>>(p);
}
// T tokens as tiles of 128 and a rest of up to 64 in one of 64: f(first token, tokens, 128 or 64)
template <class Fn>
void g3_split(int T, Fn&& f) {
    const int r = T % 128, big = r > 0 && r <= 64 ? T - r : T;
    if (big > 0) f(0, big, 128);
    if (big < T) f(big, T - big, 64);
}
template <class F>
void dense8_g3f(const Dense8& p, int splits, cudaStream_t st) {
    if ((g_rd & RD_TILE) && cdiv(p.M, 64) * cdiv(p.T, 32) * splits <= 3 * 56) {   // few tokens: every tile on an SM of its own
        run_g3<Dense8, F, 128, 8, 8, 2>(p, dim3(cdiv(p.M, 64), cdiv(p.T, 32), splits), st);
        return;
    }
    if ((p.M / 128) * (p.T / 128) * splits < 3 * 56) {
        run_g3<Dense8, F, 128, 8, 8, 4>(p, dim3(cdiv(p.M, 64), cdiv(p.T, 64), splits), st);
        return;
    }
    g3_split(p.M, [&](int r0, int m, int bm) {
        g3_split(p.T, [&](int t0, int t, int bt) {
            Dense8 q = p;
            q.q += (size_t) r0 * p.ldw, q.d += (size_t) r0 * (p.ldw / 32), q.M = m;
            q.X += (size_t) t0 * p.ldx, q.T = t;
            q.Y += (size_t) t0 * p.ldy + r0;
            if (q.gs) q.gs += (size_t) t0 * p.gstride;
            if (bm == 128 && bt == 128) run_g3<Dense8, F, 256, 16, 8, 8>(q, dim3(cdiv(m, 128), cdiv(t, 128), splits), st);
            else run_g3<Dense8, F, 128, 8, 8, 4>(q, dim3(cdiv(m, 64), cdiv(t, 64), splits), st);
        });
    });
}
// true: launched
inline bool dense8_g3(const Mat& m, const Dense8& p, int splits, cudaStream_t st) {
    if (!(g_g3 & 1) || !g3_fit(m.q8) || ((uintptr_t) p.d & 3) || ((uintptr_t) p.q & 15) || ((uintptr_t) p.X & 15)) return false;
    if (p.K == 2048 && p.ldw == 2048 && p.ldx == 2048) dense8_g3f<G3Dense<2048, 2048, 2048>>(p, splits, st);
    else if (p.K == 2048 && p.ldw == 8192 && p.ldx == 8192) dense8_g3f<G3Dense<2048, 8192, 8192>>(p, splits, st);
    else if (p.K == 256 && p.ldw == 256 && p.ldx == 256) dense8_g3f<G3Dense<256, 256, 256>>(p, splits, st);
    else return false;
    return true;
}
inline bool hcup_g3(const Mat& m, const HcUp& p, cudaStream_t st) {
    if (!(g_g3 & 2) || !g3_fit(m.q8)) return false;
    if (g_rd & RD_TILE) run_g3<HcUp, G3Dense<256, 256, 256>, 128, 8, 8, 2>(p, dim3(D / 64, cdiv(p.T, 32)), st);   // (faster at every length)
    else run_g3<HcUp, G3Dense<256, 256, 256>, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(p.T, 64)), st);
    return true;
}
template <int TY> constexpr bool g3_ty() { return TY == T_Q4_K || TY == T_Q5_K || TY == T_Q6_K || TY == T_Q6_KX; }
#endif
#ifdef Q4E_PF_CUBLAS
// ---------------------------------------------------------------- Q4E_PF_CUBLAS (22 Dec 2026, plutext, #64): the f32 read's dense products as cuBLAS
// Built only with CUBLAS=1 (build.sh: -DQ4E_PF_CUBLAS, links cuBLAS) and only for the Q4E_TITAN f32 prompt path; then on with
// Q4E_PF_CUBLAS=1 at run time. dense8() products in one split from column 0 with 64 or more tokens go through cublasSgemm instead of k_gemm32:
// the Q8_0 rows made f32 in a scratch buffer (the last matrix kept, ~190 MiB a card in all), x made f32, Y = scale W X (+ Y), then
// the token gate. Experts, the mixers, attention and shorter products stay on k_gemm32. On two Tesla M40 (sm_52), where k_gemm32
// runs at ~45 % of the f32 peak against SGEMM's ~77 %, a 126k read took 167.5 -> 148.7 s. NOT the same bits: the sums are added in
// another order (rms 2-5e-7 a product); greedy text parts after 22-31 tokens, the first token's KL 0.003-0.01 with the same top token.
// Untested: a checkpoint re-read with an odd tail length against a straight read (cuBLAS may pick another kernel per shape).
inline int cublas_mode() {   // 1: on; 2: both ways at each call, the differences on stderr (the first 60 calls), k_gemm32's result kept
    static const int v = [] {
        const char* e = std::getenv("Q4E_PF_CUBLAS");
        const int x = e ? std::atoi(e) : 0;
        if (x) std::fprintf(stderr, "q4e-pf: Q4E_PF_CUBLAS=%d: the read's one-split dense products through cuBLAS SGEMM (not the same bits as k_gemm32)\n", x);
        return x;
    }();
    return v;
}
inline bool cublas_on() { return cublas_mode() == 1; }
// 8 f16 -> 8 f32 a thread
__global__ void k_cb_h2f(const __half* __restrict__ x, float* __restrict__ y, size_t n8) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 v = __ldg((const uint4*) x + i);
    const float2 a = __half22float2(u2h(v.x)), b = __half22float2(u2h(v.y)), c = __half22float2(u2h(v.z)), d = __half22float2(u2h(v.w));
    ((float4*) y)[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    ((float4*) y)[2 * i + 1] = make_float4(c.x, c.y, d.x, d.y);
}
// a Q8_0 block of 32 (Mat.q8 / Mat.q8d) -> 32 f32: 8 threads per block (coalesced uint32 loads & float4 stores)
__global__ void __launch_bounds__(256)
k_cb_q8f(const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ w, size_t nb) {
    const size_t tid = (size_t) blockIdx.x * 256 + threadIdx.x;
    const size_t blk = tid >> 3;
    if (blk >= nb) return;
    const float s = __half2float(__ldg(d + blk));
    const uint32_t v = __ldg((const uint32_t*) q + tid);
    ((float4*) w)[tid] = make_float4(s * (float) (int8_t) (v & 0xFF), s * (float) (int8_t) ((v >> 8) & 0xFF),
                                     s * (float) (int8_t) ((v >> 16) & 0xFF), s * (float) (int8_t) (v >> 24));
}
// Y[t][r] *= sigmoid(gs[t gstride]), r < M: blocks (ceil(M / 256), T)
__global__ void k_cb_gate(float* __restrict__ Y, int ldy, int M, const float* __restrict__ gs, int gstride) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    if (r < M) Y[(size_t) t * ldy + r] *= sigm(gs[(size_t) t * gstride]);
}
struct CbCard {
    cublasHandle_t h = nullptr;
    float *W = nullptr, *X = nullptr;
    size_t wn = 0, xn = 0;
    const int8_t* last = nullptr;   // the matrix in W
    int lastM = 0;
};
inline CbCard& cb_card(cudaStream_t st) {   // one a stream; std::map keeps the references
    static std::map<cudaStream_t, CbCard> m;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return m[st];
}
// false: not taken (the caller goes on with k_gemm32).
// Chunked F32 scratch: caps c.W at 52 MiB per card so 12 GB Kepler cards stay within VRAM on large dense matrices.
inline bool dense8_cublas(const Mat& m, int M, int K, const __half* X, int ldx, int T, float* Y, int ldy, float scale, int acc, const float* gs,
                          int gstride, cudaStream_t st) {
    if (m.ncols != K || ldx != K || (K & 31) || ldy < M || T < 64) return false;
    static std::atomic<bool> k80_traced{false};
    if (std::getenv("Q4E_K80_TRACE") && std::atoi(std::getenv("Q4E_K80_TRACE")) != 0 && !k80_traced.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "q4e[k80]: prefill: Q8_0->F32 coalesced vec + 52 MiB chunked cublasSgemm\n");
    }
    CbCard& c = cb_card(st);
    if (!c.h) {
        if (cublasCreate(&c.h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("q4e-pf: cublasCreate");
        cublasSetStream(c.h, st);
    }
    constexpr size_t MAX_WN = (size_t) 13 << 20;   // 13M floats = 52 MiB scratch per card (fits Qwen4 6176x2048 QKV in one shot)
    const size_t wn = (size_t) M * K, xn = (size_t) T * K;
    const size_t want_w = std::min(wn, MAX_WN);
    if (want_w > c.wn) {
        if (c.W) { CK(cudaStreamSynchronize(st)); CK(cudaFree(c.W)); }
        CK(cudaMalloc(&c.W, want_w * 4));
        c.wn = want_w, c.last = nullptr;
    }
    if (xn > c.xn) {
        if (c.X) { CK(cudaStreamSynchronize(st)); CK(cudaFree(c.X)); }
        CK(cudaMalloc(&c.X, xn * 4));
        c.xn = xn;
    }
    k_cb_h2f<<<(unsigned) cdiv((int) (xn / 8), 256), 256, 0, st>>>(X, c.X, xn / 8);
    const float alpha = scale, beta = acc ? 1.f : 0.f;
    if (wn <= c.wn) {
        if (c.last != m.q8 || c.lastM < M) {
            const size_t nb = wn / 32;
            k_cb_q8f<<<(unsigned) ((nb * 8 + 255) / 256), 256, 0, st>>>(m.q8, m.q8d, c.W, nb);
            c.last = m.q8, c.lastM = M;
        }
        if (cublasSgemm(c.h, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, c.W, K, c.X, K, &beta, Y, ldy) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("q4e-pf: cublasSgemm");
    } else {
        const int max_rows = std::max(1, (int) (c.wn / (size_t) K));
        c.last = nullptr;
        for (int r0 = 0; r0 < M; r0 += max_rows) {
            const int ms = std::min(max_rows, M - r0);
            const size_t nb = (size_t) ms * (size_t) K / 32;
            k_cb_q8f<<<(unsigned) ((nb * 8 + 255) / 256), 256, 0, st>>>(m.q8 + (size_t) r0 * K, m.q8d + (size_t) r0 * (K / 32), c.W, nb);
            if (cublasSgemm(c.h, CUBLAS_OP_T, CUBLAS_OP_N, ms, T, K, &alpha, c.W, K, c.X, K, &beta, Y + r0, ldy) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("q4e-pf: cublasSgemm");
        }
    }
    if (gs) {
        if (acc) throw std::runtime_error("q4e-pf: cuBLAS path with a gate and acc");
        k_cb_gate<<<dim3(cdiv(M, 256), T), 256, 0, st>>>(Y, ldy, M, gs, gstride);
    }
    return true;
}
#endif
// Y (+)= g scale W . X for Q8_0 rows 0..M-1 of m (rows ldw = m.ncols long), splits of K columns
inline void dense8(const Mat& m, int M, int K, int splits, const __half* X, int ldx, int T, float* Y, int ldy, size_t ysplit, float scale, int acc,
                   const float* gs, int gstride, cudaStream_t st, int cfg = -1, int col0 = 0) {   // col0: K columns from there on
    if (!m.q8) throw std::runtime_error("q4e-pf: a dense product needs Q8_0");
#ifdef Q4E_PF_CUBLAS
    if (splits == 1 && col0 == 0 && cublas_on() && dense8_cublas(m, M, K, X, ldx, T, Y, ldy, scale, acc, gs, gstride, st)) return;
    static int g_cb_checks = 0;
    std::vector<float> y0, y1;
    const size_t yn = (size_t) (T - 1) * ldy + M;
    const bool chk = splits == 1 && col0 == 0 && cublas_mode() == 2 && g_cb_checks < 60;
    if (chk) {
        y0.resize(yn), y1.resize(yn);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y0.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
        if (!dense8_cublas(m, M, K, X, ldx, T, Y, ldy, scale, acc, gs, gstride, st)) y1.clear();
        else {
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(y1.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Y, y0.data(), yn * 4, cudaMemcpyHostToDevice));
        }
    }
    struct Chk {
        std::function<void()> f;
        ~Chk() { if (f) f(); }
    } chk_;
    if (chk && !y1.empty()) chk_.f = [&] {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y0.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
        double mx = 0, md = 0, sd = 0, sa = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < M; ++r) {
                const double a = y0[(size_t) t * ldy + r], b = y1[(size_t) t * ldy + r], d = std::fabs(a - b);
                mx = std::max(mx, std::fabs(a)), md = std::max(md, d), sd += d * d, sa += a * a;
            }
        std::fprintf(stderr, "q4e-pf cublas check %d: M %d K %d T %d acc %d gate %d: max |y| %.4g, max |diff| %.4g, rms diff / rms y %.3g\n", g_cb_checks++, M, K, T,
                     acc, gs ? 1 : 0, mx, md, std::sqrt(sd / std::max(sa, 1e-30)));
    };
#endif
    const Dense8 p{m.q8 + col0, m.q8d + col0 / 32, M, K, m.ncols, X, ldx, T, Y, ldy, ysplit, scale, acc, gs, gstride};
    cfg = cfg < 0 ? g_cfg : cfg;
#if Q4E_V100
    if (dense8_v100(p, splits, st)) return;
#endif
#ifdef Q4E_G3
    if (dense8_g3(m, p, splits, st)) return;
#endif
#if Q4E_F32
    (void) cfg;   // the f32 build's one dense tile: 256 threads, 128 rows x 32 tokens
    run_gemm<Dense8, 256, 32, 4, 4>(p, dim3(cdiv(M, 128), cdiv(T, 32), splits), st);
#else
    if (cfg == 1) run_gemm<Dense8, 128, 16, 8, 8>(p, dim3(cdiv(M, 128), cdiv(T, 64), splits), st);
    else if (cfg == 2) run_gemm<Dense8, 128, 8, 8, 4>(p, dim3(cdiv(M, 64), cdiv(T, 64), splits), st);
    else run_gemm<Dense8, 256, 16, 8, 4>(p, dim3(cdiv(M, 128), cdiv(T, 64), splits), st);
#endif
}
template <class F>
void kq_dispatch(int type, F&& f) {
    switch (type) {
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_Q6_KX: f(std::integral_constant<int, T_Q6_KX>{}); break;   // the experts' Q6_K without the pad
        case T_IQ3_S: f(std::integral_constant<int, T_IQ3_S>{}); break;   // UD-Q3_K_XL's gate/up experts
        case T_IQ4_XS: f(std::integral_constant<int, T_IQ4_XS>{}); break;
        default: throw std::runtime_error("q4e-pf: experts of type " + std::to_string(type));
    }
}

// the read's QSA attention: K straight into registers (k_pf_qsa) unless Q4E_PF_KQ=0 (k_w_attn3)
inline bool kq_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_KQ"); return !(e && std::string(e) == "0"); }();
    return v;
}
// buffers carved from one allocation (base nullptr: only the size is counted), each on 256 bytes
struct Carve {
    char* base = nullptr;
    size_t used = 0;
    template <class U>
    U* get(size_t n) {
        U* p = (U*) (base + used);
        used += (n * sizeof(U) + 255) / 256 * 256;
        return p;
    }
};
// ---------------------------------------------------------------- a card's buffers for a half chunk
// two tiers: the K/V of QSA_SEG positions staged from host memory for the read's attention, two buffers and a copy stream a card
struct Stage {
    __half *K[2] = {}, *V[2] = {};
    cudaStream_t cs{};
    cudaEvent_t freed{}, ready[2] = {};
    int *map[2] = {}, *list[2] = {}, *cnt = nullptr;   // Q4E_PF_GATHER: [buffer] the gathered blocks' places and list, their counts
    unsigned* need = nullptr;                          // the blocks the halves' lists hold, as bits
};
// Q4E_PF_GATHER=1: the joint pass stages only the blocks the lists hold (k_seg_gather from host memory) instead of whole segments
inline bool gather_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_GATHER"); return e && std::string(e) == "1"; }();
    return v;
}
constexpr int SELQ = 256;   // k_sel_*'s tokens a part in the read
struct Bufs {
    Stage* stg = nullptr;   // its card's (two tiers)
    SelBuf selb;            // QSA's selection over many blocks a token (contexts of 512k and more)
    int TM = 0, scs = 0, qb = 0;   // qb: QSA's tokens a part (their block scores, qb x scs floats, ~72 MB at most: 768k context)
    cudaStream_t st{};
    int* di = nullptr;   // T, pos0, the QSA tokens' count and first position, pos0 + 1 (the window kernels' pT / ppos)
    int *dT = nullptr, *dpos = nullptr, *dTq = nullptr, *dposq = nullptr, *dposm = nullptr;
    int* hi = nullptr;   // their page-locked staging: two sets of 8 (Reader's chunks alternate)
    float *emb, *pemb, *res, *sqp, *rs, *lip, *li, *mixed, *part, *recv, *full;
    __half *xn, *lo, *mixed_h;
    float *qkvz, *cy, *go_raw;
    float2* gb;
    __half* go;
    float* qkv;
    __half* att;
    float *ik, *iqr, *iq, *isc, *apart;   // QSA: the indexer's keys, its q (raw, roped), a part's scores [t][scs], the attention's parts
    int *pl, *pln;
    float *rlog, *wsel, *ye, *shgu, *ysh;
    int *sel, *cnt, *off, *list, *ntiles;
    int4 *tiles, *tiles2 = nullptr;
    __half *h, *shh;
    int *ntiles2 = nullptr, *rt = nullptr, *mlist = nullptr, *mcnt = nullptr;   // tiles2's count; k_pf_miss: a block's place, the blocks to gather
    unsigned* need = nullptr;
    static constexpr int PS = 128;   // PLE's sub-chunks
    // own_chunk's: the router's picks, weights and the shared expert's gate a token, QSA's raw keys (the mixers of both halves make them before
    // the halves' bodies use them); a mixer's inject partials; the first own QSA token's position and their count; sgate: shared()'s gates
    int* o_sel = nullptr;
    float *o_w = nullptr, *o_gate = nullptr, *o_ik = nullptr, *ip = nullptr;
    int *dposo = nullptr, *dTo = nullptr;
    const float* sgate = nullptr;
    float *pk, *pkn, *pqn, *pv, *pg, *pgn;
    float *memb = nullptr, *mres = nullptr, *msqp = nullptr;   // the MTP layer's pairs: the next tokens' embeddings, its residual
    __half* mx = nullptr;
    float *mrs = nullptr, *mlip = nullptr, *mqkv = nullptr, *mik = nullptr;   // the MTP phase's own rs, lip, qkv, ik, xn, lo
    __half *mxn = nullptr, *mlo = nullptr;
    void alloc(int tm, cudaStream_t s, bool mtp) { alloc_card(this, 1, tm, s, mtp); }
    // a card's nh halves of up to tm tokens, all on its main stream s
    // -> its scratch: one allocation, of which a chunk writes every buffer before it reads it (so it can be lent between two chunks: Reader::quiet)
    static std::pair<char*, size_t> alloc_card(Bufs* b, int nh, int tm, cudaStream_t s, bool mtp) {
        for (int h = 0; h < nh; ++h) {
            Bufs& x = b[h];
            x.TM = tm;
            x.st = s;
            x.scs = MAXPOS / 4;
            x.di = dmal<int>(8);
            x.dT = x.di, x.dpos = x.di + 1, x.dTq = x.di + 2, x.dposq = x.di + 3, x.dposm = x.di + 4, x.dTo = x.di + 5, x.dposo = x.di + 6;
            CK(cudaHostAlloc(&x.hi, 16 * 4, cudaHostAllocPortable));
            x.cnt = dmal<int>(NEXP), x.off = dmal<int>(NEXP), x.ntiles = dmal<int>(4), x.ntiles2 = x.ntiles + 1, x.mcnt = x.ntiles + 2;
        }
        Carve n;
        lay(n, b, nh, tm, mtp);
        const size_t all = n.used + (2u << 20);
        Carve c{dmal<char>(all)};   // k_gemm3 reads token rows up to a whole tile (their sums are not written)
        lay(c, b, nh, tm, mtp);
        return {c.base, all};
    }
    // the bytes of a card's two halves of tm tokens (all but a few small ones: make_reader's choice of the chunk)
    static size_t card_bytes(int tm, bool mtp) {
        Bufs b[2];
        Carve n;
        b[0].scs = b[1].scs = MAXPOS / 4;
        lay(n, b, 2, tm, mtp);
        return n.used;
    }
    // The halves' buffers carved from cv (one allocation: Carve with a base; or only counted). 21 Dec: one pool of scratch a card
    // instead of one a half (0.26 -> 0.14 MB a token of a chunk, and the selection's ~75 MB once): 4096-token chunks take less than
    // 2048-token ones took. Every kernel that touches the pool runs on the card's main stream, or on a side stream the main one
    // waits for before the phase ends (the GDN recurrence, the selection lists' copy), and a layer goes: the mixers | GDN or
    // attention of BOTH halves | the mixers | MoE, half after half. So in the pool:
    //   g(h), a(h)  GDN's and the attention's scratch: the halves side by side (both live at once: the side streams, the joint pass)
    //   s           the selection's scores and lists' making: once, after the a(h) (a half's selection starts and ends in attn_pre)
    //   x           a mixer's xn, rs, lip, lo and PLE's scratch: past g(0) / a(0), which are live while half 1's mixer runs
    //   m           the MoE's: once, over everything (a half's MoE ends before the other's begins)
    //   t           the MTP layer's (after the last layer), with its own mixer scratch, qkv and keys; emb (the chunk's start)
    // recv = full: the exchange adds the other card's sums into them in place (the same additions). The same bits as apart
    static void lay(Carve& cv, Bufs* b, int nh, int tm, bool mtp) {
        const size_t T = tm;
        const int scs = b[0].scs;
        const int qb = (int) std::min<size_t>(T, std::max<size_t>(64, ((size_t) 72 << 20) / ((size_t) scs * 4) / 64 * 64));
        for (int h = 0; h < nh; ++h) {   // what lives across a layer's phases
            Bufs& x = b[h];
            x.qb = qb;
            x.pemb = cv.get<float>(T * N); x.res = cv.get<float>(T * D); x.sqp = cv.get<float>(T * 32); x.li = cv.get<float>(T * (LR + HC));
            x.mixed = cv.get<float>(T * N); x.part = cv.get<float>(T * N); x.full = cv.get<float>(T * N); x.mixed_h = cv.get<__half>(T * N);
            x.recv = x.full;
#if !Q4E_F32 && !defined(Q4E_TITAN)
            x.o_sel = cv.get<int>(T * 8); x.o_w = cv.get<float>(T * 8); x.o_gate = cv.get<float>(T); x.o_ik = cv.get<float>(T * IDX_D);
#endif
        }
        auto phase_g = [&](Carve& c, Bufs& x) {
            x.qkvz = c.get<float>(T * 6176); x.cy = c.get<float>(T * 4096); x.go_raw = c.get<float>(T * 2048); x.gb = c.get<float2>(T * 16);
            x.go = c.get<__half>(T * 2048);
        };
        auto phase_a = [&](Carve& c, Bufs& x) {
            x.qkv = c.get<float>(T * 4608); x.att = c.get<__half>(T * 2048);
            x.ik = c.get<float>(T * IDX_D); x.iqr = c.get<float>(T * IDX_H * IDX_D); x.iq = c.get<float>(T * IDX_H * IDX_D);
            x.apart = c.get<float>(T * (kq_on() ? std::min(g_qg, g_qk) : g_qg) * 8 * 258);   // the blocks a token the attention uses
            x.pl = c.get<int>(T * QSA_PL); x.pln = c.get<int>(T);
        };
        auto phase_s = [&](Carve& c, Bufs& x) {
            x.isc = c.get<float>((size_t) qb * scs);
            x.selb = SelBuf{};
            if (scs >= 131072) {   // 512k and more (at 128k one block a token over 512-token parts was faster): SELQ tokens a part
                x.selb.h = c.get<int>((size_t) SELQ * SEL_BINS); x.selb.cnt = c.get<int>((size_t) SELQ * 4); x.selb.gt = c.get<int>((size_t) SELQ * QSA_TOP);
                x.selb.cand = c.get<int2>((size_t) SELQ * SEL_CAP);
                x.selb.gm = c.get<float>((size_t) SELQ * (scs / SEL_G + 4));
            }
        };
        auto phase_q = [&](Carve& c, Bufs& x) {   // k_pf_miss's, once the lists are made
            x.need = c.get<unsigned>(MAXPOS / 128 + 1); x.rt = c.get<int>(MAXPOS / 4 + 1); x.mlist = c.get<int>(QSA_SEG / 4);
        };
        auto phase_m = [&](Carve& c, Bufs& x) {
            x.rlog = c.get<float>(T * (NEXP + 1)); x.wsel = c.get<float>(T * 8); x.ye = c.get<float>(T * 8 * N); x.shgu = c.get<float>(T * 2 * FFH);
#ifdef Q4E_TITAN
            x.ysh = c.get<float>(T * N); x.sel = c.get<int>(T * 8); x.list = c.get<int>(T * 8); x.tiles = c.get<int4>(T + NEXP);   /* tiles down to 8 slots */
#else
            x.ysh = c.get<float>(T * N); x.sel = c.get<int>(T * 8); x.list = c.get<int>(T * 8); x.tiles = c.get<int4>(T + NEXP); x.tiles2 = c.get<int4>(T + NEXP);   // (tiles down to 8 slots)
#endif
            x.h = c.get<__half>(T * 8 * FFH); x.shh = c.get<__half>(T * FFH);
        };
        auto phase_x = [&](Carve& c, Bufs& x) {
            x.xn = c.get<__half>(T * D); x.rs = c.get<float>(T * HC); x.lip = c.get<float>(4 * T * LR); x.lo = c.get<__half>(T * LR);
            x.ip = c.get<float>(T * 4 * HC);
        };
        auto phase_p = [&](Carve& c, Bufs& x) {   // (PLE ends before its half's mixer starts)
            x.pk = c.get<float>((size_t) PS * D); x.pkn = c.get<float>((size_t) PS * D); x.pqn = c.get<float>((size_t) PS * D);
            x.pv = c.get<float>((size_t) PS * N); x.pg = c.get<float>((size_t) PS * D); x.pgn = c.get<float>((size_t) PS * D);
        };
        auto phase_t = [&](Carve& c, Bufs& x) {
            if (!mtp) return;
            x.memb = c.get<float>(T * N); x.mres = c.get<float>(T * D); x.msqp = c.get<float>(T * 32); x.mx = c.get<__half>(T * HC * 2 * N);
            x.mxn = c.get<__half>(T * D); x.mrs = c.get<float>(T * HC); x.mlip = c.get<float>(4 * T * LR); x.mlo = c.get<__half>(T * LR);
            x.mqkv = c.get<float>(T * 4608); x.mik = c.get<float>(T * IDX_D);
        };
        Bufs d = b[0];   // the sizes first (no base), then the carving
        Carve g, a, sc, q, m, x, pl, t;
        phase_g(g, d), phase_a(a, d), phase_s(sc, d), phase_q(q, d), phase_m(m, d), phase_x(x, d), phase_p(pl, d), phase_t(t, d);
        const size_t ga = std::max(g.used, a.used);
        const size_t pool = std::max({nh * g.used, nh * a.used + std::max(sc.used, q.used), m.used, ga + std::max(x.used, pl.used), t.used, T * N * 4});
        char* p = cv.get<char>(pool);
        for (int h = 0; h < nh; ++h) {
            Carve cg{p + h * g.used}, ca{p + h * a.used}, cs{p + nh * a.used}, cq{p + nh * a.used}, cm{p}, cx{p + ga}, cp{p + ga}, ct{p};
            phase_g(cg, b[h]), phase_a(ca, b[h]), phase_s(cs, b[h]), phase_q(cq, b[h]), phase_m(cm, b[h]), phase_x(cx, b[h]), phase_p(cp, b[h]), phase_t(ct, b[h]);
            b[h].emb = (float*) p;
        }
    }
    // the tokens at QSA_LONG and after attend to QSA's selection: the first of them in the half
    static int dense_tokens(int T, int pos0) { return std::max(0, std::min(T, QSA_LONG - pos0)); }
    // the half's size and positions on the card (the window kernels read them there), from staging set s (free: Reader::chunk)
    // (own_chunk: the card's own rows r0 .. r0 + n)
    void set_chunk(int T, int pos0, int s, int r0 = 0, int n = 0) {
        const int td = dense_tokens(T, pos0), a = std::max(td, r0);
        int* v = hi + 8 * s;
        v[0] = T, v[1] = pos0, v[2] = T - td, v[3] = pos0 + td, v[4] = pos0 + 1, v[5] = std::max(0, r0 + n - a), v[6] = pos0 + a;
        CK(cudaMemcpyAsync(di, v, 7 * 4, cudaMemcpyHostToDevice, st));
    }
};

// Q4E_PF_TIMING=1: the attention's own pieces among card 0's (Reader::mark, set while a Reader times)
inline std::function<void(const char*)> g_mark;
inline cudaStream_t g_mark_st = nullptr;
inline void amark(const Bufs& b, const char* name) {
    if (g_mark && b.st == g_mark_st) g_mark(name);
}
// k_pf_sgemm over F32 or BF16 rows (I1, 7 Dec: the indexer's and PLE's BF16 weights are no longer kept as F32 too)
template <class TW>
inline void sgemm(const TW* W, int M, int K, const float* X, int ldx, int T, float* Y, int ldy, cudaStream_t st) {
#ifdef Q4E_G3
    if (g_rd & RD_TILE) {   // fewer sums than keep the SMs busy in tiles of 64 x 64: as few of them a block as the SMs still run side by side (bench/mb_rd2.cu, mb_sgt.cu; the same bits)
        constexpr bool BF = sizeof(TW) == 2;
        const int m8 = cdiv(M, 8), m16 = cdiv(M, 16), t8 = cdiv(T, 8), t16 = cdiv(T, 16), t32 = cdiv(T, 32);
        if (g_sgt && BF && m8 * t8 <= 450) k_pf_sgt<TW, 8, 4, 1, 2><<<dim3(m8, t8), 32, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        else if (g_sgt && m16 * t8 <= (BF ? 500 : 330)) k_pf_sgt<TW, 8, 4, 2, 2><<<dim3(m16, t8), 32, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        else if (g_sgt && m16 * t16 <= (BF ? 800 : 300)) k_pf_sgt<TW, 8, 4, 2, 4><<<dim3(m16, t16), 32, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        else if (M > 128 && M <= 512 && m16 * t32 <= 560) k_pf_sgt<TW, 4, 8><<<dim3(m16, t32), 32, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        else if (cdiv(M, 32) * t16 <= 512) k_pf_sgt<TW, 8, 4><<<dim3(cdiv(M, 32), t16), 32, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        else k_pf_sgemm<TW><<<dim3(cdiv(M, 64), cdiv(T, 64)), 256, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
        return;
    }
#endif
    k_pf_sgemm<TW><<<dim3(cdiv(M, 64), cdiv(T, 64)), 256, 0, st>>>(W, M, K, X, ldx, T, Y, ldy);
}
inline void sgemm(const Mat& m, int M, int K, const float* X, int ldx, int T, float* Y, int ldy, cudaStream_t st) {
    if (m.type == T_BF16) sgemm((const uint16_t*) m.d, M, K, X, ldx, T, Y, ldy, st);
    else sgemm((const float*) m.d, M, K, X, ldx, T, Y, ldy, st);
}

// ---------------------------------------------------------------- a layer over a half chunk on one card
struct Chunk {
    // a hyper-connection mixer: res -> xn (f16), li (lo rows f16 + inject f32), mixed (f32 and f16)
    // (xn_done: take made xn and rs already, k_pf_cxn)
    static void hc(Bufs& b, const float* norm, const Mat& di, const Mat& up, int T, bool xn_done = false) {
        if (!xn_done) k_pf_xn<<<dim3(D / 256, T), 256, 0, b.st>>>(b.res, norm, b.sqp, b.xn, b.rs, EPS);
        dense8(di, LR, N, HC, b.xn, D, T, b.lip, LR, (size_t) T * LR, 1.f / HC, 0, nullptr, 0, b.st, 2);
        k_pf_inject<<<cdiv(T, 2), 256, 0, b.st>>>(di.q8, di.q8d, b.res, norm, b.rs, b.li, T);
        k_pf_lo<<<T, LR, 0, b.st>>>(b.lip, (size_t) T * LR, b.li, b.lo);
        const HcUp p{up.q8, up.q8d, b.lo, T, LR, b.res, b.rs, norm, b.mixed, b.mixed_h};
        // P100: tiles of 64 x 64 (5 Dec, 2,048 tokens: 1.259 ms against 1.353 with 128 x 64; the same sums); P5000: 256 threads,
        // 128 x 32 f32
#if Q4E_F32
        run_gemm<HcUp, 256, 32, 4, 4>(p, dim3(D / 128, cdiv(T, 32)), b.st);
#else
#if Q4E_V100
        if (hcup_v100(p, b.st)) return;
#endif
#ifdef Q4E_G3
        if (hcup_g3(up, p, b.st)) return;
#endif
        run_gemm<HcUp, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(T, 64)), b.st);
#endif
    }
    static void ple(Bufs& b, const Layer& L, int T) {
        ple_rows(b, L, 0, T);
        k_w_part<<<dim3(D / 256, T), 256, 0, b.st>>>(b.res, b.sqp, b.dT);
    }
    static void ple_rows(Bufs& b, const Layer& L, int r0, int r1) {
        for (int s0 = r0; s0 < r1; s0 += Bufs::PS) {
            const int n = std::min(Bufs::PS, r1 - s0);
            sgemm(L.ple_key_f.d ? L.ple_key_f : L.ple_key, D, N, b.pemb + (size_t) s0 * N, N, n, b.pk, D, b.st);
            sgemm(L.ple_value_f.d ? L.ple_value_f : L.ple_value, N, N, b.pemb + (size_t) s0 * N, N, n, b.pv, N, b.st);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.pk, L.ple_nk, b.pkn, EPS, b.dT);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.res + (size_t) s0 * D, L.ple_nq, b.pqn, EPS, b.dT);
            k_w_ple_gate<<<dim3(HC, n), 256, 0, b.st>>>(b.pkn, b.pqn, b.pv, b.pg, b.dT);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.pg, L.ple_nc, b.pgn, EPS, b.dT);
            k_pf_ple_conv<<<dim3(D / 256, n), 256, 0, b.st>>>(b.pgn, L.ple_conv, L.ple_hist, b.pg, b.res + (size_t) s0 * D);
            k_pf_ple_hist<<<D / 256, 256, 0, b.st>>>(b.pgn, L.ple_hist, n);
        }
    }
    // a GDN sublayer in three parts: the recurrence's inputs (gdn_a), the recurrence (k_pf_gdn_core4 on st), its output's norm
    // and projection (gdn_c)
    static void gdn_a(Bufs& b, const Layer& L, int T) {
        dense8(L.qkvzba, 6176, N, 1, b.mixed_h, N, T, b.qkvz, 6176, 0, 1.f, 0, nullptr, 0, b.st);
#if !Q4E_F32 && !defined(Q4E_TITAN)
        if (g_rd & RD_CONV) k_pf_gdn_convs<8><<<dim3(32, cdiv(T, 8)), 128, 0, b.st>>>(b.qkvz, 6176, L.conv_w, L.conv_st, b.cy, EPS, T);
        else
#endif
        k_pf_gdn_conv<<<dim3(32, T), 128, 0, b.st>>>(b.qkvz, 6176, L.conv_w, L.conv_st, b.cy, EPS);
        k_pf_gdn_conv_state<<<16, 256, 0, b.st>>>(b.qkvz, 6176, L.conv_st, T);
        k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, b.st>>>(b.qkvz, 6176, L.dt_bias, L.ssm_a, b.gb, T);
    }
    static void gdn_c(Bufs& b, const Layer& L, int T) {
        k_pf_gdn_norm<<<dim3(16, T), 128, 0, b.st>>>(b.go_raw, b.qkvz, 6176, L.ssm_norm, b.go, EPS);
        dense8(L.ssm_out, N, 2048, 1, b.go, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, b.st);
    }
    static void gdn_b(Bufs& b, const Layer& L, int T, cudaStream_t st) {   // the recurrence
#if !Q4E_F32 && !defined(Q4E_TITAN)
        if (g_rd & RD_CORE) k_pf_gdn_coreq<4><<<16, 512, 0, st>>>(L.S, b.cy, b.gb, b.go_raw, T);
        else
#endif
        k_pf_gdn_core4<<<64, 128, 0, st>>>(L.S, b.cy, b.gb, b.go_raw, T);
    }
    static void gdn(Bufs& b, const Layer& L, int T) {
        gdn_a(b, L, T);
        gdn_b(b, L, T, b.st);
        gdn_c(b, L, T);
    }
    // QSA's keys for every token (k_idx_kp: raw f16 keys, a completed block's pooled key) from mixed (f32), at *ppos
    static void idx_keys(Bufs& b, const Layer& L, int T, const int* ppos) {
        sgemm(L.idx_k, IDX_D, N, b.mixed, N, T, b.ik, IDX_D, b.st);
        k_idx_kp<<<T, IDX_D, 0, b.st>>>(b.ik, L.idx_kn, ppos, ROPE_BASE, EPS, L.Kraw, L.Kpool, b.dT Q4E_KPQ8_ARG(nullptr, nullptr, L.KpoolS));
    }
    // the tokens before QSA_LONG: causal over the cache and the chunk (k_pf_attn); from QSA_LONG on: the indexer's q, the block
    // scores, the selection (k_idx_sel's rules) and k_w_attn3 over the selected positions
    // select: the indexer's query, the block scores and the selection too (false: the other card makes them, attn_qsa gets them)
    static void attn_pre(Bufs& b, const Layer& L, int T, int pos0, bool select = true) {
        dense8(L.wqkv, 4608, N, 1, b.mixed_h, N, T, b.qkv, 4608, 0, 1.f, 0, nullptr, 0, b.st);
        if (L.kt.bt) k_kv_claim<<<1, 32, 0, b.st>>>(L.Kc, L.Vc, L.kt, b.dpos, b.dT);   // two tiers: the half's blocks get slots
        k_w_attn_prep<<<dim3(9, T), 256, 0, b.st>>>(b.qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, b.dpos, ROPE_BASE, EPS, b.dT, L.kt);
        const bool qsa = L.idx_k.d != nullptr;
        if (qsa) idx_keys(b, L, T, b.dpos);
        const int td = qsa ? Bufs::dense_tokens(T, pos0) : T;
        if (td > 0) k_pf_attn<<<cdiv(td, 4), 256, 0, b.st>>>(b.qkv, L.Kc, L.Vc, pos0, td, 1.f / 16.f, b.att, g_kid ? KvTier{} : L.kt);
        amark(b, "attn: qkv, keys");
        if (td < T && select) Chunk::select(b, L, b.mixed + (size_t) td * N, T - td, pos0 + td, b.dposq, b.dTq, b.pl, b.pln);
    }
    // QSA's selection for Tq tokens from position r0 on (dposq, dTq: those two on the card), mx: their inputs in f32: the indexer's q, the
    // scores of every visible block, the lists into pl, pln
    static void select(Bufs& b, const Layer& L, const float* mx, int Tq, int r0, const int* dposq, const int* dTq, int* pl, int* pln) {
        {
            sgemm(L.idx_q, IDX_H * IDX_D, N, mx, N, Tq, b.iqr, IDX_H * IDX_D, b.st);
            k_idx_prep<<<dim3(IDX_H, Tq), IDX_D, 0, b.st>>>(b.iqr, L.idx_qn, dposq, ROPE_BASE, EPS, b.iq, dTq);
            // the block scores and the selection in parts: rows as long as the half's last token sees (not MAXPOS / 4), as many tokens
            // a part as the buffer holds (5 Dec: at MAXPOS 768k a 30k read went in parts of 64), at most SELQ where k_sel_* select
            const int nvl = (r0 + Tq) >> 2, ss = std::min(b.scs, (nvl + 63) / 64 * 64);
            int qd = (int) std::min<size_t>(Tq, (size_t) b.qb * b.scs / ss);
            if (b.selb.h && nvl >= SEL_DEEP) qd = std::min(qd, SELQ);
            // whole tiles of 64 tokens for k_pf_idx_score (5 Dec: at 640k a part of 78 tokens left its second tile 78 % idle; each
            // score is the same product whatever the part); Q4E_PF_QD64=0: as it was
            static const bool qd64 = [] { const char* e = std::getenv("Q4E_PF_QD64"); return !(e && std::string(e) == "0"); }();
            if (qd64 && qd > 64 && qd < Tq) qd = qd / 64 * 64;
            // the deep selection from k_sel_bound: the score kernel writes its group maxima (row stride ss / SEL_G)
            const bool deep = b.selb.h && nvl >= SEL_DEEP, bnd = deep && bound_on();
            float* gm = bnd ? b.selb.gm : nullptr;
            const int gms = ss / SEL_G;
            for (int t0 = 0; t0 < Tq; t0 += qd) {
                const int tn = std::min(qd, Tq - t0);
#if Q4E_KPQ8
                if (L.KpoolS) {
                    if (sc8_on())
                        k_pf_idx_score_q8<8><<<dim3(cdiv((r0 + t0 + tn) / 4, 128), cdiv(tn, 64)), 256, 0, b.st>>>(
                            b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool, L.KpoolS, r0 + t0, tn, b.isc, ss, gm, gms);
                    else
                        k_pf_idx_score_q8<4><<<dim3(cdiv((r0 + t0 + tn) / 4, 64), cdiv(tn, 64)), 256, 0, b.st>>>(
                            b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool, L.KpoolS, r0 + t0, tn, b.isc, ss, gm, gms);
                } else
#endif
#if Q4E_V100
                if (v100_idx_on())
                    k_pf_idx_score_tc<<<dim3(cdiv((r0 + t0 + tn) / 4, 64), cdiv(tn, 64)), 256, 0, b.st>>>(b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool,
                                                                                                           r0 + t0, tn, b.isc, ss, gm, gms);
                else
#endif
                if (sc8_on())
                    k_pf_idx_score<8><<<dim3(cdiv((r0 + t0 + tn) / 4, 128), cdiv(tn, 64)), 256, 0, b.st>>>(b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool,
                                                                                                           r0 + t0, tn, b.isc, ss, gm, gms);
                else
                    k_pf_idx_score<4><<<dim3(cdiv((r0 + t0 + tn) / 4, 64), cdiv(tn, 64)), 256, 0, b.st>>>(b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool,
                                                                                                          r0 + t0, tn, b.isc, ss, gm, gms);
                amark(b, "attn: index scores");
                if (deep) {   // over many blocks a token (k_sel_*, the same selection; counts cleared: the pool is shared)
                    if (bnd) k_sel_bound<<<tn, 1024, 0, b.st>>>(b.isc, ss, gm, gms, dposq, dTq, b.selb, t0);
                    else {
                        CK(cudaMemsetAsync(b.selb.h, 0, (size_t) tn * SEL_BINS * 4, b.st));
                        CK(cudaMemsetAsync(b.selb.cnt, 0, (size_t) tn * 16, b.st));
                        k_sel_hist<<<dim3(SEL_NB, tn), 256, 0, b.st>>>(b.isc, ss, dposq, dTq, b.selb, t0);
                        k_sel_cand<<<dim3(SEL_NB, tn), 256, 0, b.st>>>(b.isc, ss, dposq, dTq, b.selb, t0);
                    }
                    k_sel_fin<<<tn, 1024, 0, b.st>>>(b.isc, ss, dposq, pl + (size_t) t0 * QSA_PL, pln + t0, dTq, b.selb, t0);
                    idx_sel1(tn, b.st, b.isc, ss, dposq, pl + (size_t) t0 * QSA_PL, pln + t0, dTq, t0, SEL_DEEP, nvl);
                } else {   // k_idx_sel, with Q4E_SELR=1 k_idx_selr (the same lists)
                    idx_sel1(tn, b.st, b.isc, ss, dposq, pl + (size_t) t0 * QSA_PL, pln + t0, dTq, t0, 0, nvl);
                }
                amark(b, "attn: selection");
            }
        }
    }
    // the QSA tokens of a half: their first row (the tokens before are dense) and count
    static int qsa_first(const Layer& L, int T, int pos0) { return L.idx_k.d ? Bufs::dense_tokens(T, pos0) : T; }
    // two tiers: segment s's K/V (QSA_SEG positions, up to pend) into stage buffer s & 1 after the stream so far (the rows the
    // stream wrote to host memory, the buffer's last reader)
    static void stage_copy(Stage& sg, const Layer& L, int s, int pend, cudaStream_t st) { stage_rows(sg, L, s, s * QSA_SEG, pend, st); }
    // rows [r0, min(r1, the segment's end)) of segment s, at their places in its buffer (the earlier rows of a segment can be staged
    // before the rows a chunk writes)
    static void stage_rows(Stage& sg, const Layer& L, int s, int r0, int r1, cudaStream_t st) {
        size_t src, off, nbytes;
        kv_stage_range(QSA_SEG, s, r0, r1, src, off, nbytes);
        if (nbytes == 0) return;
        CK(cudaEventRecord(sg.freed, st));
        CK(cudaStreamWaitEvent(sg.cs, sg.freed, 0));
        CK(cudaMemcpyAsync(sg.K[s & 1] + off, L.kt.Kh + src, nbytes, cudaMemcpyHostToDevice, sg.cs));
        CK(cudaMemcpyAsync(sg.V[s & 1] + off, L.kt.Vh + src, nbytes, cudaMemcpyHostToDevice, sg.cs));
        CK(cudaEventRecord(sg.ready[s & 1], sg.cs));
    }
    // RD_MISS: the halves' attention over the card's own rows and a gathering of the blocks it does not hold: for a piece of up to a
    // half's buffers of tokens, whose attention would otherwise wait for a copy of every position before it (1 KB each a card and
    // layer; 544 B with int8 K/V, which k_pf_qsa2<true> reads the same). The blocks in the card's cache are as good as host
    // memory's (rows are written through), so the sums are the same; not when the cache is the identity (g_kid), where the
    // direct card-row path is cheaper
    static bool miss_ok(const Layer& L, const Bufs& b, int Tall) {
#ifdef Q4E_G3
        return (g_rd & RD_MISS) && kq_on() && qsa2_on() && L.idx_k.d && L.kt.bt && b.stg && !g_kid && Tall <= b.TM;
#else
        (void) L, (void) b, (void) Tall;
        return false;
#endif
    }
#ifdef Q4E_G3
    static void miss_list(Bufs* const* bs, const int* Ts, const int* p0s, int nb, const Layer& L) {   // the blocks the lists hold, as bits
        Bufs& b0 = *bs[0];
        const int pend = p0s[nb - 1] + Ts[nb - 1];
        CK(cudaMemsetAsync(b0.need, 0, (size_t) cdiv(pend, 128) * 4, b0.st));
        for (int i = 0; i < nb; ++i) {
            const int Tq = Ts[i] - qsa_first(L, Ts[i], p0s[i]);
            if (Tq > 0) k_pf_cover4<<<Tq, 256, 0, b0.st>>>(bs[i]->pl, bs[i]->pln, QSA_PL, b0.need);
        }
    }
    // segment s of positions: its listed blocks' places (rt), those the card has no row for gathered from host memory; then the halves'
    static void miss_seg(Bufs* const* bs, const int* Ts, const int* p0s, int nb, const Layer& L, int s, bool run = true) {
        constexpr int SB = QSA_SEG / 4;
        Bufs& b0 = *bs[0];
        Stage& sg = *b0.stg;
        const int pend = p0s[nb - 1] + Ts[nb - 1], blocks = std::min(SB, cdiv(pend, 4) - s * SB);
        k_pf_miss<<<1, 1024, 0, b0.st>>>(b0.need + s * (SB / 32), blocks, L.kt.bt + s * SB, b0.rt + s * SB, b0.mlist, b0.mcnt);
        const size_t o = (size_t) s * QSA_SEG * kv_row_hs();
        k_seg_gather<<<64, 256, 0, b0.st>>>(L.kt.Kh + o, L.kt.Vh + o, b0.mlist, b0.mcnt, sg.K[s & 1], sg.V[s & 1]);
        if (run)
            for (int i = 0; i < nb; ++i) miss_run(bs, Ts, p0s, i, L, s);
    }
    static void miss_run(Bufs* const* bs, const int* Ts, const int* p0s, int i, const Layer& L, int s) {
        Bufs& b = *bs[i];
        const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
        if (Tq <= 0 || s * QSA_SEG >= p0s[i] + Ts[i]) return;
        KvTier rk;
        rk.Kh = b.stg->K[s & 1], rk.Vh = b.stg->V[s & 1], rk.bt = bs[0]->rt;
        k_pf_qsa2<true><<<dim3(std::min(g_qg, g_qk), Tq), 64, 0, b.st>>>(b.qkv + (size_t) td * 4608, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, rk,
                                                                        s, s + 1);
    }
#endif
    // QSA's attention of nb halves of one card (one stream) after their attn_pre: with two tiers each segment is staged once for all
    // of them (5 Dec: the two halves of a chunk had each copied every position; each half's launches are the same as alone, so are
    // its sums). pre: segments 0 and 1 hold their rows before this position already (staged before the halves' attn_pre)
    static void attn_qsa(Bufs* const* bs, const int* Ts, const int* p0s, int nb, const Layer& L, int pre = 0) {
        const bool kq = kq_on();
#ifdef Q4E_G3
        if (miss_ok(L, *bs[0], nb == 2 ? Ts[0] + Ts[1] : Ts[0])) {
            const int pend = p0s[nb - 1] + Ts[nb - 1];
            if (qsa_first(L, Ts[nb - 1], p0s[nb - 1]) < Ts[nb - 1]) {
                miss_list(bs, Ts, p0s, nb, L);
                for (int s = 0; s * QSA_SEG < pend; ++s) miss_seg(bs, Ts, p0s, nb, L, s);
            }
            amark(*bs[0], "attn: qsa (+ copies)");
            return;
        }
#endif
        const int G = kq ? std::min(g_qg, g_qk) : g_qg;
        Bufs& b0 = *bs[0];
        if (kq && L.kt.bt && !g_kid && b0.stg) {   // two tiers: segment s copied while segment s - 1 is read (the same sums as one launch)
            Stage& sg = *b0.stg;
            int pend = 0;
            for (int i = 0; i < nb; ++i)
                if (qsa_first(L, Ts[i], p0s[i]) < Ts[i]) pend = std::max(pend, p0s[i] + Ts[i]);
            if (pend > 0) {
                const int nseg = cdiv(pend, QSA_SEG);
                const bool ga = sg.need != nullptr;   // gather the listed blocks (segments before pre: copied whole already)
                if (ga) {
                    CK(cudaMemsetAsync(sg.need, 0, (size_t) nseg * (QSA_SEG / 128) * 4, b0.st));
                    for (int i = 0; i < nb; ++i) {
                        const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                        if (Tq > 0) k_pf_cover<<<Tq, 256, 0, b0.st>>>(bs[i]->pl, bs[i]->pln, QSA_PL, sg.need);
                    }
                }
                auto stage = [&](int s) {
                    if (!ga) return stage_copy(sg, L, s, pend, b0.st);
                    CK(cudaEventRecord(sg.freed, b0.st));
                    CK(cudaStreamWaitEvent(sg.cs, sg.freed, 0));
                    k_seg_list<<<1, QSA_SEG / 64, 0, sg.cs>>>(sg.need, s, sg.map[s & 1], sg.list[s & 1], sg.cnt + (s & 1));
                    k_seg_gather<<<64, 256, 0, sg.cs>>>(L.kt.Kh, L.kt.Vh, sg.list[s & 1], sg.cnt + (s & 1), sg.K[s & 1], sg.V[s & 1]);
                    CK(cudaEventRecord(sg.ready[s & 1], sg.cs));
                };
                for (int s = 0; s < std::min(2, nseg); ++s) {   // the rows past pre (all of them without it)
                    if (pre > s * QSA_SEG) stage_rows(sg, L, s, std::max(pre, s * QSA_SEG), pend, b0.st);
                    else stage(s);
                }
                for (int s = 0; s < nseg; ++s) {
                    if (s + 1 < nseg && s + 1 >= 2) stage(s + 1);
                    CK(cudaStreamWaitEvent(b0.st, sg.ready[s & 1], 0));
                    const int* smap = ga && !(s < 2 && pre > s * QSA_SEG) ? sg.map[s & 1] : nullptr;
                    for (int i = 0; i < nb; ++i) {
                        Bufs& b = *bs[i];
                        const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                        if (Tq > 0 && s * QSA_SEG < p0s[i] + Ts[i])
                            pf_qsa(dim3(G, Tq), b.st, b.qkv + (size_t) td * 4608, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart,
                                                                    L.kt, s, s + 1, sg.K[s & 1], sg.V[s & 1], smap);
                    }
                }
            }
        } else {
            for (int i = 0; i < nb; ++i) {
                Bufs& b = *bs[i];
                const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                if (Tq <= 0) continue;
                const float* q = b.qkv + (size_t) td * 4608;
                // K straight into registers, all 8 heads a thread (k_pf_qsa, 5 Dec: 9.8 against 14.1 us a token a layer at ~36k, other
                // sums than the windows'; Q4E_PF_KQ=0: k_w_attn3, G = Q4E_PF_QG blocks a token)
                const KvTier rk = g_kid ? KvTier{} : L.kt;
                if (kq) pf_qsa(dim3(G, Tq), b.st, q, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, rk);
                else w_attn3(dim3(G, Tq), b.st, q, L.Kc, L.Vc, b.dposq, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, b.dTq, rk);
            }
        }
        amark(b0, "attn: qsa (+ copies)");
    }
    static void attn_post(Bufs& b, const Layer& L, int T, int pos0) {
        const int td = qsa_first(L, T, pos0), Tq = T - td;
        if (Tq > 0) {
            const int G = kq_on() ? std::min(g_qg, g_qk) : g_qg;
            k_pf_attn3c<<<dim3(8, Tq), 256, 0, b.st>>>(b.apart, G, b.pln, b.qkv + (size_t) td * 4608, b.att + (size_t) td * 2048);
        }
        dense8(L.wo, N, 2048, 1, b.att, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, b.st);
    }
    static void attn(Bufs& b, const Layer& L, int T, int pos0) {
        attn_pre(b, L, T, pos0);
        Bufs* bs[1] = {&b};
        attn_qsa(bs, &T, &pos0, 1, L);
        attn_post(b, L, T, pos0);
    }
    // the router, the grouping, the experts and the shared expert: part = the MoE's partial sum (mixed already there)
    static void route(Bufs& b, const Layer& L, int T) {
        sgemm(L.router, NEXP + 1, N, b.mixed, N, T, b.rlog, NEXP + 1, b.st);
        k_route3<<<T, 32, 0, b.st>>>(b.rlog, NEXP + 1, b.sel, b.wsel);
    }
    static void group(Bufs& b, const Layer& L, int T) {
        k_pf_moe_count<<<NEXP, 256, 0, b.st>>>(b.sel, 8 * T, b.cnt);
        k_pf_moe_scan<<<1, NEXP, 0, b.st>>>(b.cnt, b.off, b.tiles, b.ntiles, slots(L, false, T));
        if (slots(L, true, T) != slots(L, false, T)) k_pf_moe_scan<<<1, NEXP, 0, b.st>>>(b.cnt, b.off, b.tiles2, b.ntiles2, slots(L, true, T));
        k_pf_moe_list<<<NEXP, 256, 0, b.st>>>(b.sel, 8 * T, b.off, b.list);
    }
    // the slots a tile of the experts' gate and up, or down: g_mbt, for few tokens 8 (RD_TILE: most experts have fewer than 32 then)
    static int slots(const Layer& L, bool down, int T) {
#ifdef Q4E_G3
        if ((g_rd & RD_TILE) && (g_g3 & 4) && g_mbt == 32 && tskip()) {
            const int ty = down ? L.d_type : L.gu_type;
            if (down ? T <= g_t8dn && (ty == T_Q4_K || ty == T_Q5_K || ty == T_Q6_K || ty == T_Q6_KX) && g3_fit(L.down_e)
                     : T <= g_t8gu && ty == T_Q4_K && g3_fit(L.gate_e)) return 8;
        }
#else
        (void) L, (void) down, (void) T;
#endif
        return g_mbt;
    }
    // Q4E_PF_TSKIP (6 Dec): in an expert's tile the token groups with no slot leave the products out (the same written values).
    // Off by default on P100/M40 (Q4E_PF_TSKIP=1 turns it on); the P5000 f32 tiles are built for it: on by default for the
    // 256-thread shapes (Q4E_PF_TSKIP=0 turns it off), off for the 128-thread shapes unless =1. Half a chunk's 8 T slots over 256
    // experts make about as many last tiles as full ones (T 1,024: 32 slots an expert), and each cost a whole tile. Whole warps
    // drop out: 8 slots a warp in tiles of 32, 4 in tiles of 16, 16 in tiles of 64
    static int tskip() {
        static const int v = [] { const char* e = std::getenv("Q4E_PF_TSKIP"); return e && std::atoi(e) == 1 ? 1 : 0; }();
        return v;
    }
#if Q4E_F32
    static int tskip32() {
        static const int v = [] { const char* e = std::getenv("Q4E_PF_TSKIP"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
        return v;
    }
    // gate|up: up to this chunk length the sparse 32-slot tiles win with the 256-thread shape (128 rows x 32 slots, 16 sums a
    // thread; T 512: 22 % faster, T 768: 7 % faster, T 1,024: 3 % slower, T 2,048: 13 % slower against 128 threads x 32 sums);
    // longer chunks keep 128 threads x 32 sums
    static constexpr int gu256_maxt = 768;
#endif
    // tiles of g_mbt slots: 32 (P5000: 256 threads, 128 weight rows x 32 slots; P100/M40: 128 threads), 16 (128 threads, 256 rows
    // x 16 slots) or 64 (128 threads, 64 rows x 64 slots)
    static void gu(Bufs& b, const Layer& L, int T) {
#if Q4E_F32
        const int ts = tskip32();
        const bool gu256 = g_mbt != 64 && T <= gu256_maxt;
        const MoeTiles mt{b.list, b.tiles, b.ntiles, ts >= 0 ? ts : (gu256 ? 1 : 0)};
#else
        const MoeTiles mt{b.list, b.tiles, b.ntiles, tskip()};
#endif
        const int sl = slots(L, false, T), maxt = 8 * T / sl + NEXP;
        kq_dispatch(L.gu_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            const MoeGU<TY> p{L.gate_e, L.up_e, L.gu_rb, L.gu_eb, mt, b.mixed_h, N, b.h, g_hscale};
#if Q4E_F32
            if (g_mbt == 64) run_gemm<MoeGU<TY>, 128, 8, 8, 4>(p, dim3(maxt, 2 * FFH / 64), b.st);   // 64 rows x 64 slots
            else if (gu256) run_gemm<MoeGU<TY>, 256, 16, 8, 2>(p, dim3(maxt, FFH / 64), b.st);   // 256 threads, 128 rows x 32 slots
            else run_gemm<MoeGU<TY>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);   // 128 rows x 32 slots (g_mbt 16 is clamped to 32)
#else
#ifdef Q4E_TITAN
            const int tsh = titan_pf32() ? titan_moe_shape() : 0;   // Q4E_PF32_MOE
            if (tsh == 1) k_gemm32<MoeGU<TY>, 128, 16, 8, 2><<<dim3(maxt, FFH / 64), 128, 0, b.st>>>(p);
            else if (tsh == 2) k_gemm32<MoeGU<TY>, 64, 8, 8, 2><<<dim3(maxt, FFH / 32), 64, 0, b.st>>>(p);
            else if (tsh == 3) k_gemm32<MoeGU<TY>, 64, 8, 8, 1><<<dim3(maxt, FFH / 32), 64, 0, b.st>>>(p);
            else if (g_mbt == 16) run_gemm<MoeGU<TY>, 128, 32, 8, 4>(p, dim3(maxt, FFH / 128), b.st);
#else
#if Q4E_V100
            if (moe_gu_v100(p, maxt, g_mbt, b.st)) return;
#endif
#ifdef Q4E_G3
            if constexpr (g3_ty<TY>())
                if ((g_g3 & 4) && g_mbt == 32 && g3_fit(L.gate_e)) {
                    if (sl == 8) return run_g3<MoeGU<TY>, G3Exp<TY, true>, 64, 16, 8, 2>(p, dim3(maxt, FFH / 64), b.st);
                    return run_g3<MoeGU<TY>, G3Exp<TY, true>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);
                }
#endif
            if (g_mbt == 16) run_gemm<MoeGU<TY>, 128, 32, 8, 4>(p, dim3(maxt, FFH / 128), b.st);
#endif
            else if (g_mbt == 64) run_gemm<MoeGU<TY>, 128, 8, 8, 4>(p, dim3(maxt, 2 * FFH / 64), b.st);   // 64 rows x 64 slots
            else run_gemm<MoeGU<TY>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);
#endif
        });
    }
    static void down(Bufs& b, const Layer& L, int T) {
#if Q4E_F32
        const int ts = tskip32();
        const bool down256 = g_mbt != 64;
        const MoeTiles mt{b.list, b.tiles, b.ntiles, ts >= 0 ? ts : (down256 ? 1 : 0)};
#else
        const bool two = slots(L, true, T) != slots(L, false, T);   // (group made tiles of their own for it)
        const MoeTiles mt{b.list, two ? b.tiles2 : b.tiles, two ? b.ntiles2 : b.ntiles, tskip()};
#endif
        const int sl = slots(L, true, T), maxt = 8 * T / sl + NEXP;
        kq_dispatch(L.d_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            const MoeDown<TY> p{L.down_e, L.d_rb, L.d_eb, mt, b.h, b.wsel, b.ye, 1.f / g_hscale, FFH};
#if Q4E_F32
            if (g_mbt == 64) run_gemm<MoeDown<TY>, 128, 8, 8, 4>(p, dim3(maxt, N / 64), b.st);
            else run_gemm<MoeDown<TY>, 256, 32, 4, 4>(p, dim3(maxt, N / 128), b.st);   // 256 threads, 128 rows x 32 slots
#else
#ifdef Q4E_TITAN
            const int tsh = titan_pf32() ? titan_moe_shape() : 0;   // Q4E_PF32_MOE
            if (tsh == 1) k_gemm32<MoeDown<TY>, 128, 16, 8, 2><<<dim3(maxt, N / 128), 128, 0, b.st>>>(p);
            else if (tsh == 2) k_gemm32<MoeDown<TY>, 64, 8, 8, 2><<<dim3(maxt, N / 64), 64, 0, b.st>>>(p);
            else if (tsh == 3) k_gemm32<MoeDown<TY>, 64, 8, 8, 1><<<dim3(maxt, N / 64), 64, 0, b.st>>>(p);
            else if (g_mbt == 16) run_gemm<MoeDown<TY>, 128, 32, 8, 4>(p, dim3(maxt, N / 256), b.st);
#else
#if Q4E_V100
            if (moe_down_v100(p, maxt, g_mbt, b.st)) return;
#endif
#ifdef Q4E_G3
            if constexpr (g3_ty<TY>())
                if ((g_g3 & 4) && g_mbt == 32 && g3_fit(L.down_e)) {
                    if (sl == 8) return run_g3<MoeDown<TY>, G3Exp<TY, false>, 64, 16, 8, 2>(p, dim3(maxt, N / 128), b.st);
                    return run_g3<MoeDown<TY>, G3Exp<TY, false>, 128, 16, 8, 4>(p, dim3(maxt, N / 128), b.st);
                }
#endif
            if (g_mbt == 16) run_gemm<MoeDown<TY>, 128, 32, 8, 4>(p, dim3(maxt, N / 256), b.st);
#endif
            else if (g_mbt == 64) run_gemm<MoeDown<TY>, 128, 8, 8, 4>(p, dim3(maxt, N / 64), b.st);
            else run_gemm<MoeDown<TY>, 128, 16, 8, 4>(p, dim3(maxt, N / 128), b.st);
#endif
        });
    }
    static void experts(Bufs& b, const Layer& L, int T) {
        gu(b, L, T);
        down(b, L, T);
    }
    static void shared(Bufs& b, const Layer& L, int T) {
        dense8(L.sh_gu, 2 * FFH, N, 1, b.mixed_h, N, T, b.shgu, 2 * FFH, 0, 1.f, 0, nullptr, 0, b.st);
        k_pf_swiglu<<<T, FFH, 0, b.st>>>(b.shgu, b.shh);
        dense8(L.sh_down, N, FFH, 1, b.shh, FFH, T, b.ysh, N, 0, 1.f, 0, b.sgate ? b.sgate : b.rlog + NEXP, b.sgate ? 1 : NEXP + 1, b.st);
    }
    static void moe(Bufs& b, const Layer& L, int T) {
        route(b, L, T);
        group(b, L, T);
        experts(b, L, T);
        shared(b, L, T);
        k_pf_moe_sum<<<dim3(N / 256, T), 256, 0, b.st>>>(b.ye, b.ysh, b.part);
    }
    // the MTP layer's cache at positions pos0 + 1 .. pos0 + T from the pairs (memb[t]: the token at pos0 + 1 + t, res[t]: the
    // main model's last residual at pos0 + t): its input projection, its attention mixer, wqkv's k and v rows (this card's KV
    // head) into K / V, QSA's keys. Its attention, its MoE and its draft are left out: only the cache carries on
    static void mtp_kv(Bufs& b, const Card& kc, int T) {
        const Layer& L = kc.mtp;
        k_pf_mtp_in<<<dim3(HC + 1, T), 256, 0, b.st>>>(b.memb, b.res, kc.enorm, kc.hnorm, b.mx, T, EPS);
        // the projection's input is [the next token | stream s's h]: the token's half is the same for the four streams, so its
        // product is made once and added (21 Dec: 5 products of N x N instead of 4 of N x 2 N; the draft layer's cache only, whose
        // sums' last bits move; the replies do not). Q4E_PF_EH5=0: as before
        static const bool eh5 = [] { const char* e = std::getenv("Q4E_PF_EH5"); return !(e && std::string(e) == "0"); }();
        for (int s = 0; s < HC; ++s) {
            const __half* xs = b.mx + (size_t) s * T * 2 * N;
            if (eh5) dense8(kc.eh, N, N, 1, xs + N, 2 * N, T, b.mres + s * N, D, 0, 1.f, 0, nullptr, 0, b.st, -1, N);
            else dense8(kc.eh, N, 2 * N, 1, xs, 2 * N, T, b.mres + s * N, D, 0, 1.f, 0, nullptr, 0, b.st);
        }
        if (eh5) {
            dense8(kc.eh, N, N, 1, b.mx, 2 * N, T, b.mqkv, N, 0, 1.f, 0, nullptr, 0, b.st);
            k_pf_eh_add<<<dim3(D / 256, T), 256, 0, b.st>>>(b.mqkv, b.mres);
        }
        k_w_part<<<dim3(D / 256, T), 256, 0, b.st>>>(b.mres, b.msqp, b.dT);
        Bufs m = b;   // (its own scratch beside its residual: the pool's mixer and attention parts lie under it)
        m.res = b.mres, m.sqp = b.msqp;
        m.xn = b.mxn, m.rs = b.mrs, m.lip = b.mlip, m.lo = b.mlo, m.qkv = b.mqkv, m.ik = b.mik;
        hc(m, L.hca_norm, L.hca_di, L.hca_up, T);
        Mat kv = L.wqkv;   // rows 4096..4607: k | v
        kv.q8 += (size_t) 4096 * N;
        kv.q8d += (size_t) 4096 * (N / 32);
        kv.nrows = 512;
        dense8(kv, 512, N, 1, m.mixed_h, N, T, m.qkv + 4096, 4608, 0, 1.f, 0, nullptr, 0, m.st);
        if (L.kt.bt) k_kv_claim<<<1, 32, 0, b.st>>>(L.Kc, L.Vc, L.kt, b.dposm, b.dT);
        k_w_attn_prep<<<dim3(9, T), 256, 0, m.st>>>(m.qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, b.dposm, ROPE_BASE, EPS, b.dT, L.kt);   // (q rows: unused)
        if (L.idx_k.d) idx_keys(m, L, T, b.dposm);
    }
};

// ---------------------------------------------------------------- both cards: the whole model over chunks
struct Reader {
    Engine& en;
    int TM = 2048;             // a chunk's tokens
    bool mtp = false;          // the MTP layer's cache over the pairs too
    Bufs b[2][2];              // [card][half]
    char* pool[2] = {};        // [card] their memory, and its bytes
    size_t pool_n[2] = {};
    Stage stage[2];            // [card] (two tiers)
    cudaStream_t xs[2];        // each card's exchange stream
    cudaEvent_t P[2][2], X[2][2];
    cudaEvent_t H[2][2];               // Q4E_PF_XHALF: the partial sums for the other card made in f16
    cudaEvent_t M[2][2], G[2][2];      // Q4E_PF_HCSPLIT: a card's own rows of mixed made, the other card's rows copied to it
    cudaStream_t gs[2] = {nullptr, nullptr};   // Q4E_PF_GDNSIDE: each card's stream for the GDN recurrence
    cudaEvent_t GA[2][2], GB[2][2];            // a half's recurrence inputs made (main stream), its recurrence done (gs)
    int ple_last = -1;                // the last layer with PLE (it reads every row of the residual)
    // own_chunk: a card's lists of a half made (and packed), the other card's copied; PLE's halo rows on card 0 ready, card 1's history made, card 0 has it
    cudaEvent_t SL[2][2], SM[2][2], RH, Q1, Q0;
    float* halo = nullptr;             // card 0: the 9 residual rows before card 1's own ones
    cudaEvent_t SD[2], SC[2], SR[2];   // [half]: its selection made (on the card that made it), copied to the other card, the other
                                       // card's stream past its last use of the lists' memory (the phases share a pool)
    // page-locked staging of a chunk's rows, two sets: chunk k fills set k % 2 once the copies of chunk k - 2 are done (cp)
    float *h_emb[2], *h_pemb[2], *h_memb[2];
    cudaEvent_t cp[2][2], fin[2][2];   // [set][card]: the chunk's copies queued before it, the chunk's end
    bool cp_on[2] = {false, false};
    int nchunk = 0;
    std::vector<std::pair<std::string, double>> prof;   // card 0's pieces (timing)
    unsigned* cov_bits = nullptr;            // timing: card 0's coverage bits of a layer (MAXPOS / 128 words)
    unsigned long long* cov_n = nullptr;     // the blocks covered, summed over the read's joint layers
    double cov_vis = 0;                      // the blocks visible, summed alike
    bool timing = false;
    bool kid = false;   // two tiers: the cache the identity for this read so far (g_kid)
    std::vector<std::pair<std::string, cudaEvent_t>> marks;
    Reader(Engine& e, int tm, bool with_mtp) : en(e), TM(tm), mtp(with_mtp) {
        ReadPower::get().at_start();   // Q4E_READ_POWER: a limit left at W by an engine that was killed mid-read goes back
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            std::tie(pool[c], pool_n[c]) = Bufs::alloc_card(b[c], 2, (TM + 1) / 2 + 4, en.k[c].st, mtp);
            for (int h = 0; h < 2; ++h) {
                CK(cudaEventCreateWithFlags(&P[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&X[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&H[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&M[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&G[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&SL[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&SM[c][h], cudaEventDisableTiming));
                if (c == h) CK(cudaEventCreateWithFlags(&SD[h], cudaEventDisableTiming));   // card h makes half h's selection
                else {   // the other card copies it
                    CK(cudaEventCreateWithFlags(&SC[h], cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&SR[h], cudaEventDisableTiming));
                }
                CK(cudaEventCreateWithFlags(&cp[h][c], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&fin[h][c], cudaEventDisableTiming));
            }
            CK(cudaStreamCreateWithFlags(&xs[c], cudaStreamNonBlocking));
            if (c == 1) CK(cudaEventCreateWithFlags(&Q1, cudaEventDisableTiming));
            else {
                CK(cudaEventCreateWithFlags(&RH, cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&Q0, cudaEventDisableTiming));
#ifdef Q4E_G3
                halo = dmal<float>((size_t) 9 * D);
#endif
            }
            if (gdnside()) {
                for (int h = 0; h < 2; ++h) {
                    CK(cudaEventCreateWithFlags(&GA[c][h], cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&GB[c][h], cudaEventDisableTiming));
                }
                if (gdnside() == 2) {   // the recurrence's blocks before the main stream's waiting ones
                    int least = 0, greatest = 0;
                    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
                    CK(cudaStreamCreateWithPriority(&gs[c], cudaStreamNonBlocking, greatest));
                } else
                    CK(cudaStreamCreateWithFlags(&gs[c], cudaStreamNonBlocking));
            }
            if (en.kv_tier) {   // two tiers: the attention's segments staged from host memory (2 x 64 MiB f16, 2 x 34 MiB int8 at QSA_SEG 65536)
                Stage& sg = stage[c];
                for (int i = 0; i < 2; ++i) {
                    sg.K[i] = halloc((size_t) QSA_SEG * kv_row_hs());
                    sg.V[i] = halloc((size_t) QSA_SEG * kv_row_hs());
                    CK(cudaEventCreateWithFlags(&sg.ready[i], cudaEventDisableTiming));
                }
                CK(cudaEventCreateWithFlags(&sg.freed, cudaEventDisableTiming));
                CK(cudaStreamCreateWithFlags(&sg.cs, cudaStreamNonBlocking));
                if (gather_on()) {
                    for (int i = 0; i < 2; ++i) sg.map[i] = dmal<int>(QSA_SEG / 4), sg.list[i] = dmal<int>(QSA_SEG / 4);
                    sg.cnt = dmal<int>(2);
                    sg.need = dmal<unsigned>((size_t) cdiv(MAXPOS, QSA_SEG) * (QSA_SEG / 128));
                }
                b[c][0].stg = b[c][1].stg = &sg;
            }
            // without peer access (cards that cannot reach each other) cudaMemcpyPeerAsync goes through host memory: slower, the same bits.
            // Only where the engine's exchange runs card to card: Q4E_XCHG=host, or a failed p2p_probe (cards that report peer
            // access but deliver zeros), leaves it off so these copies take the host path too.
            if (en.p2p) {
                const cudaError_t pe = cudaDeviceEnablePeerAccess(en.k[1 - c].dev, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled && pe != cudaErrorPeerAccessUnsupported)
                    throw std::runtime_error("q4e-pf: peer access");
                cudaGetLastError();
            }
        }
        for (int il = 0; il < NL; ++il)
            if (en.k[0].L[il].ple) ple_last = il;
        for (int s = 0; s < 2; ++s) {
            CK(cudaHostAlloc(&h_emb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&h_pemb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&h_memb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
        }
    }
    // everything queued on both cards ends, the reader's side streams' too: until the next chunk the scratch (pool) is free
    void quiet() {
        en.sync();
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamSynchronize(xs[c]));
            if (gs[c]) CK(cudaStreamSynchronize(gs[c]));
            if (stage[c].cs) CK(cudaStreamSynchronize(stage[c].cs));
        }
        CK(cudaSetDevice(en.k[0].dev));
    }
    void mark(const char* name) {
        if (!timing) return;
        CK(cudaSetDevice(en.k[0].dev));
        cudaEvent_t e;
        CK(cudaEventCreate(&e));
        CK(cudaEventRecord(e, en.k[0].st));
        marks.push_back({name, e});
    }
    void collect() {
        if (marks.size() < 2) return;
        CK(cudaEventSynchronize(marks.back().second));
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms;
            CK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
            auto it = std::find_if(prof.begin(), prof.end(), [&](auto& x) { return x.first == marks[i].first; });
            if (it == prof.end()) prof.push_back({marks[i].first, ms});
            else it->second += ms;
        }
        for (auto& m : marks) CK(cudaEventDestroy(m.second));
        marks.clear();
    }
    // half h's partial sums are queued on both compute streams: each card's exchange stream pulls the other's and adds them
    void send(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(P[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(xs[c], P[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], P[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].recv, en.k[c].dev, b[1 - c][h].part, en.k[1 - c].dev, (size_t) T * N * 4, xs[c]));
            k_pf_add<<<128, 256, 0, xs[c]>>>(b[c][h].part, b[c][h].recv, b[c][h].full, c, (size_t) T * N);
            CK(cudaEventRecord(X[c][h], xs[c]));
        }
    }
    // Q4E_PF_CXN=0: k_w_combine and k_pf_xn apart
    static bool cxn_on() {
        static const bool v = [] { const char* e = std::getenv("Q4E_PF_CXN"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // half h's residual takes the sum (both cards' exchanges of h done: the other card has this card's part too); with the next
    // mixer's norm on each card (mixer: Layer's member, the mixer right after this) k_pf_cxn makes its xn and rs too (Chunk::hc's
    // xn_done; 5 Dec, the same bits)
    void take(int h, int T, int il = -1, float* Layer::*mixer = nullptr) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, X[c][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, X[1 - c][h], 0));
            Bufs& bb = b[c][h];
            if (mixer && cxn_on())
                k_pf_cxn<<<dim3(HC, T), 256, 0, en.k[c].st>>>(bb.res, bb.full, bb.li, bb.sqp, en.k[c].L[il].*mixer, bb.xn, bb.rs, EPS);
            else
                k_w_combine<<<dim3(D / 256, T), 256, 0, en.k[c].st>>>(bb.res, bb.full, bb.li, bb.sqp, bb.dT);
        }
        mark("combine (waits)");
    }
    // Q4E_PF_HCSPLIT=1 / 2 (6 Dec; off without it): a card runs the mixers over its own rows of a half alone (card 0 the first
    // T / 2 tokens, card 1 the rest) and copies the other rows of mixed from the other card; the exchange then brings the sums of
    // its own rows only (the same bytes over the link: half the partial sums, half of mixed). The mixers' kernels work a token at
    // a time, so the bits stay. From the PLE layer's MoE on (PLE reads every row of the residual on both cards); a chunk in one
    // piece (under 128 tokens) goes as before. 1: both halves' mixers, then both halves' layers (a half's copy runs under the
    // other half's mixer); 2: half after half
    static int hcsplit() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_HCSPLIT");
            const int x = e ? std::atoi(e) : 0;
            return x == 1 || x == 2 ? x : 0;
        }();
        return v;
    }
    // Q4E_PF_GDNSIDE=1 / 2 (7 Dec; off without it; the same bits): a GDN layer's recurrence (k_pf_gdn_core4: 64 blocks of 128
    // threads walk the half's tokens one after the other, the rest of the card idle) on a stream of its own. The main stream goes
    // on to the other half's mixer and recurrence inputs, then makes each half's norm, output projection and exchange once that
    // half's recurrence is done. The state S and the conv state pass from the first half to the second as before (each on one
    // stream, in order). 2: that stream with the card's greatest priority. Chunks in two halves only
    static int gdnside() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_GDNSIDE");
            const int x = e ? std::atoi(e) : 0;
            return x == 1 || x == 2 ? x : 0;
        }();
        return v;
    }
    // half h on card c (the current device): the recurrence's inputs on the main stream, the recurrence after them on gs
    void gdn_head(int c, int h, const Layer& L, int T) { gdn_head(b[c][h], c, h, L, T); }
    void gdn_head(Bufs& bb, int c, int h, const Layer& L, int T) {
        Chunk::gdn_a(bb, L, T);
        CK(cudaEventRecord(GA[c][h], bb.st));
        CK(cudaStreamWaitEvent(gs[c], GA[c][h], 0));
        Chunk::gdn_b(bb, L, T, gs[c]);
        CK(cudaEventRecord(GB[c][h], gs[c]));
    }
    // each half's norm and output projection once its recurrence is done, then its exchange (own: the cards' own rows)
    void gdn_tail(int nh, const int* hlen, int il, bool own) {
        for (int h = 0; h < nh; ++h) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(en.k[c].dev));
                Bufs& bb = b[c][h];
                CK(cudaStreamWaitEvent(bb.st, GB[c][h], 0));
                Chunk::gdn_c(bb, en.k[c].L[il], hlen[h]);
                if (c == 0) mark("gdn: norm, out (waits)");
            }
            own ? send_own(h, hlen[h]) : send(h, hlen[h]);
        }
    }
    // card 0's own rows of a half: g_own percent in whole tiles of 64 tokens (a half of fewer than 256: the first half of it)
    static int own_cut(int T) { return g_own == 50 || T < 256 ? T / 2 : std::max(64, std::min(T - 64, (T * g_own / 100 + 32) / 64 * 64)); }
    static int own0(int c, int T) { return c ? own_cut(T) : 0; }
    static int ownn(int c, int T) { return c ? T - own_cut(T) : own_cut(T); }
    // a half's rows r0.. as buffers of their own (lip is scratch: from its start)
    static Bufs rows(const Bufs& b, int r0) {
        Bufs v = b;
        v.res += (size_t) r0 * D, v.sqp += (size_t) r0 * 32, v.rs += (size_t) r0 * HC, v.li += (size_t) r0 * (LR + HC);
        v.xn += (size_t) r0 * D, v.lo += (size_t) r0 * LR, v.mixed += (size_t) r0 * N, v.mixed_h += (size_t) r0 * N;
        v.full += (size_t) r0 * N;
        return v;
    }
    // Q4E_PF_XHALF=1 / 2 (30 Dec; off without it; needs Q4E_PF_HCSPLIT): the exchanges of the own rows in f16, for cards on narrow
    // links (x4, x8, Gen2), where the read waits for them. 1: the partial sums (3/4 of the bytes over the link). 2: mixed too
    // (half the bytes); both cards then go on from mixed rounded to f16, so that they route and select alike. Not the same bits
    static int xhalf() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_XHALF");
            const int x = e ? std::atoi(e) : 0;
            return x == 1 || x == 2 ? x : 0;
        }();
        return v;
    }
    // send_own in f16. No memory of its own: on each card the other card's rows of part and full are free here (recv = full, and
    // only the own rows of full are written). The rows to send are made in full's, the rows that come land in part's once those
    // are converted
    void send_own_half(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(P[c][h], en.k[c].st));
            const size_t o = (size_t) own0(1 - c, T) * N, n = (size_t) ownn(1 - c, T) * N;
            CK(cudaStreamWaitEvent(xs[c], P[c][h], 0));
            k_pf_half<<<128, 256, 0, xs[c]>>>(b[c][h].part + o, (__half*) (b[c][h].full + o), n);
            CK(cudaEventRecord(H[c][h], xs[c]));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(c, T) * N, n = (size_t) ownn(c, T) * N, f = (size_t) own0(1 - c, T) * N;
            __half* in = (__half*) (b[c][h].part + f);
            CK(cudaStreamWaitEvent(xs[c], H[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(in, en.k[c].dev, b[1 - c][h].full + o, en.k[1 - c].dev, n * 2, xs[c]));
            k_pf_add_half<<<128, 256, 0, xs[c]>>>(b[c][h].part + o, in, b[c][h].full + o, n);
            CK(cudaEventRecord(X[c][h], xs[c]));
        }
    }
    // send for the cards' own rows: a card pulls the other's partial sums of its rows and adds them (card 0's + card 1's, as send)
    void send_own(int h, int T) {
        if (xhalf()) return send_own_half(h, T);
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(P[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(c, T) * N, n = (size_t) ownn(c, T) * N;
            CK(cudaStreamWaitEvent(xs[c], P[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], P[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].recv + o, en.k[c].dev, b[1 - c][h].part + o, en.k[1 - c].dev, n * 4, xs[c]));
            k_pf_add<<<128, 256, 0, xs[c]>>>(b[c][h].part + o, b[c][h].recv + o, b[c][h].full + o, c, n);
            CK(cudaEventRecord(X[c][h], xs[c]));
        }
    }
    // take for the cards' own rows (both cards' exchanges of h done: the other card has its rows of this card's part and, a
    // sublayer on, of its mixed: the copies run on the exchange stream before the exchange)
    void take_own(int h, int T, int il = -1, float* Layer::*mixer = nullptr) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, X[c][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, X[1 - c][h], 0));
            const Bufs v = rows(b[c][h], own0(c, T));
            const int n = ownn(c, T);
            if (mixer && cxn_on())
                k_pf_cxn<<<dim3(HC, n), 256, 0, en.k[c].st>>>(v.res, v.full, v.li, v.sqp, en.k[c].L[il].*mixer, v.xn, v.rs, EPS);
            else
                k_w_combine<<<dim3(D / 256, n), 256, 0, en.k[c].st>>>(v.res, v.full, v.li, v.sqp, v.dT);
        }
        mark("combine (waits)");
    }
    // a mixer (Layer's members) over each card's own rows of half h, then the other card's rows of mixed: f32 copied, f16 made
    // from it as HcUp makes it. G: the half's mixed whole on the card
    void mix_own(int h, int T, int il, float* Layer::*norm, Mat Layer::*di, Mat Layer::*up, bool xn_done) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const Layer& L = en.k[c].L[il];
            Bufs v = rows(b[c][h], own0(c, T));
            Chunk::hc(v, L.*norm, L.*di, L.*up, ownn(c, T), xn_done);
            if (c == 0) mark("hc");
            CK(cudaEventRecord(M[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(1 - c, T) * N, n = (size_t) ownn(1 - c, T) * N;
            CK(cudaStreamWaitEvent(xs[c], M[c][h], 0));   // (its own stream past the last layer's reads of these rows)
            CK(cudaStreamWaitEvent(xs[c], M[1 - c][h], 0));
            if (xhalf() == 2) {   // the mixer made its rows in f16 too; f32 from f16 for every row, alike on both cards
                CK(cudaMemcpyPeerAsync(b[c][h].mixed_h + o, en.k[c].dev, b[1 - c][h].mixed_h + o, en.k[1 - c].dev, n * 2, xs[c]));
                k_pf_f32<<<128, 256, 0, xs[c]>>>(b[c][h].mixed_h, b[c][h].mixed, (size_t) T * N);
            } else {
                CK(cudaMemcpyPeerAsync(b[c][h].mixed + o, en.k[c].dev, b[1 - c][h].mixed + o, en.k[1 - c].dev, n * 4, xs[c]));
                k_pf_f16<<<128, 256, 0, xs[c]>>>(b[c][h].mixed + o, b[c][h].mixed_h + o, n);
            }
            CK(cudaEventRecord(G[c][h], xs[c]));
        }
    }
    // the chunk's end with the MTP layer's cache: its pairs read every row of the last residual, so each card copies the other's
    // rows; both streams wait for both copies (the next chunk writes the residual)
    void res_own(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(M[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(1 - c, T) * D, n = (size_t) ownn(1 - c, T) * D;
            CK(cudaStreamWaitEvent(xs[c], M[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], M[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].res + o, en.k[c].dev, b[1 - c][h].res + o, en.k[1 - c].dev, n * 4, xs[c]));
            CK(cudaEventRecord(G[c][h], xs[c]));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, G[0][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, G[1][h], 0));
        }
        mark("residual (waits)");
    }
    // Q4E_DFLASH2: half h's mixed rows (whole on card c now) of a layer the drafter reads, those from position d2_from on, through
    // fc's block for the layer into the drafter's sums (q4e_d2.hpp; k_gemm, as the read's other products)
    int d2_from = 0;
    void d2_tap(int c, int h, int il, int T, int p0, const __half* mixed_h = nullptr) {
        const int k = en.d2 ? en.d2->tap_of(il) : -1, r0 = std::max(0, d2_from - p0), n = T - r0;
        if (k < 0 || n <= 0) return;
        D2Card& d = en.d2->card(c);
        Mat m;
        m.q8 = d.fck[k].q, m.q8d = (__half*) d.fck[k].d, m.nrows = N, m.ncols = N;
        dense8(m, N, N, 1, (mixed_h ? mixed_h : b[c][h].mixed_h) + (size_t) r0 * N, N, n, d.pcx + (size_t) (p0 + r0 - d2_from) * N, N, 0, 1.f, k > 0, nullptr, 0, b[c][h].st);
    }
    int hlen[2] = {0, 0};
    // with the joint attention card h makes half h's QSA selection alone and copies it to the other card (Q4E_PF_SPLITSEL=0: both
    // cards make both, as Strata's engine does; the same scores and lists either way, so the same bits)
    static bool split_sel() {
        static const bool v = [] { const char* e = std::getenv("Q4E_PF_SPLITSEL"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // half h's selection lists (pl: QSA_PL entries a QSA token, pln: their counts) from card h to card 1 - h, on that card's exchange
    // stream; its compute stream waits for them
    void share_sel(const Layer& L, const int* ps) {
        int Tq[2];
        for (int h = 0; h < 2; ++h) Tq[h] = hlen[h] - Chunk::qsa_first(L, hlen[h], ps[h]);
        for (int h = 0; h < 2; ++h) {   // every event first: neither card's waits hold up the other half's copy
            if (Tq[h] <= 0) continue;
            CK(cudaSetDevice(en.k[h].dev));
            CK(cudaEventRecord(SD[h], en.k[h].st));
            CK(cudaSetDevice(en.k[1 - h].dev));
            CK(cudaEventRecord(SR[h], en.k[1 - h].st));
        }
        for (int h = 0; h < 2; ++h) {
            if (Tq[h] <= 0) continue;
            const int d = 1 - h;
            CK(cudaSetDevice(en.k[d].dev));
            CK(cudaStreamWaitEvent(xs[d], SR[h], 0));
            CK(cudaStreamWaitEvent(xs[d], SD[h], 0));
            CK(cudaMemcpyPeerAsync(b[d][h].pl, en.k[d].dev, b[h][h].pl, en.k[h].dev, (size_t) Tq[h] * QSA_PL * 4, xs[d]));
            CK(cudaMemcpyPeerAsync(b[d][h].pln, en.k[d].dev, b[h][h].pln, en.k[h].dev, (size_t) Tq[h] * 4, xs[d]));
            CK(cudaEventRecord(SC[h], xs[d]));
            CK(cudaStreamWaitEvent(en.k[d].st, SC[h], 0));
        }
    }
    // timing: the blocks both halves' lists hold on card 0 (what staging only the picked blocks would copy), against the visible ones
    void cover(const Layer& L, const int* ps) {
        CK(cudaSetDevice(en.k[0].dev));
        const int nw = MAXPOS / 128;
        if (!cov_bits) {
            cov_bits = dmal<unsigned>(nw);
            cov_n = dmal<unsigned long long>(1);
            CK(cudaMemset(cov_n, 0, 8));
        }
        CK(cudaMemsetAsync(cov_bits, 0, (size_t) nw * 4, en.k[0].st));
        for (int h = 0; h < 2; ++h) {
            const int td = Chunk::qsa_first(L, hlen[h], ps[h]), Tq = hlen[h] - td;
            if (Tq > 0) k_pf_cover<<<Tq, 256, 0, en.k[0].st>>>(b[0][h].pl, b[0][h].pln, QSA_PL, cov_bits);
        }
        k_pf_popc<<<64, 256, 0, en.k[0].st>>>(cov_bits, nw, cov_n);
        cov_vis += (ps[1] + hlen[1]) / 4.0;
    }
    // the joint attention for chunks that end at this position or later (Q4E_PF_JOINT; default 4096; 0: off). 5 Dec, 137k read
    // at 768k: 106.4 s without, 106.2 joint alone, 100.6 joint with the selection split between the cards
    static int joint_from() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_JOINT");
            const int x = e ? std::atoi(e) : 4096;
            return x > 0 ? x : INT32_MAX;
        }();
        return v;
    }
#ifdef Q4E_G3
    static bool own_on() { return (g_rd & RD_OWN) && kq_on() && cxn_on() && !xhalf() && hcsplit() == 1; }
    void own_chunk(const int* toks, int T, int pos0);   // q4e_pf_own.cuh
    void own_qsa(int c, const Layer& L, Bufs* const* bs, const int* ps, int nh, bool staged, const std::function<void(int)>& before,
                 const std::function<void(int)>& after);
#endif
    // a chunk's host side: its tokens' rows into staging set s (returned), Engine::hist
    int host_rows(const int* toks, int T, int pos0) {
        const int s = nchunk++ & 1;
        if (cp_on[s])
            for (int c = 0; c < 2; ++c) CK(cudaEventSynchronize(cp[s][c]));
        kid = kid && pos0 + T + 1 <= en.kv_cache;   // (the MTP layer's rows one further; a chunk past the cache ends the identity)
        g_kid = kid;
        en.ple_ask(toks, T, en.hist);
        if (ple_host_on() && PleHostPool::instance().threads() > 1 && T >= 64) {
            std::vector<PleCtx3> ctxs((size_t) T);
            const int h0 = (int) en.hist.size();
            for (int t = 0; t < T; ++t) {
                const int p1 = t >= 1 ? toks[t - 1] : (h0 >= 1 ? en.hist[(size_t) (h0 - 1)] : -1);
                const int p2 = t >= 2 ? toks[t - 2] : (h0 + t >= 2 ? en.hist[(size_t) (h0 + t - 2)] : -1);
                ctxs[(size_t) t] = ple_make_ctx3(toks[t], p1, p2, en.ple_eos, en.ple_image, IMAGE_TOK);
            }
            PleHostPool::instance().parallel_for(T, [&](int lo, int hi) {
                for (int t = lo; t < hi; ++t) {
                    en.emb_row(toks[t], pos0 + t, h_emb[s] + (size_t) t * N);
                    en.ple_rows_ctx(ctxs[(size_t) t], h_pemb[s] + (size_t) t * N);
                    if (mtp) en.emb_row(toks[t + 1], pos0 + t + 1, h_memb[s] + (size_t) t * N);
                }
            });
            en.hist.insert(en.hist.end(), toks, toks + T);
        } else {
            for (int t = 0; t < T; ++t) {
                en.emb_row(toks[t], pos0 + t, h_emb[s] + (size_t) t * N);
                en.ple_rows(toks[t], h_pemb[s] + (size_t) t * N);
                en.hist.push_back(toks[t]);
                if (mtp) en.emb_row(toks[t + 1], pos0 + t + 1, h_memb[s] + (size_t) t * N);
            }
        }
        return s;
    }
    // tokens toks[0..T) at positions pos0.. (with mtp: toks[T] is the next token); its end recorded in fin[set]
    void chunk(const int* toks, int T, int pos0) {
        en.idn0 = -1;   // (Q4E_ON=gidle: its claims may end the tier's identity)
#ifdef Q4E_G3
        if (own_on()) return own_chunk(toks, T, pos0);
#endif
        const int s = host_rows(toks, T, pos0);
        const int nh = T >= 128 ? 2 : 1;   // short chunks in one piece: their exchanges are small, the halves' launches are not
        hlen[0] = nh == 2 ? (T / 2 + 3) / 4 * 4 : T;
        hlen[1] = T - hlen[0];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) {
                Bufs& bb = b[c][h];
                bb.set_chunk(hlen[h], pos0 + t0, s);
                CK(cudaMemcpyAsync(bb.emb, h_emb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                CK(cudaMemcpyAsync(bb.pemb, h_pemb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                k_w_init<<<dim3(D / 256, hlen[h]), 256, 0, bb.st>>>(bb.emb, bb.res, bb.sqp, bb.dT);
            }
            CK(cudaEventRecord(cp[s][c], en.k[c].st));
        }
        cp_on[s] = true;
        mark("start");
        // two tiers, deep: an attention layer's two halves read QSA's staged segments together (joint_from(): Q4E_PF_JOINT, positions);
        // with the cache the identity (kid) they read the card's rows, the selection still split between the cards (6 Dec: without
        // the joint pass the 36k read had been 2.7 % slower)
        const bool joint = nh == 2 && en.kv_tier && kq_on() && pos0 + T >= joint_from();
        const int hs = nh == 2 ? hcsplit() : 0;   // Q4E_PF_HCSPLIT: 1 the halves' mixers first, 2 half after half
        const bool gside = nh == 2 && gdnside();   // Q4E_PF_GDNSIDE: the GDN recurrences on the side streams
        for (int il = 0; il < NL; ++il) {
            const bool ja = joint && en.k[0].L[il].attn;
            // the mixers over the cards' own rows: the attention's after the last PLE layer, the MoE's from that layer on (sf: this
            // layer's exchanges bring the own rows only, the takes after them want no more)
            const bool sa = hs && il > ple_last, sf = hs && il >= ple_last;
            const bool gsd = gside && !en.k[0].L[il].attn;
            // segments 0 and 1's rows before the chunk are the earlier chunks': staged while the halves get ready (5 Dec: at a
            // shallow depth the whole segment had been copied while the attention waited)
            const int pre = ja && !kid && en.k[0].L[il].idx_k.d && pos0 + T > QSA_LONG &&
                            !Chunk::miss_ok(en.k[0].L[il], b[0][0], T) ? pos0 : 0;
            if (pre > 0)
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    for (int s = 0; s < 2; ++s) Chunk::stage_rows(stage[c], en.k[c].L[il], s, s * QSA_SEG, pre, en.k[c].st);
                }
            if (sa) {
                const bool fx = il > 0 && cxn_on();
                auto mix = [&](int h) {
                    if (il > 0) take_own(h, hlen[h], fx ? il : -1, fx ? &Layer::hca_norm : nullptr);
                    mix_own(h, hlen[h], il, &Layer::hca_norm, &Layer::hca_di, &Layer::hca_up, fx);
                };
                auto body = [&](int h, int t0) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        const Layer& L = en.k[c].L[il];
                        Bufs& bb = b[c][h];
                        CK(cudaStreamWaitEvent(bb.st, G[c][h], 0));
                        if (c == 0) mark("mixed (waits)");
                        d2_tap(c, h, il, hlen[h], pos0 + t0);
                        if (ja) Chunk::attn_pre(bb, L, hlen[h], pos0 + t0, !split_sel() || c == h);
                        else if (L.attn) Chunk::attn(bb, L, hlen[h], pos0 + t0);
                        else if (gsd) gdn_head(c, h, L, hlen[h]);
                        else Chunk::gdn(bb, L, hlen[h]);
                        if (c == 0) mark(L.attn ? "attention" : "gdn");
                    }
                    if (!ja && !gsd) send_own(h, hlen[h]);
                };
                if (hs == 1) {
                    for (int h = 0; h < nh; ++h) mix(h);
                    for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) body(h, t0);
                } else
                    for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) mix(h), body(h, t0);
            } else
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) {
                const bool fx = il > 0 && !en.k[0].L[il].ple && cxn_on();   // take makes the mixer's xn (no PLE between)
                if (il > 0) take(h, hlen[h], fx ? il : -1, fx ? &Layer::hca_norm : nullptr);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    const Layer& L = en.k[c].L[il];
                    Bufs& bb = b[c][h];
                    if (L.ple) {
                        Chunk::ple(bb, L, hlen[h]);
                        if (c == 0) mark("ple");
                    }
                    Chunk::hc(bb, L.hca_norm, L.hca_di, L.hca_up, hlen[h], fx);
                    if (c == 0) mark("hc");
                    d2_tap(c, h, il, hlen[h], pos0 + t0);
                    if (ja) Chunk::attn_pre(bb, L, hlen[h], pos0 + t0, !split_sel() || c == h);
                    else if (L.attn) Chunk::attn(bb, L, hlen[h], pos0 + t0);
                    else if (gsd) gdn_head(c, h, L, hlen[h]);
                    else Chunk::gdn(bb, L, hlen[h]);
                    if (c == 0) mark(L.attn ? "attention" : "gdn");
                }
                if (!ja && !gsd) sf ? send_own(h, hlen[h]) : send(h, hlen[h]);
            }
            if (gsd) gdn_tail(nh, hlen, il, sf);   // after either path: the halves' ends once their recurrences are done
            if (ja) {   // both halves' QSA over the staged segments, then each half's output and exchange as before
                const int ps[2] = {pos0, pos0 + hlen[0]};
                if (split_sel()) share_sel(en.k[0].L[il], ps);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    Bufs* bs[2] = {&b[c][0], &b[c][1]};
                    Chunk::attn_qsa(bs, hlen, ps, 2, en.k[c].L[il], pre);
                }
                if (timing) cover(en.k[0].L[il], ps);
                for (int h = 0; h < nh; ++h) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        Chunk::attn_post(b[c][h], en.k[c].L[il], hlen[h], ps[h]);
                    }
                    sf ? send_own(h, hlen[h]) : send(h, hlen[h]);
                }
                mark("attention");
            }
            if (sf) {
                auto mix = [&](int h) {
                    take_own(h, hlen[h], il, &Layer::hcf_norm);
                    mix_own(h, hlen[h], il, &Layer::hcf_norm, &Layer::hcf_di, &Layer::hcf_up, cxn_on());
                };
                auto body = [&](int h) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        const Layer& L = en.k[c].L[il];
                        Bufs& bb = b[c][h];
                        CK(cudaStreamWaitEvent(bb.st, G[c][h], 0));
                        if (c == 0) mark("mixed (waits)");
                        Chunk::route(bb, L, hlen[h]);
                        Chunk::group(bb, L, hlen[h]);
                        if (c == 0) mark("route + group");
                        Chunk::experts(bb, L, hlen[h]);
                        if (c == 0) mark("experts");
                        Chunk::shared(bb, L, hlen[h]);
                        k_pf_moe_sum<<<dim3(N / 256, hlen[h]), 256, 0, bb.st>>>(bb.ye, bb.ysh, bb.part);
                        if (c == 0) mark("shared + sum");
                    }
                    send_own(h, hlen[h]);
                };
                if (hs == 1) {
                    for (int h = 0; h < nh; ++h) mix(h);
                    for (int h = 0; h < nh; ++h) body(h);
                } else
                    for (int h = 0; h < nh; ++h) mix(h), body(h);
            } else
            for (int h = 0; h < nh; ++h) {
                take(h, hlen[h], il, &Layer::hcf_norm);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    const Layer& L = en.k[c].L[il];
                    Bufs& bb = b[c][h];
                    Chunk::hc(bb, L.hcf_norm, L.hcf_di, L.hcf_up, hlen[h], cxn_on());
                    if (c == 0) mark("hc");
                    Chunk::route(bb, L, hlen[h]);
                    Chunk::group(bb, L, hlen[h]);
                    if (c == 0) mark("route + group");
                    Chunk::experts(bb, L, hlen[h]);
                    if (c == 0) mark("experts");
                    Chunk::shared(bb, L, hlen[h]);
                    k_pf_moe_sum<<<dim3(N / 256, hlen[h]), 256, 0, bb.st>>>(bb.ye, bb.ysh, bb.part);
                    if (c == 0) mark("shared + sum");
                }
                send(h, hlen[h]);
            }
        }
        for (int h = 0; h < nh; ++h) {
            if (!hs) take(h, hlen[h]);
            else {
                take_own(h, hlen[h]);
                if (mtp) res_own(h, hlen[h]);
            }
        }
        if (mtp) {
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h)
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    Bufs& bb = b[c][h];   // (memb lies in the pool: copied when its phase starts)
                    CK(cudaMemcpyAsync(bb.memb, h_memb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                    Chunk::mtp_kv(bb, en.k[c], hlen[h]);
                    if (c == 0) mark("mtp cache");
                }
            for (int c = 0; c < 2; ++c) {   // set s's rows are free only now
                CK(cudaSetDevice(en.k[c].dev));
                CK(cudaEventRecord(cp[s][c], en.k[c].st));
            }
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(fin[s][c], en.k[c].st));
        }
    }
    // ids[0..n) at positions pos0.. (Engine::hist must hold pos0 tokens; with mtp ids[n] must exist). done(k): k tokens read so
    // far, called once a chunk is done (the next one queued by then); false stops after the chunks queued. Returns false then
    bool read(const int* ids, int n, int pos0, const std::function<bool(int)>& done = {}) {
        if ((int) en.hist.size() != pos0) throw std::runtime_error("q4e-pf: the prompt does not start at the conversation's end");
        if (pos0 + n + 1 > MAXPOS) throw std::runtime_error("q4e-pf: past the KV's positions");
        ReadPower::Hold power_hold(n);   // Q4E_READ_POWER: the higher limit while a long read runs
        // the read's attention over the identity's rows only with Q4E_PF_KID=1 (6 Dec: QSA's attention at 36k took 86.2 us a token
        // that way against 75.2 over the staged segments); the windows read them either way
        static const bool kid_on = [] { const char* e = std::getenv("Q4E_PF_KID"); return e && std::string(e) == "1"; }();
        kid = kid_on && en.kv_ident();
        struct Timed {   // Q4E_PF_TIMING=1: card 0's pieces of this read on stderr (a sync a chunk: a little slower)
            Reader& r;
            int n, pos0;
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            ~Timed() {
                if (!r.timing) return;
                g_mark = nullptr;
                double tot = 0;
                for (auto& p : r.prof) tot += p.second;
                std::fprintf(stderr, "q4e: read %d tokens at %d in %.2f s, card 0 (ms, us a token, %%):", n, pos0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                for (auto& p : r.prof) std::fprintf(stderr, " | %s %.0f %.1f %.1f", p.first.c_str(), p.second, 1e3 * p.second / n, 100 * p.second / tot);
                if (r.cov_n && r.cov_vis > 0) {
                    unsigned long long cn = 0;
                    CK(cudaMemcpy(&cn, r.cov_n, 8, cudaMemcpyDeviceToHost));
                    std::fprintf(stderr, " | picked blocks %.1f %% of the visible", 100.0 * cn / r.cov_vis);
                    CK(cudaMemset(r.cov_n, 0, 8));
                    r.cov_vis = 0;
                }
                std::fputc('\n', stderr);
            }
        } timed{*this, n, pos0};
        if (timing) {
            prof.clear();
            g_mark = [this](const char* name) { mark(name); };
            g_mark_st = en.k[0].st;
        }
        d2_from = std::max(pos0, pos0 + n - D2WIN);
        int prev = -1, ps = 0;   // the chunk before: its end (tokens), its set
        // pin='s prefix end inside this read (pin=): the chunk that would cross it ends there and a point is taken there
        // (Strata's checkpoint at the boundary); -1: this read does not pass it
        const int pe = en.pin_boundary(ids, n, pos0), qe = en.ask_boundary(ids, n, pos0);   // (qe: the last question's beginning, in the same way)
        for (int i = 0; i < n;) {
            int T = std::min(TM, n - i);
            for (const int e : {pe, qe})
                if (e > 0 && pos0 + i < e && e < pos0 + i + T) T = e - (pos0 + i);
            const int s = nchunk & 1;
            chunk(ids + i, T, pos0 + i);
            const bool pin = pe > 0 && pos0 + i + T == pe;   // a point at pin='s boundary, or where one is due
            if (pin || pos0 + i + T == qe || en.ckpt_due(pos0 + i, pos0 + i + T, pos0 + n)) en.save_point(pin);
            collect();
            i += T;
            if (prev >= 0) {
                for (int c = 0; c < 2; ++c) CK(cudaEventSynchronize(fin[ps][c]));
                if (done && !done(prev)) {
                    en.sync();
                    return false;
                }
            }
            prev = i, ps = s;
        }
        if (en.d2) en.d2->prompt(d2_from, en.hist);
        en.sync();
        if (done) done(n);
        return true;
    }
};

}  // namespace pf
}  // namespace q4e
#ifdef Q4E_G3
#include "q4e_pf_own.cuh"
#endif
namespace q4e {
namespace pf {

// Q4E_PF_SWEEP's settings, joined by +: gN Q4E_PF_G3, rN Q4E_PF_RD, oN Q4E_PF_OWN, uN / dN g_t8gu / g_t8dn, sN g_sgt, hN g_two, wN g_ownmin, a bare N: gN
inline void set_knobs(const std::string& v) {
    std::stringstream ss(v);
    for (std::string w; std::getline(ss, w, '+');) {
        if (w.empty()) continue;
        const char k = w[0];
        const int n = std::atoi(w.c_str() + (k >= '0' && k <= '9' ? 0 : 1));
#ifdef Q4E_G3
        if (k == 'r') g_rd = n;
        else if (k == 'o') g_own = std::max(10, std::min(90, n));
        else if (k == 'u') g_t8gu = n;
        else if (k == 'd') g_t8dn = n;
        else if (k == 's') g_sgt = n;
        else if (k == 'h') g_two = n;
        else if (k == 'w') g_ownmin = n;
        else g_g3 = n & 7;
#else
        (void) k, (void) n;
#endif
    }
}
// Q4E_PF=0: no chunks (the windows read every prompt); Q4E_PF_MIN: the fewest tokens before the last one that go in chunks;
// Q4E_PF_CHUNK: a chunk's tokens; without it the largest of 4096 / 3072 / 2048 that leaves Q4E_PF_KEEP_MIB (400) free on both
// cards (5 Dec, 36k read: 1,507 / 1,585 / 1,618 tok/s at 2048 / 3072 / 4096); slots: 2048, the memory goes to the slots
inline Reader* make_reader(Engine& en, bool mtp, bool slots = false) {
    const char* v = std::getenv("Q4E_PF");
    if (v && std::string(v) == "0") return nullptr;
    if (const char* e = std::getenv("Q4E_PF_QG")) g_qg = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("Q4E_PF_QK")) g_qk = std::max(1, std::atoi(e));
#ifdef Q4E_TITAN
    if (const char* e = std::getenv("Q4E_PF_CFG")) g_cfg = std::max(1, std::min(3, std::atoi(e)));   // the dense tile shape
#endif
#ifdef Q4E_G3
    if (const char* e = std::getenv("Q4E_PF_G3")) g_g3 = std::atoi(e) & 7;
#endif
#ifdef Q4E_G3
    if (const char* e = std::getenv("Q4E_PF_RD")) g_rd = std::atoi(e) & RD_ALL;
    else   // checked with UD-Q4_K_XL's expert types, and Q4_K for down (stomym, Agnes 3.1 Flash's Q4_K_M on two P100: the same bits in 61 prompts of up to 38,000 tokens, read 13 %
           // faster; #148): a model with others (UD-Q3_K_XL, UD-Q5_K_XL) keeps the read from before (Q4E_PF_RD=63 to try it there)
        for (const Layer& L : en.k[0].L)
            if ((L.gu_type != T_Q4_K && L.gu_type != T_Q5_K) || (L.d_type != T_Q4_K && L.d_type != T_Q5_K && L.d_type != T_Q6_K && L.d_type != T_Q6_KX)) g_rd = 0;
    if (const char* e = std::getenv("Q4E_PF_OWN")) g_own = std::max(10, std::min(90, std::atoi(e)));
    if (const char* e = std::getenv("Q4E_PF_KNOBS")) set_knobs(e);   // (Q4E_PF_SWEEP's form)
    if (g_rd != RD_ALL) std::fprintf(stderr, "q4e: Q4E_PF_RD=%d of %d: which of the read's shapes of 1 Jan 2027 are on (the same bits)\n", g_rd, RD_ALL);
#endif
    if (const char* e = std::getenv("Q4E_PF_MBT")) g_mbt = std::atoi(e) == 16 || std::atoi(e) == 64 ? std::atoi(e) : 32;   // expert tile slots
#ifdef Q4E_TITAN
    if (titan_pf32() && titan_moe_shape()) g_mbt = titan_moe_shape() == 3 ? 8 : 16;   // the f32 tiles' slots
#endif
#if Q4E_F32
    if (g_mbt == 16) {   // 256 f32 rows x 16 slots would take 69 KB of shared memory (48 KB a block at most)
        g_mbt = 32;
        std::fprintf(stderr, "q4e: Q4E_PF_MBT=16 on sm_61: expert tiles of 32 slots (f32 shared memory)\n");
    }
#endif
    size_t fr = SIZE_MAX, f0 = 0, t0 = 0;
    for (auto& kc : en.k) {
        CK(cudaSetDevice(kc.dev));
        CK(cudaMemGetInfo(&f0, &t0));
        fr = std::min(fr, f0);
    }
    const char* cv = std::getenv("Q4E_PF_CHUNK");
    // 256 .. 8192: a chunk under 128 tokens goes as one piece, larger than a half's buffers of a chunk under 245; k_kv_claim's lists
    // hold a half of 8192's blocks (6 Dec: no bounds before)
    int tm = cv ? std::min(8192, std::max(256, std::atoi(cv))) : 2048;
    if (!cv && !slots) {
        const size_t keep = (size_t) (std::getenv("Q4E_PF_KEEP_MIB") ? std::atoi(std::getenv("Q4E_PF_KEEP_MIB")) : 400) << 20;
        for (int c : {4096, 3072})
            if (Bufs::card_bytes((c + 1) / 2 + 4, mtp) + keep < fr) { tm = c; break; }
    }
    const char* mv = std::getenv("Q4E_PF_MIN");
    en.pf_min = mv ? std::max(1, std::atoi(mv)) : 32;
    CK(cudaSetDevice(en.k[0].dev));
    CK(cudaMemGetInfo(&f0, &t0));
    Reader* r = new Reader(en, tm, mtp);
    if (const char* e = std::getenv("Q4E_PF_TIMING")) r->timing = std::string(e) == "1";
    size_t f1 = 0;
    CK(cudaSetDevice(en.k[0].dev));
    CK(cudaMemGetInfo(&f1, &t0));
    std::fprintf(stderr, "q4e: prompts of %d+ tokens in chunks of %d%s (%.2f GB a card, %.2f GB left)%s\n", en.pf_min + 1, tm,
                 cv ? "" : slots ? " (the slots take the memory)" : " (by the free memory)", (f0 - f1) / 1e9, f1 / 1e9, mtp ? ", the MTP layer's cache too" : "");
    if (Reader::hcsplit())
        std::fprintf(stderr, "q4e: Q4E_PF_HCSPLIT=%d: the read's mixers over each card's own rows (after PLE layer %d)\n", Reader::hcsplit(), r->ple_last);
    if (Reader::xhalf())
        std::fprintf(stderr, Reader::hcsplit() ? "q4e: Q4E_PF_XHALF=%d: the read's exchanges of the own rows in f16\n"
                                               : "q4e: Q4E_PF_XHALF=%d has no effect without Q4E_PF_HCSPLIT\n", Reader::xhalf());
    return r;
}

}  // namespace pf
}  // namespace q4e
