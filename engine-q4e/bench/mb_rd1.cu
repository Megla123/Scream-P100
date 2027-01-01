// mb_rd1.cu (1 Jan 2027): the read's reshaped kernels (q4e_pf2.cuh) against the ones they stand for, on one card, bit for bit and by time under load:
//   mb_rd1 CARD gdn    [SECONDS]   the recurrence alone, and a layer's GDN part of both halves as the reader queues it (the recurrence on its own stream)
//   mb_rd1 CARD conv   [SECONDS]   k_pf_gdn_conv
//   mb_rd1 CARD sgemm  [SECONDS]   the router, PLE's two matrices, the indexer's (k_pf_sgemm / k_pf_sg), alone
//   mb_rd1 CARD moe    [SECONDS]   the experts' launches with their idle tiles between the rows' and at the end
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_rd1 mb_rd1.cu -ldl
#include "nvml_dl.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "q4e_pf.cuh"
#include "q4e_g3.cuh"
#include "q4e_pf2.cuh"

using namespace q4e;
using namespace q4e::pf;
#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)
static cudaStream_t st, gs;
static NvmlDl g_nv;
static unsigned cdiv(int a, int b) { return (unsigned) ((a + b - 1) / b); }
static double secs = 1.5;
static std::mt19937 rng(3);
static std::normal_distribution<float> nd(0.f, 1.f);
template <class T> T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> T* mk(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static std::vector<float> normal(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = s * nd(rng);
    return v;
}
static void quiet() {
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(gs));
}
// ms a call under load (past the first 0.5 s), the clock and the watts
static double timed(const char* nm, const std::function<void()>& f) {
    quiet();
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto a = now();
    f();
    quiet();
    const double one = std::chrono::duration<double>(now() - a).count();
    const int per = std::max(1, (int) (0.1 / one));
    double t = 0, t2 = 0, clk = 0, pw = 0;
    int n2 = 0, nc = 0;
    while (t < secs) {
        a = now();
        for (int i = 0; i < per; ++i) f();
        const double c = g_nv.mhz(), w = g_nv.watts();
        quiet();
        const double d = std::chrono::duration<double>(now() - a).count();
        t += d;
        if (t > 0.5) t2 += d, n2 += per, clk += c, pw += w, ++nc;
    }
    const double us = 1e6 * t2 / n2;
    std::printf("%-58s %9.1f us  %4.0f MHz %4.0f W\n", nm, us, clk / nc, pw / nc);
    std::fflush(stdout);
    return us;
}
template <class T> static int differ(const std::vector<T>& a, const std::vector<T>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

int main(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    const std::string what = argc > 2 ? argv[2] : "gdn";
    if (argc > 3) secs = std::atof(argv[3]);
    CK(cudaSetDevice(card));
    char bus[32];
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, card));
    g_nv.open(bus);
    int least = 0, greatest = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithPriority(&gs, cudaStreamNonBlocking, greatest));
    const int T = 2048, LD = 6176;
    if (what == "gdn" || what == "conv") {
        // qkvz of two halves, the conv, the state; the Q8_0 matrices of qkvzba (6176 x 2048) and ssm_out (2048 x 2048)
        const int K = 2048;
        std::vector<int8_t> hq((size_t) LD * K);
        for (auto& v : hq) v = (int8_t) (rng() & 0xFF);
        std::vector<__half> hd(hq.size() / 32), hx((size_t) T * K);
        for (auto& v : hd) v = __float2half(0.0002f);
        for (auto& v : hx) v = __float2half(nd(rng));
        const int8_t* q = up(hq);
        const __half *d = up(hd), *x = up(hx);
        float* qkvz = up(normal((size_t) T * LD, 0.7f));
        float *cw = up(normal(4 * 4096, 0.4f)), *cst = up(normal(3 * 4096, 0.7f)), *dt = up(normal(16, 1.f)), *nw = up(normal(128, 1.f));
        std::vector<float> ha(16);
        for (auto& v : ha) v = -0.05f * std::fabs(nd(rng));
        float *sa = up(ha), *S = up(normal((size_t) 16 * 128 * 128, 0.05f)), *S0 = up(down(S, (size_t) 16 * 128 * 128));
        float *cy = mk<float>((size_t) T * 4096), *cy2 = mk<float>((size_t) T * 4096), *go = mk<float>((size_t) T * 2048), *yo = mk<float>((size_t) T * LD),
              *part = mk<float>((size_t) T * 2048);
        float2* gb = mk<float2>((size_t) T * 16);
        __half* gn = mk<__half>((size_t) T * 2048);
        const float EP = 1e-6f;
        auto conv = [&](float* y) { k_pf_gdn_conv<<<dim3(32, T), 128, 0, st>>>(qkvz, LD, cw, cst, y, EP); };
        conv(cy);
        k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, st>>>(qkvz, LD, dt, sa, gb, T);
        quiet();
        if (what == "conv") {
            const auto r0 = down(cy, (size_t) T * 4096);
            timed("k_pf_gdn_conv", [&] { conv(cy); });
            for (int t : {T, T - 5}) {
                CK(cudaMemset(cy2, 0, (size_t) T * 4096 * 4));
                k_pf_gdn_convs<8><<<dim3(32, cdiv(t, 8)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, t);
                quiet();
                auto a = down(cy2, (size_t) t * 4096);
                auto b = std::vector<float>(r0.begin(), r0.begin() + a.size());
                std::printf("convs<8> T %d: %d of %zu differ\n", t, differ(a, b), a.size());
                k_pf_gdn_convs<16><<<dim3(32, cdiv(t, 16)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, t);
                quiet();
                std::printf("convs<16> T %d: %d differ\n", t, differ(down(cy2, (size_t) t * 4096), b));
            }
            timed("k_pf_gdn_convs<4>", [&] { k_pf_gdn_convs<4><<<dim3(32, cdiv(T, 4)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, T); });
            timed("k_pf_gdn_convs<8>", [&] { k_pf_gdn_convs<8><<<dim3(32, cdiv(T, 8)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, T); });
            timed("k_pf_gdn_convs<16>", [&] { k_pf_gdn_convs<16><<<dim3(32, cdiv(T, 16)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, T); });
            return 0;
        }
        using Core = std::function<void(cudaStream_t)>;
        const Core c4 = [&](cudaStream_t s) { k_pf_gdn_core4<<<64, 128, 0, s>>>(S, cy, gb, go, T); };
        const Core q1 = [&](cudaStream_t s) { k_pf_gdn_coreq<1><<<64, 128, 0, s>>>(S, cy, gb, go, T); };
        const Core q2 = [&](cudaStream_t s) { k_pf_gdn_coreq<2><<<32, 256, 0, s>>>(S, cy, gb, go, T); };
        const Core q4 = [&](cudaStream_t s) { k_pf_gdn_coreq<4><<<16, 512, 0, s>>>(S, cy, gb, go, T); };
        std::vector<float> o0, s0;
        for (auto& p : std::vector<std::pair<const char*, const Core*>>{{"core4", &c4}, {"coreq<1>", &q1}, {"coreq<2>", &q2}, {"coreq<4>", &q4}}) {
            CK(cudaMemcpy(S, S0, (size_t) 16 * 128 * 128 * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(go, 0, (size_t) T * 2048 * 4));
            (*p.second)(st);
            quiet();
            auto o = down(go, (size_t) T * 2048), s = down(S, (size_t) 16 * 128 * 128);
            if (o0.empty()) o0 = o, s0 = s;
            std::printf("%-10s outputs differ %d, state %d (o[7] %g)\n", p.first, differ(o, o0), differ(s, s0), o[7]);
        }
        for (auto& p : std::vector<std::pair<const char*, const Core*>>{{"core4 alone", &c4}, {"coreq<2> alone", &q2}, {"coreq<4> alone", &q4}}) timed(p.first, [&] { (*p.second)(st); });
        // a layer's GDN part as the reader queues it: qkvzba + conv + gb of half 0, its recurrence on gs, the same of half 1, then each half's norm and ssm_out
        cudaEvent_t GA[2], GB[2];
        for (int h = 0; h < 2; ++h) {
            CK(cudaEventCreateWithFlags(&GA[h], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&GB[h], cudaEventDisableTiming));
        }
        using F = G3Dense<2048, 2048, 2048>;
        const Dense8 pq{q, d, 6144, K, K, x, K, T, yo, LD, 0, 1.f, 0, nullptr, 0}, po{q, d, 2048, K, K, gn, K, T, part, 2048, 0, 1.f, 0, nullptr, 0};
        auto layer = [&](const Core* c, bool sconv) {
            for (int h = 0; h < 2; ++h) {
                k_gemm3<Dense8, F, 256, 16, 8, 8, 1><<<dim3(48, 16), 256, 0, st>>>(pq);
                if (sconv) k_pf_gdn_convs<8><<<dim3(32, cdiv(T, 8)), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP, T);
                else k_pf_gdn_conv<<<dim3(32, T), 128, 0, st>>>(qkvz, LD, cw, cst, cy2, EP);
                k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, st>>>(qkvz, LD, dt, sa, gb, T);
                if (!c) continue;
                CK(cudaEventRecord(GA[h], st));
                CK(cudaStreamWaitEvent(gs, GA[h], 0));
                (*c)(gs);
                CK(cudaEventRecord(GB[h], gs));
            }
            for (int h = 0; h < 2; ++h) {
                if (c) CK(cudaStreamWaitEvent(st, GB[h], 0));
                k_pf_gdn_norm<<<dim3(16, T), 128, 0, st>>>(go, qkvz, LD, nw, gn, EP);
                k_gemm3<Dense8, F, 256, 16, 8, 8, 1><<<dim3(16, 16), 256, 0, st>>>(po);
            }
        };
        timed("layer without the recurrence", [&] { layer(nullptr, false); });
        timed("layer, core4 on the side", [&] { layer(&c4, false); });
        timed("layer, coreq<2>", [&] { layer(&q2, false); });
        timed("layer, coreq<4>", [&] { layer(&q4, false); });
        timed("layer, coreq<4>, convs<8>", [&] { layer(&q4, true); });
        timed("layer, coreq<2>, convs<8>", [&] { layer(&q2, true); });
        return 0;
    }
    if (what == "sgemm") {
        const int K = 2048;
        std::vector<float> hw = normal((size_t) 8192 * K, 0.02f);
        std::vector<uint16_t> hb(hw.size());
        for (size_t i = 0; i < hw.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &hw[i], 4);
            hb[i] = (uint16_t) (u >> 16);
            u &= 0xFFFF0000u;
            std::memcpy(&hw[i], &u, 4);
        }
        const float *wf = up(hw), *x = up(normal((size_t) T * K, 1.f));
        const uint16_t* wb = up(hb);
        float* y = mk<float>((size_t) T * 8192);
        auto cmp = [&](const char* nm, int M, int t, bool bf) {
            const size_t n = (size_t) t * M;
            CK(cudaMemset(y, 0, n * 4));
            const dim3 g(cdiv(M, 64), cdiv(t, 64));
            auto old = [&] {
                if (bf) k_pf_sgemm<uint16_t><<<g, 256, 0, st>>>(wb, M, K, x, K, t, y, M);
                else k_pf_sgemm<float><<<g, 256, 0, st>>>(wf, M, K, x, K, t, y, M);
            };
            old();
            quiet();
            const auto r0 = down(y, n);
            const double gm = (double) M * K * t / 1e6;
            double u = timed((std::string(nm) + " k_pf_sgemm").c_str(), old);
            std::printf("      %.0f GMAC/s\n", gm / u);
            auto one = [&](const char* k, auto tg, bool b16) {
                constexpr int TG = decltype(tg)::value;
                auto f = [&] {
                    const dim3 gg(cdiv(M, 64), cdiv(t, 8 * TG));
                    if (b16) k_pf_sg<uint16_t, TG><<<gg, 8 * TG, 0, st>>>(wb, M, K, x, K, t, y, M);
                    else k_pf_sg<float, TG><<<gg, 8 * TG, 0, st>>>(wf, M, K, x, K, t, y, M);
                };
                CK(cudaMemset(y, 0, n * 4));
                f();
                quiet();
                const int df = differ(down(y, n), r0);
                u = timed((std::string(nm) + " " + k).c_str(), f);
                std::printf("      %.0f GMAC/s, %d of %zu differ\n", gm / u, df, n);
            };
            one("k_pf_sg 64x64", std::integral_constant<int, 8>{}, bf);
            one("k_pf_sg 64x32", std::integral_constant<int, 4>{}, bf);
            if (!bf) one("k_pf_sg 64x64 bf16", std::integral_constant<int, 8>{}, true), one("k_pf_sg 64x32 bf16", std::integral_constant<int, 4>{}, true);
        };
        cmp("router 256, 1024 tokens", 256, 1024, false);
        cmp("router 256, 960 tokens", 256, 960, false);
        cmp("router 257, 2048 tokens", 257, 2048, false);
        cmp("PLE key 8192, 128", 8192, 128, true);
        cmp("PLE value 2048, 128", 2048, 128, true);
        cmp("PLE key 8192, 9", 8192, 9, true);
        cmp("idx_q 512, 2048", 512, 2048, true);
        cmp("idx_k 128, 2048", 128, 2048, true);
        timed("one row, 1024 tokens (4 blocks)", [&] { k_pf_sgrow<<<4, 256, 0, st>>>(wf, K, x, K, 1024, y, 1); });
        timed("one row, 1024 tokens (16 blocks)", [&] { k_pf_sgrow<<<16, 64, 0, st>>>(wf, K, x, K, 1024, y, 1); });
        return 0;
    }
    return 0;
}
