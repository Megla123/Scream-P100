// mb_rd2.cu (1 Jan 2027): the read's products over FEW tokens (short pieces, a card's own rows) in finer tiles, on one card: time a launch and the bits
// against the engine's tile of today.
//   mb_rd2 CARD sg|dense|up|exp [MS a variant]
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_rd2 mb_rd2.cu -ldl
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
static unsigned cdiv(int a, int b) { return (unsigned) ((a + b - 1) / b); }
static cudaStream_t st;
static double msv = 150;
static std::mt19937 rng(3);
static std::normal_distribution<float> nd(0.f, 1.f);
template <class T> T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static double us(const std::function<void()>& f) {   // us a launch, 20 in a row on the stream
    CK(cudaStreamSynchronize(st));
    auto now = [] { return std::chrono::steady_clock::now(); };
    double t = 0;
    int n = 0;
    for (int i = 0; i < 5; ++i) f();
    CK(cudaStreamSynchronize(st));
    while (t < msv) {
        const auto a = now();
        for (int i = 0; i < 20; ++i) f();
        CK(cudaStreamSynchronize(st));
        t += std::chrono::duration<double, std::milli>(now() - a).count(), n += 20;
    }
    return 1e3 * t / n;
}
template <class T> static int differ(const std::vector<T>& a, const std::vector<T>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
template <class T> struct Cmp {
    T* y;
    size_t n;
    std::vector<T> ref;
    std::string line;
    void run(const char* nm, const std::function<void()>& f) {
        CK(cudaMemset(y, 0, n * sizeof(T)));
        f();
        CK(cudaStreamSynchronize(st));
        const auto r = down(y, n);
        const double u = us(f);
        char b[96];
        if (ref.empty()) ref = r, std::snprintf(b, sizeof b, " %s %.0f", nm, u);
        else {
            const int d = differ(r, ref);
            if (d) std::snprintf(b, sizeof b, " | %s %.0f (%d DIFFER)", nm, u, d);
            else std::snprintf(b, sizeof b, " | %s %.0f", nm, u);
        }
        line += b;
    }
};

int main(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    const std::string what = argc > 2 ? argv[2] : "sg";
    if (argc > 3) msv = std::atof(argv[3]);
    CK(cudaSetDevice(card));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int TX = 2048;
    if (what == "sg") {
        const int K = 2048;
        std::vector<float> hw((size_t) 8192 * K), hx((size_t) TX * K);
        for (auto& v : hw) v = 0.02f * nd(rng);
        for (auto& v : hx) v = nd(rng);
        std::vector<uint16_t> hb(hw.size());
        for (size_t i = 0; i < hw.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &hw[i], 4);
            hb[i] = (uint16_t) (u >> 16), u &= 0xFFFF0000u;
            std::memcpy(&hw[i], &u, 4);
        }
        const float *wf = up(hw), *x = up(hx);
        const uint16_t* wb = up(hb);
        float* y = up(std::vector<float>((size_t) TX * 512 + 8192 * 130));
        struct S { const char* nm; int M; bool bf; std::vector<int> T; };
        for (const S& s : {S{"router 257 f32", 257, false, {25, 50, 150, 300, 480, 1024, 2048}}, S{"router 256 f32", 256, false, {25, 50, 150, 480, 960, 1024}},
                           S{"idx_q 512 bf16", 512, true, {50, 150, 300, 1000, 2048}}, S{"idx_k 128 bf16", 128, true, {50, 150, 300, 1000, 2048}},
                           S{"PLE key 8192 bf16", 8192, true, {9, 50, 128}}, S{"PLE value 2048 bf16", 2048, true, {9, 50, 128}}})
            for (int T : s.T) {
                Cmp<float> c{y, (size_t) T * s.M};
                auto go = [&](auto rg, auto tg) {
                    constexpr int RG = decltype(rg)::value, TG = decltype(tg)::value;
                    char nm[40];
                    std::snprintf(nm, sizeof nm, "%dx%d", 4 * RG, 4 * TG);
                    c.run(nm, [&] {
                        const dim3 g(cdiv(s.M, 4 * RG), cdiv(T, 4 * TG));
                        if (s.bf) k_pf_sgt<uint16_t, RG, TG><<<g, RG * TG, 0, st>>>(wb, s.M, K, x, K, T, y, s.M);
                        else k_pf_sgt<float, RG, TG><<<g, RG * TG, 0, st>>>(wf, s.M, K, x, K, T, y, s.M);
                    });
                };
                c.run("now", [&] {
                    const dim3 g(cdiv(s.M, 64), cdiv(T, 64));
                    if (s.bf) k_pf_sgemm<uint16_t><<<g, 256, 0, st>>>(wb, s.M, K, x, K, T, y, s.M);
                    else k_pf_sgemm<float><<<g, 256, 0, st>>>(wf, s.M, K, x, K, T, y, s.M);
                });
                using I4 = std::integral_constant<int, 4>;
                using I8 = std::integral_constant<int, 8>;
                using I16 = std::integral_constant<int, 16>;
                go(I16{}, I16{}), go(I8{}, I16{}), go(I16{}, I8{}), go(I8{}, I8{}), go(I16{}, I4{}), go(I8{}, I4{}), go(I4{}, I8{});
                std::printf("%-20s T %4d:%s\n", s.nm, T, c.line.c_str());
                std::fflush(stdout);
            }
        return 0;
    }
    if (what == "dense" || what == "up") {
        std::vector<int8_t> hq((size_t) 8192 * 2048);
        std::vector<__half> hd(hq.size() / 32), hx((size_t) TX * 8192);
        for (auto& v : hq) v = (int8_t) (rng() & 0xFF);
        for (auto& v : hd) v = __float2half(0.0002f * (1 + rng() % 8));
        for (auto& v : hx) v = __float2half(nd(rng));
        const int8_t* q = up(hq);
        const __half *d = up(hd), *x = up(hx);
        float* y = up(std::vector<float>((size_t) TX * 6176 + 65536));
        if (what == "up") {
            const float* res = up(std::vector<float>((size_t) TX * 8192 + 65536, 0.1f));
            __half* yh = up(std::vector<__half>((size_t) TX * 2048 + 65536));
            using F = G3Dense<256, 256, 256>;
            for (int T : {25, 50, 75, 150, 300, 500, 1000}) {
                const HcUp p{q, d, x, T, 256, res, res, res, y, yh};
                Cmp<float> c{y, (size_t) T * N};
                c.run("64x64", [&] { k_gemm3<HcUp, F, 128, 8, 8, 4, 1><<<dim3(128, cdiv(T, 64)), 128, 0, st>>>(p); });
                c.run("64x32", [&] { k_gemm3<HcUp, F, 128, 8, 8, 2, 1><<<dim3(128, cdiv(T, 32)), 128, 0, st>>>(p); });
                c.run("64x16", [&] { k_gemm3<HcUp, F, 128, 8, 8, 1, 1><<<dim3(128, cdiv(T, 16)), 128, 0, st>>>(p); });
                std::printf("up 8192x256 T %4d:%s\n", T, c.line.c_str());
                std::fflush(stdout);
            }
            return 0;
        }
        struct S { const char* nm; int M, K, ldw, ldx, sp; };
        auto one = [&](const S& s, auto f) {
            using F = decltype(f);
            for (int T : {25, 50, 100, 150, 300, 600, 1000}) {
                const Dense8 p{q, d, s.M, s.K, s.ldw, x, s.ldx, T, y, s.M, (size_t) T * s.M, 1.f, 0, nullptr, 0};
                Cmp<float> c{y, (size_t) T * s.M * s.sp};
                c.run("64x64", [&] { k_gemm3<Dense8, F, 128, 8, 8, 4, 1><<<dim3(cdiv(s.M, 64), cdiv(T, 64), s.sp), 128, 0, st>>>(p); });
                c.run("64x32", [&] { k_gemm3<Dense8, F, 128, 8, 8, 2, 1><<<dim3(cdiv(s.M, 64), cdiv(T, 32), s.sp), 128, 0, st>>>(p); });
                c.run("64x16", [&] { k_gemm3<Dense8, F, 128, 8, 8, 1, 1><<<dim3(cdiv(s.M, 64), cdiv(T, 16), s.sp), 128, 0, st>>>(p); });
                if (T >= 100) c.run("128x128", [&] { k_gemm3<Dense8, F, 256, 16, 8, 8, 1><<<dim3(cdiv(s.M, 128), cdiv(T, 128), s.sp), 256, 0, st>>>(p); });
                std::printf("%-22s T %4d:%s\n", s.nm, T, c.line.c_str());
                std::fflush(stdout);
            }
        };
        one(S{"qkvz 6176x2048", 6176, 2048, 2048, 2048, 1}, G3Dense<2048, 2048, 2048>{});
        one(S{"wqkv 4608x2048", 4608, 2048, 2048, 2048, 1}, G3Dense<2048, 2048, 2048>{});
        one(S{"ssm_out, wo 2048x2048", 2048, 2048, 2048, 2048, 1}, G3Dense<2048, 2048, 2048>{});
        one(S{"sh_gu 512x2048", 512, 2048, 2048, 2048, 1}, G3Dense<2048, 2048, 2048>{});
        one(S{"sh_down 2048x256", 2048, 256, 256, 256, 1}, G3Dense<256, 256, 256>{});
        one(S{"di 256x2048x4", 256, 2048, 8192, 8192, 4}, G3Dense<2048, 8192, 8192>{});
        return 0;
    }
    // experts: 256 of them, 8 T slots spread unevenly
    std::vector<float> wt(256);
    for (float& v : wt) v = std::exp(0.6f * nd(rng));
    std::discrete_distribution<int> pick(wt.begin(), wt.end());
    std::vector<__half> hx((size_t) TX * N), hh((size_t) TX * 8 * FFH);
    for (auto& v : hx) v = __float2half(nd(rng));
    for (auto& v : hh) v = __float2half(0.1f * nd(rng) * std::fabs(nd(rng)));
    const __half *x = up(hx), *hc = up(hh);
    const float* ws = up(std::vector<float>((size_t) TX * 8, 0.125f));
    __half* h = up(std::vector<__half>(hh.size()));
    float* y = up(std::vector<float>((size_t) TX * 8 * N));
    auto kq = [&](int B, size_t n, bool q6) {
        std::vector<uint8_t> v(B * n);
        for (size_t i = 0; i + 4 <= v.size(); i += 4) {
            const uint32_t r = rng();
            std::memcpy(&v[i], &r, 4);
        }
        if (!q6)
            for (size_t b = 0; b < n; ++b) {
                const __half d = __float2half(6e-5f), m = __float2half(5e-4f);
                std::memcpy(&v[b * B], &d, 2), std::memcpy(&v[b * B + 2], &m, 2);
            }
        return v;
    };
    struct Tl { const int4* t; const int* n; unsigned c; };
    auto all = [&](auto ty, const char* nm, bool isgu) {
        constexpr int TY = decltype(ty)::value;
        const int B = KSB<TY>::B;
        const size_t eb = isgu ? (size_t) 8 * B * FFH : TY == T_Q6_KX ? (size_t) N * 210 : (size_t) N * B;
        uint8_t *dg, *du = nullptr;
        if (isgu) dg = up(kq(B, (size_t) 256 * FFH * 8, false)), du = up(kq(B, (size_t) 256 * FFH * 8, false));
        else {
            auto w = kq(1, eb * 256, true);
            const __half d = __float2half(6e-5f), m = __float2half(5e-4f);
            for (size_t e = 0; e < 256; ++e)
                for (int r = 0; r < N; ++r) {
                    uint8_t* b = &w[e * eb];
                    if (TY == T_Q6_KX) std::memcpy(b + (size_t) N * Q6X_SB + 2 * r, &d, 2);
                    else std::memcpy(b + (size_t) r * B, &d, 2), std::memcpy(b + (size_t) r * B + 2, &m, 2);
                }
            dg = up(w);
        }
        for (int T : {25, 50, 100, 150, 300, 600, 1000, 2048}) {
            std::mt19937 r2(7);
            std::vector<std::vector<int>> ex(256);
            for (int t = 0; t < T; ++t) {
                std::vector<char> used(256, 0);
                for (int k = 0; k < 8;) {
                    const int e = pick(r2);
                    if (used[e]) continue;
                    used[e] = 1, ex[e].push_back(t * 8 + k), ++k;
                }
            }
            std::vector<int> list, off(256);
            for (int e = 0; e < 256; ++e) off[e] = (int) list.size(), list.insert(list.end(), ex[e].begin(), ex[e].end());
            const int* dl = up(list);
            auto tiles = [&](int bt) {
                std::vector<int4> t;
                for (int e = 0; e < 256; ++e)
                    for (int i = 0; i < (int) ex[e].size(); i += bt) t.push_back(make_int4(e, off[e] + i, std::min(bt, (int) ex[e].size() - i), 0));
                return Tl{up(t), up(std::vector<int>{(int) t.size()}), (unsigned) t.size()};
            };
            const Tl t32 = tiles(32), t16 = tiles(16), t8 = tiles(8);
            auto run = [&](auto& c, auto mk) {
                auto g = [&](const char* s, const Tl& t, auto nt, auto rg, auto tl, int rows) {
                    constexpr int NT = decltype(nt)::value, RG = decltype(rg)::value, TLN = decltype(tl)::value;
                    const auto p = mk(MoeTiles{dl, t.t, t.n, 1});
                    using P = std::remove_const_t<decltype(p)>;
                    c.run(s, [&] {
                        if constexpr (std::is_same<P, MoeGU<TY>>::value) k_gemm3<P, G3Exp<TY, true>, NT, RG, 8, TLN, 1><<<dim3(t.c, rows / (8 * RG)), NT, 0, st>>>(p);
                        else k_gemm3<P, G3Exp<TY, false>, NT, RG, 8, TLN, 1><<<dim3(t.c, rows / (8 * RG)), NT, 0, st>>>(p);
                    });
                };
                using i2 = std::integral_constant<int, 2>;
                using i4 = std::integral_constant<int, 4>;
                using i8 = std::integral_constant<int, 8>;
                using i16 = std::integral_constant<int, 16>;
                using i32 = std::integral_constant<int, 32>;
                using i64 = std::integral_constant<int, 64>;
                using i128 = std::integral_constant<int, 128>;
                const int R = isgu ? 512 : 2048;
                g("128x32/128", t32, i128{}, i16{}, i4{}, R);
                g("256x16/128", t16, i128{}, i32{}, i4{}, R);
                g("128x16/64", t16, i64{}, i16{}, i4{}, R);
                g("128x8/64", t8, i64{}, i16{}, i2{}, R);
                g("64x8/32", t8, i32{}, i8{}, i2{}, R);
            };
            if (isgu) {
                Cmp<__half> c{h, (size_t) T * 8 * FFH};
                run(c, [&](const MoeTiles& m) { return MoeGU<TY>{dg, du, (size_t) 8 * B, eb, m, x, N, h, 1.f}; });
                std::printf("%-10s T %4d (%u / %u / %u tiles):%s\n", nm, T, t32.c, t16.c, t8.c, c.line.c_str());
            } else {
                Cmp<float> c{y, (size_t) T * 8 * N};
                run(c, [&](const MoeTiles& m) { return MoeDown<TY>{dg, (size_t) B, eb, m, hc, ws, y, 1.f, FFH}; });
                std::printf("%-10s T %4d (%u / %u / %u tiles):%s\n", nm, T, t32.c, t16.c, t8.c, c.line.c_str());
            }
            std::fflush(stdout);
        }
    };
    all(std::integral_constant<int, T_Q4_K>{}, "gu Q4_K", true);
    all(std::integral_constant<int, T_Q5_K>{}, "gu Q5_K", true);
    all(std::integral_constant<int, T_Q5_K>{}, "down Q5_K", false);
    all(std::integral_constant<int, T_Q6_KX>{}, "down Q6_KX", false);
    return 0;
}
