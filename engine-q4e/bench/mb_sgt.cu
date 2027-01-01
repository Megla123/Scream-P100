// mb_sgt.cu (1 Jan 2027): the read's small f32 products (the router over a card's own rows, the indexer's keys and queries) in tiles with fewer sums a thread: time a launch, the bits against
// k_pf_sgemm.   mb_sgt CARD [MS a variant]
#include <chrono>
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
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static unsigned cdiv(int a, int b) { return (unsigned) ((a + b - 1) / b); }
static cudaStream_t st;
static double msv = 60;
static double us(const std::function<void()>& f) {
    auto now = [] { return std::chrono::steady_clock::now(); };
    for (int i = 0; i < 5; ++i) f();
    CK(cudaStreamSynchronize(st));
    double t = 0;
    int n = 0;
    while (t < msv) {
        const auto a = now();
        for (int i = 0; i < 20; ++i) f();
        CK(cudaStreamSynchronize(st));
        t += std::chrono::duration<double, std::milli>(now() - a).count(), n += 20;
    }
    return 1e3 * t / n;
}
int main(int argc, char** argv) {
    CK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    if (argc > 2) msv = std::atof(argv[2]);
    CK(cudaStreamCreate(&st));
    constexpr int K = 2048, TMX = 1100;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hw((size_t) 512 * K), hx((size_t) TMX * K);
    for (auto& v : hw) v = nd(rng) * 0.03f;
    for (auto& v : hx) v = nd(rng);
    std::vector<uint16_t> hb(hw.size());
    for (size_t i = 0; i < hw.size(); ++i) { uint32_t u; std::memcpy(&u, &hw[i], 4); hb[i] = (uint16_t) (u >> 16); }
    float *wf, *x, *y, *y0;
    uint16_t* wb;
    CK(cudaMalloc(&wf, hw.size() * 4)); CK(cudaMalloc(&wb, hb.size() * 2)); CK(cudaMalloc(&x, hx.size() * 4)); CK(cudaMalloc(&y, (size_t) TMX * 512 * 4)); CK(cudaMalloc(&y0, (size_t) TMX * 512 * 4));
    CK(cudaMemcpy(wf, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(wb, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    struct Prod { const char* name; int M; bool bf; };
    for (const Prod& s : {Prod{"router 256, f32", 256, false}, Prod{"keys 128, bf16", 128, true}, Prod{"queries 512, bf16", 512, true}})
        for (int T : {17, 25, 34, 50, 75, 100, 128, 150, 200, 250, 350, 500, 700, 1000}) {
            std::vector<float> a((size_t) T * s.M), b(a.size());
            const dim3 g0(cdiv(s.M, 64), cdiv(T, 64));
            auto old = [&] { if (s.bf) k_pf_sgemm<uint16_t><<<g0, 256, 0, st>>>(wb, s.M, K, x, K, T, y0, s.M); else k_pf_sgemm<float><<<g0, 256, 0, st>>>(wf, s.M, K, x, K, T, y0, s.M); };
            old();
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost));
            std::printf("%-18s T %4d: 64x64 %6.1f", s.name, T, us(old));
            auto shape = [&](auto rg, auto tg, auto sr, auto sst) {
                constexpr int RG = decltype(rg)::value, TG = decltype(tg)::value, SR = decltype(sr)::value, ST = decltype(sst)::value;
                const dim3 g(cdiv(s.M, RG * SR), cdiv(T, TG * ST));
                auto f = [&] {
                    if (s.bf) k_pf_sgt<uint16_t, RG, TG, SR, ST><<<g, RG * TG, 0, st>>>(wb, s.M, K, x, K, T, y, s.M);
                    else k_pf_sgt<float, RG, TG, SR, ST><<<g, RG * TG, 0, st>>>(wf, s.M, K, x, K, T, y, s.M);
                };
                CK(cudaMemset(y, 0xFF, a.size() * 4));
                f();
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost));
                std::printf(" | %dx%d/%dx%d %5.1f%s", RG * SR, TG * ST, SR, ST, us(f), std::memcmp(a.data(), b.data(), a.size() * 4) ? " WRONG" : "");
            };
#define C(n) std::integral_constant<int, n>{}
            shape(C(4), C(8), C(4), C(4));
            shape(C(8), C(4), C(4), C(4));
            shape(C(8), C(4), C(2), C(4));
            shape(C(8), C(4), C(4), C(2));
            shape(C(4), C(8), C(4), C(2));
            shape(C(4), C(8), C(2), C(4));
            shape(C(8), C(4), C(2), C(2));
            shape(C(4), C(8), C(2), C(2));
            shape(C(8), C(4), C(1), C(2));
            std::printf("\n");
            std::fflush(stdout);
        }
}
