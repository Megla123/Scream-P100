// mv_bench.cu: engine-nh's matrix x vector shapes (one P100's half of Nemotron Cascade 3) through every kernel variant, random Q8_0
// weights, rotated through copies (or random experts) so L2 never holds them. Prints us a call, GB/s, and the largest difference
// from k_mv3q<4,1> (the engine's v3 kernel). Usage: mv_bench [card]
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <random>
#include <functional>
#include <cuda_runtime.h>
#include "../src/nh_mv.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

struct Shape { const char* name; int R, K, picks, nexp, act, wts; double per_token; };   // per_token: calls a token

int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    const Shape shapes[] = {
        {"mamba in_proj", 5152, 2688, 1, 1, 0, 0, 23}, {"mamba out_proj", 2688, 2048, 1, 1, 0, 0, 23},
        {"attn q", 2048, 2688, 1, 1, 0, 0, 6},        {"attn k (v alike)", 128, 2688, 1, 1, 0, 0, 12},
        {"attn out", 2688, 2048, 1, 1, 0, 0, 6},      {"experts up x6", 928, 2688, 6, 128, 1, 0, 23},
        {"experts down x6", 2688, 928, 6, 128, 0, 1, 23}, {"shared up", 1856, 2688, 1, 1, 1, 0, 23},
        {"shared down", 2688, 1856, 1, 1, 0, 0, 23},  {"head (half vocab)", 65536, 2688, 1, 1, 0, 0, 1},
    };
    std::mt19937 rng(7);
    using Fn = std::function<void(const int8_t*, const uint16_t*, int, int, const float*, float*, int, const int*, const float*, int, int, int)>;
    struct Var { std::string name; Fn f; };
    std::vector<Var> vars;
#define MV3(R_, G_) vars.push_back({"mv3q<" #R_ "," #G_ ">", [](const int8_t* q, const uint16_t* s, int K, int R, const float* x, float* y, int act, const int* sel, const float* w, int xs, int ys, int np) { \
        k_mv3q<R_, G_><<<dim3((R + 8 * R_ - 1) / (8 * R_), np), 256>>>(q, s, K, R, x, y, act, sel, w, xs, ys); }});
#define MVR(L_, G_) vars.push_back({"mvr<" #L_ "," #G_ ">", [](const int8_t* q, const uint16_t* s, int K, int R, const float* x, float* y, int act, const int* sel, const float* w, int xs, int ys, int np) { \
        k_mvr<L_, G_><<<dim3((R + 256 / L_ - 1) / (256 / L_), np), 256>>>(q, s, K, R, x, y, act, sel, w, xs, ys); }});
    MV3(4, 1) MV3(2, 1) MV3(4, 2) MV3(2, 2) MV3(8, 1) MV3(1, 2) MV3(1, 4)
    MVR(1, 1) MVR(1, 2) MVR(1, 4) MVR(2, 1) MVR(2, 2) MVR(2, 4) MVR(4, 1) MVR(4, 2) MVR(4, 4) MVR(8, 1) MVR(8, 2) MVR(8, 4) MVR(16, 2) MVR(16, 4)

    float *x, *y, *yref, *wts; int* sel;
    CK(cudaMalloc(&x, 6 * 2688 * 4)); CK(cudaMalloc(&y, 6 * 65536 * 4)); CK(cudaMalloc(&yref, 6 * 65536 * 4)); CK(cudaMalloc(&wts, 64));
    { std::vector<float> h(6 * 2688); std::normal_distribution<float> nd(0, 1); for (auto& v : h) v = nd(rng); CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
      float w6[6] = {0.6f, 0.5f, 0.4f, 0.4f, 0.3f, 0.3f}; CK(cudaMemcpy(wts, w6, 24, cudaMemcpyHostToDevice)); }
    const int NSEL = 512;   // sets of 6 experts, rotated
    CK(cudaMalloc(&sel, NSEL * 6 * 4));
    { std::vector<int> h(NSEL * 6); for (int i = 0; i < NSEL; ++i) for (int k = 0; k < 6; ++k) h[i * 6 + k] = (int) (rng() % 128); CK(cudaMemcpy(sel, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    std::printf("card %d; us a call / GB/s (weights + scales read); max |diff| vs mv3q<4,1> relative to max |ref|\n", dev);
    double best_total = 0, v3_total = 0;
    for (const Shape& sh : shapes) {
        const size_t mbytes = (size_t) sh.R * sh.K, sbytes = (size_t) sh.R * (sh.K / 32) * 2;
        const size_t one = (mbytes + sbytes) * sh.nexp;
        const int ncopy = sh.nexp > 1 ? 1 : (int) std::max<size_t>(1, (96u << 20) / one);
        int8_t* q; uint16_t* s;
        CK(cudaMalloc(&q, mbytes * sh.nexp * ncopy)); CK(cudaMalloc(&s, sbytes * sh.nexp * ncopy));
        { std::vector<int8_t> h(mbytes * sh.nexp * ncopy); for (auto& v : h) v = (int8_t) (rng() % 255 - 127); CK(cudaMemcpy(q, h.data(), h.size(), cudaMemcpyHostToDevice));
          std::vector<uint16_t> hs(sbytes / 2 * sh.nexp * ncopy); std::uniform_real_distribution<float> ud(0.001f, 0.02f);
          for (auto& v : hs) { __half hh = __float2half(ud(rng)); v = *(uint16_t*) &hh; } CK(cudaMemcpy(s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice)); }
        const int xs = sh.picks > 1 && sh.K == 928 ? 928 : 0, ys = sh.picks > 1 ? sh.R : 0;
        const double bytes = (double) (mbytes + sbytes) * sh.picks;
        std::printf("\n%s: %d x %d x %d picks, %.2f MB a call, %.0f calls a token\n", sh.name, sh.R, sh.K, sh.picks, bytes / 1e6, sh.per_token);
        std::vector<float> ref, out;
        double best_us = 1e30, v3_us = 0; std::string best;
        for (size_t vi = 0; vi < vars.size(); ++vi) {
            auto run = [&](int it) {
                const int c = it % ncopy;
                vars[vi].f(q + mbytes * sh.nexp * c, s + sbytes / 2 * sh.nexp * c, sh.K, sh.R, x, vi == 0 ? yref : y, sh.act,
                           sh.picks > 1 ? sel + (it % NSEL) * 6 : nullptr, sh.wts ? wts : nullptr, xs, ys, sh.picks);
            };
            run(0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            // correctness against variant 0 on the same inputs (iteration 0)
            const size_t ny = (size_t) sh.R * sh.picks;
            if (vi == 0) { ref.resize(ny); CK(cudaMemcpy(ref.data(), yref, ny * 4, cudaMemcpyDeviceToHost)); }
            out.resize(ny); CK(cudaMemcpy(out.data(), vi == 0 ? yref : y, ny * 4, cudaMemcpyDeviceToHost));
            double md = 0, mr = 0; for (size_t i = 0; i < ny; ++i) { md = std::max(md, (double) fabsf(out[i] - ref[i])); mr = std::max(mr, (double) fabsf(ref[i])); }
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            const int N = 300;
            for (int it = 1; it < 20; ++it) run(it);
            CK(cudaEventRecord(a));
            for (int it = 0; it < N; ++it) run(it + 20);
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            const double us = ms * 1000.0 / N;
            if (vi == 0) v3_us = us;
            if (us < best_us) { best_us = us; best = vars[vi].name; }
            std::printf("  %-12s %8.2f us %7.1f GB/s  diff %.1e\n", vars[vi].name.c_str(), us, bytes / us / 1e3, md / (mr + 1e-30));
        }
        std::printf("  best: %s %.2f us (v3 %.2f us): %.3f ms a token saved\n", best.c_str(), best_us, v3_us, (v3_us - best_us) * sh.per_token / 1000);
        best_total += best_us * sh.per_token; v3_total += v3_us * sh.per_token;
        CK(cudaFree(q)); CK(cudaFree(s));
    }
    std::printf("\nper token, matrices only: v3 %.3f ms, best of each shape %.3f ms\n", v3_total / 1000, best_total / 1000);
    return 0;
}
