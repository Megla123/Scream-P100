// mb_rd3.cu (1 Jan 2027): the read's kernels of q4e_pf2.cuh around the mixers, QSA's lists and a short piece's blocks, on one card: time a launch and the bits
// against the kernels they stand for.
//   mb_rd3 CARD [MS a variant]
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_rd3 mb_rd3.cu -ldl
#include <algorithm>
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
static cudaStream_t st;
static double msv = 150;
static std::mt19937 rng(5);
static std::normal_distribution<float> nd(0.f, 1.f);
template <class T> T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static double us(const std::function<void()>& f) {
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
static std::vector<float> randf(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = s * nd(rng);
    return v;
}

int main(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    if (argc > 2) msv = std::atof(argv[2]);
    CK(cudaSetDevice(card));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const float eps = 1e-6f;
    for (const int T : {25, 150, 1024}) {   // the mixer's first part
        const std::vector<float> hres = randf((size_t) T * D, 1.f), hli = randf((size_t) T * (LR + HC), 1.f), hp = randf((size_t) 4 * T * LR, 0.5f);
        std::vector<int8_t> hq((size_t) (LR + HC) * D);
        for (auto& x : hq) x = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<__half> hd((size_t) (LR + HC) * (D / 32));
        for (auto& x : hd) x = __float2half_rn(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
        float *r1 = up(hres), *r2 = up(hres), *a = up(randf((size_t) T * N, 0.3f)), *b = up(randf((size_t) T * N, 0.3f)), *w = up(randf(D, 1.f));
        float *l1 = up(hli), *l2 = up(hli), *l0 = up(hli), *full = up(randf((size_t) T * N, 0.f)), *p = up(hp), *ip = up(randf((size_t) T * 16, 0.f));
        float *s1 = up(randf((size_t) T * 32, 0.f)), *s2 = up(randf((size_t) T * 32, 0.f)), *rs1 = up(randf((size_t) T * HC, 0.f)), *rs2 = up(randf((size_t) T * HC, 0.f));
        const int8_t* q = up(hq);
        const __half* d = up(hd);
        __half *x1 = up(std::vector<__half>((size_t) T * D)), *x2 = up(std::vector<__half>((size_t) T * D)), *lo1 = up(std::vector<__half>((size_t) T * LR)),
               *lo2 = up(std::vector<__half>((size_t) T * LR));
        auto add = [&] { k_pf_add<<<128, 256, 0, st>>>(a, b, full, 0, (size_t) T * N); };
        auto cxn = [&] { k_pf_cxn<<<dim3(HC, T), 256, 0, st>>>(r1, full, l1, s1, w, x1, rs1, eps); };
        auto inj = [&] { k_pf_inject<<<(T + 1) / 2, 256, 0, st>>>(q, d, r1, w, rs1, l1, T); };
        auto lo = [&] { k_pf_lo<<<T, LR, 0, st>>>(p, (size_t) T * LR, l1, lo1); };
        auto cxi = [&] { k_pf_cxi<<<dim3(HC, T), 256, 0, st>>>(q, d, r2, a, b, w, l2, s2, x2, rs2, ip, eps); };
        auto lon = [&] { k_pf_lo2<<<T, LR, 0, st>>>(p, (size_t) T * LR, ip, l2, lo2); };
        add(), cxn(), inj(), lo(), cxi(), lon();
        std::printf("T %4d: differ: res %d, sqp %d, rs %d, xn %d, li %d, lo %d", T, differ(down(r1, (size_t) T * D), down(r2, (size_t) T * D)),
                    differ(down(s1, (size_t) T * 32), down(s2, (size_t) T * 32)), differ(down(rs1, (size_t) T * HC), down(rs2, (size_t) T * HC)),
                    differ(down(x1, (size_t) T * D), down(x2, (size_t) T * D)), differ(down(l1, (size_t) T * (LR + HC)), down(l2, (size_t) T * (LR + HC))),
                    differ(down(lo1, (size_t) T * LR), down(lo2, (size_t) T * LR)));
        // (the times: the residual grows from launch to launch, the work is the same)
        const double ta = us(add), tc = us(cxn), ti = us(inj), tl = us(lo), tn = us(cxi), tm = us(lon);
        std::printf(" | add %.1f + cxn %.1f + inject %.1f + lo %.1f = %.1f us; cxi %.1f + lo2 %.1f = %.1f us\n", ta, tc, ti, tl, ta + tc + ti + tl, tn, tm, tn + tm);
        for (void* v : {(void*) r1, (void*) r2, (void*) a, (void*) b, (void*) w, (void*) l1, (void*) l2, (void*) l0, (void*) full, (void*) p, (void*) ip, (void*) s1, (void*) s2,
                        (void*) rs1, (void*) rs2, (void*) q, (void*) d, (void*) x1, (void*) x2, (void*) lo1, (void*) lo2}) CK(cudaFree(v));
    }
    for (const int T : {50, 1025}) {   // QSA's lists: packed, opened again; the blocks of a piece at depth
        const int r0 = 70001, nb = (r0 + T + 3) / 4;
        std::vector<int> pl((size_t) T * QSA_PL, -7), pln(T);
        std::vector<int> all(nb - 2);
        for (int t = 0; t < T; ++t) {
            const int r = r0 + t, nv = (r + 1) >> 2;
            std::vector<char> in(nv, 0);
            for (int k = 0; k < QSA_TOP;) {
                const int j = t % 2 ? (int) (rng() % nv) : (int) (rng() % (nv / 8)) * 3;
                if (!in[j]) in[j] = 1, ++k;
            }
            int* o = &pl[(size_t) t * QSA_PL];
            for (int j = 0, i = 0; j < nv; ++j)
                if (in[j])
                    for (int m = 0; m < 4; ++m) o[i++] = 4 * j + m;
            const int nt = (r + 1) & 3;
            for (int m = 0; m < nt; ++m) o[4 * QSA_TOP + m] = r - nt + 1 + m;
            pln[t] = 4 * QSA_TOP + nt;
        }
        int *dp = up(pl), *dn = up(pln), *pk = up(std::vector<int>((size_t) T * QSA_TOP, 0)), *dp2 = up(std::vector<int>((size_t) T * QSA_PL, -7)),
            *dn2 = up(std::vector<int>(T, 0));
        auto pack = [&] { k_pf_sel_pack<<<T, 256, 0, st>>>(dp, pk); };
        auto open = [&] { k_pf_sel_open<<<T, 128, 0, st>>>(pk, r0, dp2, dn2); };
        pack(), open();
        std::printf("T %4d: lists differ %d, counts %d", T, differ(down(dp2, pl.size()), pl), differ(down(dn2, pln.size()), pln));
        std::printf(" | pack %.1f, open %.1f us\n", us(pack), us(open));
        // the blocks: a cache that holds a third of them
        std::vector<int> bt(nb, -1);
        for (int j = 0; j < nb; ++j)
            if (rng() % 3 == 0) bt[j] = (int) (rng() % 5617);
        constexpr int SB = QSA_SEG / 4;
        int *dbt = up(bt), *rt = up(std::vector<int>(nb, 1 << 30)), *list = up(std::vector<int>(SB, -1)), *cnt = up(std::vector<int>(1, -1));
        unsigned *need = up(std::vector<unsigned>(nb / 32 + 1, 0)), *need2 = up(std::vector<unsigned>(nb / 32 + 1, 0));
        auto cov0 = [&] { k_pf_cover<<<T, 256, 0, st>>>(dp, dn, QSA_PL, need2); };
        auto cov = [&] { CK(cudaMemsetAsync(need, 0, (nb / 32 + 1) * 4, st)); k_pf_cover4<<<T, 256, 0, st>>>(dp, dn, QSA_PL, need); };
        cov0(), cov();
        const auto nh = down(need, nb / 32 + 1);
        std::printf("        cover differs %d", differ(nh, down(need2, nb / 32 + 1)));
        int bad = 0, tot = 0, miss = 0;
        for (int s = 0; s * SB < nb; ++s) {
            const int n = std::min(SB, nb - s * SB);
            k_pf_miss<<<1, 1024, 0, st>>>(need + s * (SB / 32), n, dbt + s * SB, rt + s * SB, list, cnt);
            const auto hr = down(rt, nb), hl = down(list, SB), hc = down(cnt, 1);
            int k = 0;
            for (int j = 0; j < n; ++j) {
                const int g = s * SB + j;
                if (!(nh[g >> 5] >> (g & 31) & 1u)) continue;
                ++tot;
                if (bt[g] >= 0) bad += hr[g] != bt[g];
                else bad += hr[g] != -1 - k || hl[k] != j, ++k, ++miss;
            }
            bad += hc[0] != k;
        }
        const double tm = us([&] { k_pf_miss<<<1, 1024, 0, st>>>(need, std::min(SB, nb), dbt, rt, list, cnt); });
        std::printf(", places wrong %d of %d (%d to gather of %d blocks) | cover %.1f, miss %.1f us\n", bad, tot, miss, nb, us(cov), tm);
        for (void* v : {(void*) dp, (void*) dn, (void*) pk, (void*) dp2, (void*) dn2, (void*) dbt, (void*) rt, (void*) list, (void*) cnt, (void*) need, (void*) need2}) CK(cudaFree(v));
    }
    return 0;
}
