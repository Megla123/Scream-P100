// cpu_same.cpp (31 Dec 2026): the processor's experts (src/m5n_cpu.cpp) without a card: random lists of 1 to 9 halves for 1 to 4 tokens each, latents of nine sizes (the tanh's polynomial, its
// table, its end; sums that are denormal; nothing), a hash over every number, then the time of a half. A build for AVX-512 and one for AVX2 (-DM5N_AVX2) must print the same hash
//   g++-13 -O3 -std=c++17 [-DM5N_AVX2] -o cpu_same bench/cpu_same.cpp src/m5n_cpu.cpp -lpthread && ./cpu_same CPU,CPU,.. 1800     (the first CPU is the caller's)
#include "../src/m5n_cpu.hpp"
#include <sched.h>
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace m5n;
constexpr size_t HALF = 1671168;
static double us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char** v) {
    if (!CpuExperts::supported()) return puts("not supported"), 1;
    std::vector<int> cpus;
    for (char* t = strtok(strdup(v[1]), ","); t; t = strtok(nullptr, ",")) cpus.push_back(atoi(t));
    const int nt = (int) cpus.size(), NX = 64, lists = atoi(v[2]);
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0], &s); sched_setaffinity(0, sizeof s, &s);
    std::vector<float> tab(CX_TAB);
    for (size_t i = 0; i < CX_TAB; ++i) { uint32_t b = CX_T0 + (uint32_t) i; float x; std::memcpy(&x, &b, 4); const float t = 16.f * tanhf(x / 16); tab[i] = t * t; }
    uint8_t* M = (uint8_t*) mmap(nullptr, NX * HALF, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> base(768);
    for (auto& x : base) x = nd(g);
    for (int e = 0; e < NX; ++e) {   // ~14 % of the units end above 0
        uint8_t* H = M + e * HALF;
        for (int r = 0; r < 2048; ++r) {
            const bool neg = g() % 100 < 74;
            for (int b = 0; b < 24; ++b) {
                for (int j = 0; j < 16; ++j) {
                    unsigned q = g(), lo = q & 15, hi = (q >> 4) & 15;
                    if (neg && (q >> 8) % 4 == 0) lo = (lo & 7) | (base[32 * b + j] > 0 ? 8 : 0), hi = (hi & 7) | (base[32 * b + j + 16] > 0 ? 8 : 0);
                    H[(r * 24 + b) * 16 + j] = (uint8_t) (lo | hi << 4);
                }
                H[786432 + r * 24 + b] = (uint8_t) (119 + g() % 4);
            }
        }
        for (size_t i = 0; i < 786432; i += 4) { const uint32_t x = g(); std::memcpy(H + 835584 + i, &x, 4); }
        for (int i = 0; i < 49152; ++i) H[835584 + 786432 + i] = (uint8_t) (112 + g() % 6);
    }
    alignas(64) static float lat[4 * 768], out[CX_RING * CX_MAXJ][768];
    CpuExperts X(cpus, nt, tab.data());
    uint64_t h = 1469598103934665603ull;
    size_t numbers = 0, nz = 0, top = 0;
    for (int l = 0; l < lists; ++l) {
        constexpr float SIZE[9] = {.1f, 1.f, 6.f, 40.f, 300.f, 5000.f, 1e-12f, 1e-30f, 0.f};
        const float size = SIZE[l % 9];
        for (int t = 0; t < 4; ++t) for (int i = 0; i < 768; ++i) lat[t * 768 + i] = size * (base[i] + .4f * nd(g));
        CpuJob jb[13];
        const int n = 1 + (int) (g() % 9);
        int row = 0;
        for (int j = 0; j < n; ++j) {
            jb[j].half = M + (size_t) (g() % NX) * HALF, jb[j].n = 1 + (int) (g() % 4);
            for (int i = 0; i < jb[j].n; ++i) jb[j].t[i] = (int) ((i + l) % 4), jb[j].row[i] = row++;
        }
        const int r = X.start(jb, n, lat, 4, out[0]);
        X.finish();
        const uint32_t* p = (const uint32_t*) out[r * CX_MAXJ];
        for (int i = 0; i < row * 768; ++i) { h = (h ^ p[i]) * 1099511628211ull, nz += p[i] << 1 != 0; float f; memcpy(&f, p + i, 4); top += std::fabs(f) > 100; }
        numbers += (size_t) row * 768;
    }
    printf("%zu numbers (%zu not 0, %zu above 100), hash %016lx, redone %zu\n", numbers, nz, top, h, X.again.load());
    for (int t = 0; t < 4; ++t) for (int i = 0; i < 768; ++i) lat[t * 768 + i] = base[i] + .4f * nd(g);
    for (int k = 1; k <= 4; ++k) {   // one half for k tokens
        std::vector<double> d;
        for (int i = 0; i < 400; ++i) {
            CpuJob J; J.half = M + (size_t) (g() % NX) * HALF, J.n = k;
            for (int t = 0; t < k; ++t) J.t[t] = t, J.row[t] = t;
            const double t0 = us();
            X.start(&J, 1, lat, 4, out[0]); X.finish();
            d.push_back(us() - t0);
            const double w = us(); while (us() - w < 100) {}
        }
        std::sort(d.begin(), d.end());
        printf("  a half for %d token%s: %.1f us (90 %%: %.1f)\n", k, k > 1 ? "s" : "", d[200], d[360]);
    }
}
