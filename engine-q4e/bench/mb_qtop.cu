// mb_qtop.cu OUT.BIN X.BIN (1 Jan 2027): k_q_head's TOP (a sampled reply's best words, q4e_head.cuh) against all logits (k_w_head_n) and k_top_rows over them, on the file's own output matrix and the
// inputs of a real run (Q4E_XDUMP; records of T, x [T][2048], the draft head's x [T][2048]). One card (its peer is itself). Every list: the logits' own bits, all words at least as large as its smallest
#include <algorithm>
#include <cstring>
#include <cuda_fp16.h>
#include <string>
#include <type_traits>
#ifndef T_ONLY
#define T_ONLY 3
#endif
#define QH_COUNT
#include "mb_chain_fw.hpp"
#include "q4e_head.cuh"
#include "q4e_head_col.h"
#include "q4e_top.cuh"
static std::vector<char> rd(const char* p) {
    FILE* f = std::fopen(p, "rb");
    if (!f) { std::perror(p); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    std::vector<char> v(std::ftell(f));
    std::rewind(f);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) std::exit(1);
    std::fclose(f);
    return v;
}
int main(int argc, char** argv) {
    constexpr int T = T_ONLY, V = 248320, M = V / 2;
    Bench B;
    B.init();
    const auto o = rd(argv[1]), xb = rd(argv[2]);
    std::vector<uint8_t> half((size_t) M * 8 * Q6K_SB);   // (the file's superblocks have 210 bytes, the engine's Q6K_SB)
    for (size_t s = 0; s < (size_t) M * 8; ++s) std::memcpy(&half[s * Q6K_SB], &o[s * 210], 210);
    const uint8_t* W = up(half);
    uint32_t* P;
    float4* se;
    const size_t np = (size_t) (M + QH_G - 1) / QH_G * QH_G * 1024;
    CK(cudaMalloc(&P, np)); CK(cudaMalloc(&se, (size_t) M * 16 + 2048 * 4)); CK(cudaMemset(P, 0, np));
    std::vector<float> cv(2048, 1.f), civ(2048, 1.f);
    if (argc < 4) for (int i = 0; i < 2048; ++i) cv[i] = std::exp2((QH_COL[i] - 128) / 16.f), civ[i] = 1.f / cv[i];   // (a third argument: all 1, the bound before)
    CK(cudaMemcpy(se + M, civ.data(), 2048 * 4, cudaMemcpyHostToDevice));
    k_qh_pack<4><<<M, 64, 0, B.st>>>(W, M, P, se, nullptr, 0, -1, up(cv)); CK(cudaStreamSynchronize(B.st));
    std::vector<float> x;
    for (size_t p = 0; p < xb.size();) {
        int t;
        std::memcpy(&t, &xb[p], 4);
        const float* f = (const float*) &xb[p + 4];
        x.insert(x.end(), f, f + (size_t) t * N);
        p += 4 + (size_t) 8 * t * N;
    }
    const int nw = (int) (x.size() / N / T);
    const float* X = up(x);
    float *Y = dz<float>((size_t) T * M), *o1 = dz<float>(48), *o2 = dz<float>(48), *hx = dz<float>(T * N);
    unsigned long long *b1 = dz<unsigned long long>(16), *b2 = dz<unsigned long long>(16), *tl = dz<unsigned long long>(5 * 256), *tr = dz<unsigned long long>((size_t) T * 61 * 64);
    unsigned *d1 = dz<unsigned>(1), *d2 = dz<unsigned>(1);
    const int* pos = up(std::vector<int>{100});
    const float gcut = std::getenv("CUT") ? (float) std::atof(std::getenv("CUT")) : 0.f;
    const NoiseKey* nk = up(std::vector<NoiseKey>{NoiseKey{1.f, 12345u, 678u, gcut}});
    unsigned* w = dz<unsigned>(2 * QH_GR * QH_T * QH_NB, 0xFF);
    unsigned* mf = dz<unsigned>(64);
    float* sm = dz<float>(16);
    unsigned* mn = dz<unsigned>(2 * QH_GR * QH_T, 0xFF);
    const QhWords ws{w, mf, mf + 60, sm, 0u, mn, mn};
    const dim3 g(56, 1);
    auto now = [&](int i) { k_w_head_n<T><<<g, 640, (size_t) T * (N / 64) * 68 * 4, B.st>>>(W, X + (size_t) i * T * N, N, Y, M, M, 0, o1, b1, d1, pos, nk); };
    auto top = [&](int) { k_top_rows<<<dim3((M + 2047) / 2048, T), 1024, 0, B.st>>>(Y, M, 0, nullptr, 64, tr); };

    const std::pair<int, float> what[] = {{0, 0.f}, {20, INFINITY}, {20, 10.f}, {20, 8.f}, {20, 7.f}, {20, 6.f}, {20, 5.f}, {36, 10.1f}, {36, 7.1f}, {36, 6.1f}};
    for (const auto& [k, dist] : what) {
        const int cap = k <= 24 ? 95 : 255;
        const QhTop tp{tl, (unsigned*) (sm + 8), k, cap, dist};
        auto neu = [&](int i) {
            const float* q = X + (size_t) i * T * N;
            if (k) k_q_head<T, false, true><<<g, QH_W * 32, QhShape<T, false>::SM, B.st>>>(P, se, W, M, 0, q, o2, hx, ws, b2, d2, pos, nk, tp);
            else k_q_head<T, false><<<g, QH_W * 32, QhShape<T, false>::SM, B.st>>>(P, se, W, M, 0, q, o2, hx, ws, b2, d2, pos, nk, tp);
        };
        int bad = 0, many = 0, few = 0, won = 0, rows = 0;
        unsigned was = down(mf + 56, 1)[0];
        std::vector<unsigned> left, len;
        for (int i = 0; i < nw; i += std::max(1, nw / 400)) {
            neu(i);
            CK(cudaStreamSynchronize(B.st));
            const unsigned n = down(mf + 56, 1)[0];
            left.push_back(n - was), was = n;
            if (!k) continue;
            now(i);
            CK(cudaStreamSynchronize(B.st));
            const auto y = down(Y, (size_t) T * M);
            const auto l = down(tl, (size_t) T * (cap + 1));
            const auto a = down(o2, 2 * T);
            for (int t = 0; t < T; ++t, ++rows) {
                const unsigned long long* q = &l[(size_t) t * (cap + 1)];
                const int c = (int) (unsigned) q[0];
                const unsigned lu = (unsigned) (q[0] >> 32);
                float lowest, bv = -INFINITY;   // L: every word of at least this value must be in the list
                std::memcpy(&lowest, &lu, 4);
                len.push_back((unsigned) c);
                if (c > cap) { ++many; continue; }
                {   // and it must not be higher than the row's k-th word (the peer is the card itself: the k / 2-th twice) or the best less d
                    std::vector<float> s(&y[(size_t) t * M], &y[(size_t) t * M] + M);
                    std::partial_sort(s.begin(), s.begin() + k, s.end(), std::greater<float>());
                    few += lowest > std::max(s[(k + 1) / 2 - 1], s[0] - dist);
                }
                int bi = -1;
                const NoiseRow z = noise_row(NoiseKey{1.f, 12345u, 678u, 0.f}, 100 + t + 1);
                const float ym = *std::max_element(&y[(size_t) t * M], &y[(size_t) t * M] + M);
                std::vector<int> ids;
                for (int j = 1; j <= c; ++j) {
                    const float v = top_value(q[j]);
                    const int id = top_id(q[j]);
                    ids.push_back(id);
                    if (id < 0 || id >= M || std::memcmp(&v, &y[(size_t) t * M + id], 4)) ++bad;
                    bad += v < lowest;
                    const float s = v + (float) gumbel_host(z, id);
                    if (s > bv && (gcut <= 0.f || v >= ym - gcut)) bv = s, bi = id;
                }
                std::sort(ids.begin(), ids.end());
                if (std::unique(ids.begin(), ids.end()) != ids.end()) ++bad;
                int all = 0;
                for (int r = 0; r < M; ++r) all += y[(size_t) t * M + r] >= lowest;
                bad += all != c;
                int ix;
                std::memcpy(&ix, &a[2 * t + 1], 4);
                won += ix == bi;
            }
        }
        std::sort(left.begin(), left.end());
        std::sort(len.begin(), len.end());
        auto pc = [](const std::vector<unsigned>& v, double p) { return v.empty() ? 0u : v[(size_t) (p * (v.size() - 1))]; };
        float a[2], b[2], c[2];
        int i = 0, j = 0;
        B.time([&] { now((i += 7) % nw); }, a[0], a[1]);
        B.time([&] { top(0); }, c[0], c[1]);
        B.time([&] { neu((j += 7) % nw); }, b[0], b[1]);
        std::printf("T %d k %3d d %4.1f: %d rows, %d WRONG, %d too long, %d L TOO HIGH, winner the same %d; rows left over: median %u, 90 %% %u, 99 %% %u, most %u; a list: median %u, 99 %% %u, most %u\n", T, k, dist, rows, bad, many,
                    few, won, pc(left, .5), pc(left, .9), pc(left, .99), pc(left, 1), pc(len, .5), pc(len, .99), pc(len, 1));
        std::printf("    all logits %.1f (cold %.1f) + the best 64 %.1f (%.1f) us; two steps %.1f (cold %.1f) us\n", a[0], a[1], c[0], c[1], b[0], b[1]);
        std::fflush(stdout);
    }
    cudaFuncAttributes f;
    CK(cudaFuncGetAttributes(&f, k_q_head<T, false, true>));
    std::printf("TOP: %d registers, %d B spilled\n", f.numRegs, (int) f.localSizeBytes);
}
