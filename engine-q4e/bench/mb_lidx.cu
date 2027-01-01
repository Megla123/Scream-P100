// mb_lidx.cu [SC.BIN] (1 Jan 2027): the index's side chain of a window behind 2,051 positions (k_idx_kpq, k_idx_score_p, k_idx_selq) against q4e_long.cuh's two launches (k_l_score<T, false>, k_l_pick;
// Q4E_ON=lidx). T_ONLY tokens; the scores, the new keys and the lists must be the same bits. SC.BIN (Q4E_SCDUMP): the lists of real scores too
#include "mb_chain_fw.hpp"
#define LH_COUNT
#include "q4e_long.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
constexpr int MP = 65536, SCS = MP / 4;
int main(int argc, char** argv) {
    constexpr int T = T_ONLY; Bench B; B.init(); cudaStream_t st = B.st; { RotTab z{0, nullptr}; CK(cudaMemcpyToSymbol(c_rot, &z, sizeof z)); }
    show("k_l_score", T, k_l_score<T, false>, (LS_S + 1) * 32, 0); show("k_l_pick", T, k_l_pick, 1024, 0); show("k_l_top", T, k_l_top, 1024, 0); show("k_idx_selq", T, k_idx_selq<16>, 1024, 0);
    const float *iqn = up(vec(128, 1.f)), *ikn = up(vec(128, 1.f)), *iqk = up(vec((size_t) T * 640, 1.f));
    std::vector<__half> hk((size_t) MP * 128), hp((size_t) SCS * 128); std::normal_distribution<float> nd; auto fill = [&](std::vector<__half>& v, float a) { for (auto& x : v) x = __float2half(a * nd(rng)); };
    fill(hk, 1.f); fill(hp, 1.f); __half *Kraw, *Kpool = up(hp), *Kpool3; CK(cudaHostAlloc(&Kraw, hk.size() * 2, cudaHostAllocMapped)); std::memcpy(Kraw, hk.data(), hk.size() * 2);   // (the raw keys lie in host memory, as the engine's)
    const uint16_t* W = up(bf16s((size_t) 640 * N, .02f)); const float* X = up(vec((size_t) T * N, 1.f)); float* Y = dz<float>((size_t) T * 640); __half* tail = dz<__half>(3 * 128);
     for (auto& x : hp) x = __float2half((float) ((int) (rng() % 3) - 1)); Kpool3 = up(hp);
    float *iq = dz<float>((size_t) T * 512), *sc = dz<float>((size_t) 16 * SCS), *gm = dz<float>((size_t) 16 * SCS / SEL_G); int* hist = dz<int>((size_t) 5 * LH_BINS);
    int *pl = dz<int>((size_t) T * QSA_PL), *pln = dz<int>(T), *ppos = dz<int>(1), *pT = dz<int>(1); { const int t = T; CK(cudaMemcpy(pT, &t, 4, cudaMemcpyHostToDevice)); }
    auto slow = [&] { int n = 0, z = 0; CK(cudaDeviceSynchronize()); CK(cudaMemcpyFromSymbol(&n, g_lh_slow, 4)); CK(cudaMemcpyToSymbol(g_lh_slow, &z, 4)); return n; };
    auto zeros = [&] { size_t n = 0; for (int x : down(hist, (size_t) 5 * LH_BINS)) n += x != 0; return n; };
    for (int pos0 : {2046, 2301, 4097, 12302, 36400, 65531 - T}) {
        CK(cudaMemcpy(ppos, &pos0, 4, cudaMemcpyHostToDevice)); std::printf("---- %d tokens at position %d\n", T, pos0);
        const int nold = pos0 >> 2, nvl = (pos0 + T) >> 2; const LongBuf L{iqn, ikn, nullptr, nullptr, Kraw, Kpool, nullptr, nullptr};
        auto reset = [&] { CK(cudaMemset(sc, 0, (size_t) 16 * SCS * 4)); CK(cudaDeviceSynchronize()); std::memset(Kraw + (size_t) pos0 * 128, 0, T * 256); CK(cudaMemset(tail, 0xFF, 768)); k_l_proj<T><<<LP_B + 1, LP_W * 32, 0, st>>>(W, X, Y, ppos, Kraw, tail); CK(cudaStreamSynchronize(st)); if (nvl > nold) CK(cudaMemset(Kpool + (size_t) nold * 128, 0, (nvl - nold) * 256));
                            CK(cudaMemset(pl, 0xFF, (size_t) T * QSA_PL * 4)); CK(cudaMemset(pln, 0xFF, T * 4)); };
        auto kpq = [&] { k_idx_kpq<<<dim3(IDX_H + 1, T), IDX_D, 0, st>>>(iqk, 640, iqn, ikn, ppos, 1e6f, EP, iq, Kraw, Kpool, pT); };
        auto outs = [&] { std::vector<unsigned> o; for (int t = 0; t < T; ++t) if ((pos0 + t + 1) >> 2 > QSA_TOP) put_bits(o, sc + (size_t) t * SCS, (pos0 + t + 1) >> 2);
                                  CK(cudaDeviceSynchronize()); { std::vector<unsigned> k(T * 64); std::memcpy(k.data(), Kraw + (size_t) pos0 * 128, T * 256); o.insert(o.end(), k.begin(), k.end()); } if (nvl > nold) put_bits(o, Kpool + (size_t) nold * 128, (nvl - nold) * 64); return o; };
        auto lists = [&] { std::vector<unsigned> o; put_bits(o, pln, T); const auto n = down(pln, T); for (int t = 0; t < T; ++t) if (n[t] > 0) put_bits(o, pl + (size_t) t * QSA_PL, n[t]); return o; };
        auto all = [&] { auto o = outs(), l = lists(); o.insert(o.end(), l.begin(), l.end()); return o; };
        auto nul = [&] { CK(cudaMemsetAsync(hist, 0, (size_t) 5 * LH_BINS * 4, st)); };
        Cmp C{B, T, {}};
        C.one("idx_kpq, idx_score_p", reset, [&] { kpq(); idx_score_p(T, iq, Kpool, ppos, sc, SCS, gm, MP / 256, st); }, outs);
        C.one("k_l_score", reset, [&] { k_l_score<T, false><<<LQ_NB, (LS_S + 1) * 32, 0, st>>>(iqk, nullptr, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist); }, outs);
        C.one("k_l_score, raw keys brought before", reset, [&] { k_l_score<T, false><<<LQ_NB, (LS_S + 1) * 32, 0, st>>>(iqk, nullptr, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist, tail); }, outs);
        CK(cudaStreamSynchronize(st)); nul(); CK(cudaStreamSynchronize(st)); slow();
        Cmp A{B, T, {}};
        A.one("idx_kpq, idx_score_p, idx_selq", reset, [&] { kpq(); idx_score_p(T, iq, Kpool, ppos, sc, SCS, gm, MP / 256, st); k_idx_selq<16><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl, pln, pT, 0, 0); }, all);
        A.one("k_l_score, k_l_pick", reset, [&] { k_l_score<T, false><<<LQ_NB, (LS_S + 1) * 32, 0, st>>>(iqk, nullptr, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist, tail); k_l_pick<<<T, 1024, 0, st>>>(sc, SCS, ppos, hist, pl, pln); }, all);
        std::printf("    lists made from all the scores after all: %d; bins not 0 at the end: %zu\n", slow(), zeros());
        for (int kind = 1; kind < 4; ++kind) {   // keys of -1, 0, 1 (many equal scores), most scores 0, scores a hundredth (too few above 1/8)
            reset(); kpq(); CK(cudaDeviceSynchronize()); if (kind == 1 && nvl > nold) cp(Kpool3 + (size_t) nold * 128, Kpool + (size_t) nold * 128, (size_t) (nvl - nold) * 128);
            idx_score_p(T, iq, kind == 1 ? Kpool3 : Kpool, ppos, sc, SCS, gm, MP / 256, st); CK(cudaStreamSynchronize(st)); auto v = down(sc, (size_t) T * SCS);
            if (kind > 1) { for (size_t i = 0; i < v.size(); ++i) v[i] = kind == 3 ? v[i] * .01f : i % 5 ? 0.f : v[i]; CK(cudaMemcpy(sc, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
            std::vector<int> h((size_t) 5 * LH_BINS, 0); for (int t = 0; t < T; ++t) for (int j = 0; j < (pos0 + t + 1) >> 2; ++j) { unsigned u; std::memcpy(&u, &v[(size_t) t * SCS + j], 4); const int b = std::min((int) (u >> LH_S) - LH_OFF, LH_BINS - 1); if (b > 0) ++h[(size_t) t * LH_BINS + b]; }
            auto zero = [&] { CK(cudaMemset(pl, 0xFF, (size_t) T * QSA_PL * 4)); CK(cudaMemset(pln, 0xFF, T * 4)); CK(cudaMemcpy(hist, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); };
            Cmp S{B, T, {}}; S.timed = false; const char* nm[] = {"", "equal ones", "most 0", "small"};
            S.one((std::string("idx_selq, ") + nm[kind]).c_str(), zero, [&] { k_idx_selq<16><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl, pln, pT, 0, 0); }, lists);
            S.one("k_l_pick", zero, [&] { k_l_pick<<<T, 1024, 0, st>>>(sc, SCS, ppos, hist, pl, pln); }, lists); std::printf("    lists made from all the scores after all: %d\n", slow());
        }
    }
    if (argc > 1) {   // real scores: the lists one record at a time (a block), T records a launch where their positions follow each other
        FILE* f = std::fopen(argv[1], "rb"); if (!f) return 1; std::vector<float> a; { std::fseek(f, 0, SEEK_END); a.resize(std::ftell(f) / 4); std::rewind(f); if (std::fread(a.data(), 4, a.size(), f) != a.size()) return 1; std::fclose(f); }
        size_t n = 0, bad = 0, steps = 0; const int one = 1; CK(cudaMemcpy(pT, &one, 4, cudaMemcpyHostToDevice)); slow();
        for (size_t p = 0; p < a.size(); ++steps) {
            int h[4]; std::memcpy(h, &a[p], 16); const int nv = h[2]; if (steps % 7 == 0) {
                std::vector<int> hh(LH_BINS, 0); for (int j = 0; j < nv; ++j) { unsigned u; std::memcpy(&u, &a[p + 4 + j], 4); const int b = std::min((int) (u >> LH_S) - LH_OFF, LH_BINS - 1); if (b > 0) ++hh[b]; }
                CK(cudaMemcpy(sc, &a[p + 4], (size_t) nv * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hist, hh.data(), LH_BINS * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ppos, &h[0], 4, cudaMemcpyHostToDevice));
                k_idx_selq<16><<<1, 1024, 0, st>>>(sc, SCS, ppos, pl, pln, pT, 0, 0); CK(cudaStreamSynchronize(st)); const auto r = down(pl, down(pln, 1)[0]); CK(cudaMemset(pl, 0xFF, (size_t) QSA_PL * 4));
                k_l_pick<<<1, 1024, 0, st>>>(sc, SCS, ppos, hist, pl, pln); CK(cudaStreamSynchronize(st)); bad += down(pl, down(pln, 1)[0]) != r; ++n;
            }
            p += 4 + (size_t) nv;
        }
        std::printf("real scores: %zu rows, %zu lists WRONG, %d from all the scores\n", n, bad, slow());
    }
}
