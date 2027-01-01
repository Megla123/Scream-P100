// mb_lprep.cu (1 Jan 2027): a window's attention behind 2,051 positions, Q4E_ON=lline: the launch of the scores with the attention's norms, turns and new K / V (k_l_score<T, 2>) against k_w_attn_prep and
// k_l_score<T, 0>, T_ONLY tokens, one K / V tier and two (shuffled slots): q, the K / V rows on the card and in host memory, the scores, their histogram and the new keys must be the same bits
#if Q4E_KV_INT8
#error "f16-only benchmark: build without -DQ4E_KV_INT8 (Q4E_KV_INT8=0)"
#endif
#include "mb_chain_fw.hpp"
#include "q4e_long.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
constexpr int MP = 65536, SCS = MP / 4;
int main() {
    constexpr int T = T_ONLY; Bench B; B.init(); cudaStream_t st = B.st; { RotTab z{0, nullptr}; CK(cudaMemcpyToSymbol(c_rot, &z, sizeof z)); }
    show("k_l_score 0", T, k_l_score<T, 0>, (LS_S + 1) * 32, 0); show("k_l_score 2", T, k_l_score<T, 2>, LS_W * 32, 0);
    const float *iqn = up(vec(128, 1.f)), *ikn = up(vec(128, 1.f)), *aqn = up(vec(256, 1.f)), *akn = up(vec(256, 1.f)), *iqk = up(vec((size_t) T * 640, 1.f)), *q0 = up(vec((size_t) T * 4608, 1.f));
    std::vector<__half> hp((size_t) SCS * 128); { std::normal_distribution<float> nd; for (auto& x : hp) x = __float2half(nd(rng)); }
    __half *Kraw, *Kpool = up(hp), *Kh, *Vh, *K = dz<__half>((size_t) MP * 256), *V = dz<__half>((size_t) MP * 256); CK(cudaHostAlloc(&Kraw, (size_t) MP * 256, cudaHostAllocMapped)); std::memset(Kraw, 0x3A, (size_t) MP * 256);
    CK(cudaHostAlloc(&Kh, (size_t) MP * 512, cudaHostAllocMapped)); CK(cudaHostAlloc(&Vh, (size_t) MP * 512, cudaHostAllocMapped));
    float *qkv = dz<float>((size_t) T * 4608), *sc = dz<float>((size_t) 16 * SCS); int *hist = dz<int>((size_t) 5 * LH_BINS), *ppos = dz<int>(1), *pT = dz<int>(1); { const int t = T; CK(cudaMemcpy(pT, &t, 4, cudaMemcpyHostToDevice)); }
    std::vector<int> bt(MP / 4); for (int i = 0; i < MP / 4; ++i) bt[i] = i; std::shuffle(bt.begin(), bt.end(), rng);
    KvTier two; two.Kh = Kh, two.Vh = Vh, two.bt = up(bt), two.idn = dz<int>(1), two.ref = dz<unsigned char>(MP / 4), two.cb = MP / 4, two.npos = MP;
    for (int pos0 : {2301, 4097, 12302, 36400, 65531 - T})
        for (int tier = 0; tier < 2; ++tier) {
            CK(cudaMemcpy(ppos, &pos0, 4, cudaMemcpyHostToDevice)); std::printf("---- %d tokens at position %d, %s\n", T, pos0, tier ? "two tiers" : "one tier");
            const int nold = pos0 >> 2, nvl = (pos0 + T) >> 2; const KvTier kt = tier ? two : KvTier{}; const LongBuf L{iqn, ikn, aqn, akn, Kraw, Kpool, K, V};
            auto reset = [&] {
                cp(qkv, q0, (size_t) T * 4608); CK(cudaMemset(sc, 0, (size_t) 16 * SCS * 4)); CK(cudaMemset(hist, 0, (size_t) 5 * LH_BINS * 4)); CK(cudaMemset(K, 0, (size_t) MP * 512)); CK(cudaMemset(V, 0, (size_t) MP * 512));
                CK(cudaDeviceSynchronize()); std::memset(Kraw + (size_t) pos0 * 128, 0, T * 256); std::memset(Kh + (size_t) pos0 * 256, 0, T * 512); std::memset(Vh + (size_t) pos0 * 256, 0, T * 512);
                if (nvl > nold) CK(cudaMemset(Kpool + (size_t) nold * 128, 0, (nvl - nold) * 256)); CK(cudaDeviceSynchronize());
            };
            auto outs = [&] {
                std::vector<unsigned> o; put_bits(o, qkv, (size_t) T * 4608); put_bits(o, hist, (size_t) T * LH_BINS); for (int t = 0; t < T; ++t) put_bits(o, sc + (size_t) t * SCS, (pos0 + t + 1) >> 2);
                for (int t = 0; t < T; ++t) { const int p = pos0 + t, r = tier ? 4 * bt[p >> 2] + (p & 3) : p; put_bits(o, K + (size_t) r * 256, 128); put_bits(o, V + (size_t) r * 256, 128); }
                if (nvl > nold) put_bits(o, Kpool + (size_t) nold * 128, (nvl - nold) * 64);
                std::vector<unsigned> h((size_t) T * 64 + T * 256); std::memcpy(h.data(), Kraw + (size_t) pos0 * 128, T * 256); std::memcpy(&h[(size_t) T * 64], Kh + (size_t) pos0 * 256, T * 512); std::memcpy(&h[(size_t) T * 192], Vh + (size_t) pos0 * 256, T * 512);
                o.insert(o.end(), h.begin(), h.end()); return o;
            };
            auto nz = [&](std::vector<unsigned> v) { size_t n = 0; for (unsigned x : v) n += x != 0; return n; };
            Cmp A{B, T, {}}; A.timed = false;   // (q is turned in place: the values are compared after one launch; the times below)
            auto f0 = [&] { k_w_attn_prep<<<dim3(9, T), 256, 0, st>>>(qkv, aqn, akn, K, V, ppos, 1e6f, EP, pT, kt); k_l_score<T, 0><<<LQ_NB, (LS_S + 1) * 32, 0, st>>>(iqk, nullptr, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist); };
            auto f2 = [&] { k_l_score<T, 2><<<LQ_NB, LS_W * 32, 0, st>>>(iqk, qkv, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist, nullptr, kt); };
            A.one("k_w_attn_prep, k_l_score 0", reset, f0, outs); std::printf("    (%zu of %zu words not 0)\n", nz(A.ref), A.ref.size()); A.one("k_l_score 2", reset, f2, outs);
            auto us = [&](const char* nm, auto f) { float a, c; B.time(f, a, c); std::printf("    %-20s warm %6.2f cold %6.2f us\n", nm, a, c); };
            us("k_w_attn_prep", [&] { k_w_attn_prep<<<dim3(9, T), 256, 0, st>>>(qkv, aqn, akn, K, V, ppos, 1e6f, EP, pT, kt); });
            us("k_l_score 0", [&] { k_l_score<T, 0><<<LQ_NB, (LS_S + 1) * 32, 0, st>>>(iqk, nullptr, L, nullptr, ppos, EP, sc, SCS, 1e6f, hist); }); us("k_l_score 2", f2);
        }
}
