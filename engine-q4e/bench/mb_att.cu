// mb_att.cu (1 Jan 2027): the parts of a window's attention: k_w_attn3p against q4e_long.cuh's k_l_parts (Q4E_ON=a3f) and 404 Engine's k_l_att, T_ONLY tokens: dense and behind 2,051 positions (lists of 512
// blocks, nine in ten the same from token to token), one K / V tier and two (half of the blocks in other slots, a few only in host memory). The parts must be the same bits
#if Q4E_KV_INT8
#error "f16-only benchmark: build without -DQ4E_KV_INT8 (Q4E_KV_INT8=0)"
#endif
#include "mb_chain_fw.hpp"
#include "q4e_long.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
constexpr int MP = 65536;
// what the other layers leave of this one's data in a window: nothing in the L2, other pages in the address tables: 262,144 words of a 5 GB buffer, each in a line of its own
__global__ void k_flush(const unsigned* p, size_t words, unsigned* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; unsigned s = 0;
    for (int k = 0; k < 5; ++k) s ^= p[((i + (size_t) k * 57344) * 6176) % words];
    if (s == 0x12345u) *out = s;
}
int main() {
    constexpr int T = T_ONLY; Bench B; B.init(); cudaStream_t st = B.st;
    show("k_w_attn3p", T, k_w_attn3p<false>, 256, 0); show("k_l_parts", T, k_l_parts<false>, 64, 0);
    const size_t big = (size_t) 5 << 28; unsigned* bp = dz<unsigned>(big);   // 5 GB
    auto dry = [&] { k_flush<<<56, 1024, 0, st>>>(bp, big, (unsigned*) B.sink); B.evict(); };
    const float dt = B.graph(dry, 100);
    auto dc = [&](auto f) { std::printf("%58s nothing in the caches %7.2f us\n", "", B.graph([&] { dry(); f(); }, 100) - dt); std::fflush(stdout); };
    std::normal_distribution<float> nd; std::vector<__half> hk((size_t) MP * 256), hv((size_t) MP * 256); for (auto& x : hk) x = __float2half(nd(rng)); for (auto& x : hv) x = __float2half(nd(rng));
    __half *K = up(hk), *V = up(hv), *Kh, *Vh; CK(cudaHostAlloc(&Kh, hk.size() * 2, cudaHostAllocMapped)); CK(cudaHostAlloc(&Vh, hv.size() * 2, cudaHostAllocMapped)); std::memcpy(Kh, hk.data(), hk.size() * 2); std::memcpy(Vh, hv.data(), hv.size() * 2);
    const float* qkv = up(vec((size_t) T * 4608, .2f)); float* part = dz<float>((size_t) T * 56 * 8 * 258); int *ppos = dz<int>(1), *pT = dz<int>(1); { const int t = T; CK(cudaMemcpy(pT, &t, 4, cudaMemcpyHostToDevice)); }
    // the second tier: blocks in shuffled slots
    std::vector<int> bt(MP / 4); for (int i = 0; i < MP / 4; ++i) bt[i] = i; std::shuffle(bt.begin(), bt.end(), rng); std::vector<__half> ck((size_t) MP * 256), cv((size_t) MP * 256);
    for (int b = 0; b < MP / 4; ++b) { std::memcpy(&ck[(size_t) bt[b] * 1024], &hk[(size_t) b * 1024], 2048); std::memcpy(&cv[(size_t) bt[b] * 1024], &hv[(size_t) b * 1024], 2048); }
    for (int b = 0; b < MP / 4; ++b) if (rng() % 50 == 0) { std::memset(&ck[(size_t) bt[b] * 1024], 0, 2048); bt[b] = -1; }
    __half *K2 = up(ck), *V2 = up(cv); KvTier kt; kt.Kh = Kh, kt.Vh = Vh, kt.bt = up(bt), kt.idn = dz<int>(1), kt.ref = dz<unsigned char>(MP / 4), kt.cb = MP / 4, kt.npos = MP;
    for (int pos0 : {700, 2301, 12300, 36400}) {
        CK(cudaMemcpy(ppos, &pos0, 4, cudaMemcpyHostToDevice)); std::vector<int> pl((size_t) T * QSA_PL, 0), pln(T, 0); std::vector<int> set;
        for (int t = 0; t < T; ++t) {
            const int r = pos0 + t, nv = (r + 1) >> 2, tail = (r + 1) & 3; if (nv <= QSA_TOP) continue;
            std::vector<char> in(nv, 0); int n = 0; for (int b : set) if (b < nv && rng() % 10 && n < QSA_TOP) in[b] = 1, ++n; while (n < QSA_TOP) { const int b = rng() % nv; if (!in[b]) in[b] = 1, ++n; }
            set.clear(); int o = 0; for (int b = 0; b < nv; ++b) if (in[b]) { set.push_back(b); for (int i = 0; i < 4; ++i) pl[(size_t) t * QSA_PL + o++] = 4 * b + i; } for (int i = 0; i < tail; ++i) pl[(size_t) t * QSA_PL + o++] = 4 * nv + i; pln[t] = o;
        }
        const int *dpl = up(pl), *dpln = up(pln); std::printf("---- %d tokens at position %d (lists of %d)\n", T, pos0, pln[0]);
        auto pz = [&] { CK(cudaMemset(part, 0, (size_t) T * 56 * 8 * 258 * 4)); };
        auto pb = [&] { std::vector<unsigned> o; for (int t = 0; t < T; ++t) { const int m = pln[t] > 0 ? pln[t] : pos0 + t + 1; put_bits(o, part + (size_t) t * 56 * 8 * 258, (size_t) std::min(56, (m + 31) / 32) * 8 * 258); } return o; };
        Cmp A{B, T, {}};
        A.one("attn3p", pz, [&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(qkv, K, V, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, KvTier{}); }, pb);
        auto p0 = [&] { k_l_parts<false><<<dim3(LP_GX, T), 64, 0, st>>>(qkv, K, V, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, KvTier{}, nullptr, nullptr); };

        dc([&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(qkv, K, V, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, KvTier{}); });
        A.one("k_l_parts", pz, p0, pb); dc(p0);
#ifdef Q4E_LATT
        if (pln[0]) A.one("k_l_att", pz, [&] { k_l_att<T><<<dim3(LQ_NB, LA<T>::NG), LA<T>::NT, 0, st>>>(qkv, K, V, ppos, dpl, dpln, 1.f / 16.f, part); }, pb);
#endif
        A.one("two tiers, attn3p", pz, [&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(qkv, K2, V2, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, kt); }, pb);
        auto q0 = [&] { k_l_parts<false><<<dim3(LP_GX, T), 64, 0, st>>>(qkv, K2, V2, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, kt, nullptr, nullptr); };

        dc([&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(qkv, K2, V2, ppos, dpl, dpln, QSA_PL, 1.f / 16.f, part, pT, kt); });
        A.one("two tiers, k_l_parts", pz, q0, pb); dc(q0);
    }
}
