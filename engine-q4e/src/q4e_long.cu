// q4e_long.cu (28 Dec 2026, 404 Engine): q4e_long.hpp's launches. The headers' kernels live in a namespace of their own here (q4e.cu has some of them too)
#include "q4e_long.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#define q4e q4e_lg
#include "q4e_long.cuh"
#undef q4e
namespace q4e {
namespace lg = q4e_lg;
static_assert(LONG_T == lg::LQ_T && LONG_NV == lg::LQ_NV, "q4e_long.hpp: the kernels' sizes");
namespace {
template <int T> bool go(const LongCall& a, cudaStream_t st) {
    const lg::LongBuf L{a.iqn, a.ikn, a.aqn, a.akn, (__half*) a.Kraw, (__half*) a.Kpool, (__half*) a.K, (__half*) a.V};
    lg::k_l_score<T><<<lg::LQ_NB, lg::LS_W * 32, 0, st>>>(a.iqk, a.qkv, L, a.rot, a.ppos, a.eps, a.sc, a.scs);
    lg::k_l_top<<<T, 1024, 0, st>>>(a.sc, a.scs, a.ppos, a.pl, a.pln);
    lg::k_l_att<T><<<dim3(lg::LQ_NB, lg::LA<T>::NG), lg::LA<T>::NT, 0, st>>>(a.qkv, L.K, L.V, a.ppos, a.pl, a.pln, a.scale, a.part);
    return true;
}
static_assert(LONG_BINS == lg::LH_BINS, "q4e_long.hpp: the histogram's size");
template <int T> bool go_index(int step, const LongCall& a, float base, int* hist, cudaStream_t st) {
    const lg::LongBuf L{a.iqn, a.ikn, a.aqn, a.akn, (__half*) a.Kraw, (__half*) a.Kpool, (__half*) a.K, (__half*) a.V};
    static thread_local int before = -1;
    __half* const tail = (__half*) (a.sc + (size_t) 15 * a.scs);   // (the scores have 16 rows; these windows use five)
    if (step == 0) lg::k_l_proj<T><<<lg::LP_B + 1, lg::LP_W * 32, 0, st>>>((const uint16_t*) a.iw, a.x, (float*) a.iqk, a.ppos, L.Kraw, tail);
    else if (step == 1 && a.qkv) {   // (lline)
        lg::KvTier kt;
        std::memcpy((void*) &kt, a.kt, sizeof kt);
        lg::k_l_score<T, 2><<<lg::LQ_NB, lg::LS_W * 32, 0, st>>>(a.iqk, a.qkv, L, nullptr, a.ppos, a.eps, a.sc, a.scs, base, hist, before == 0 ? tail : nullptr, kt);
    } else if (step == 1) lg::k_l_score<T, 0><<<lg::LQ_NB, (lg::LS_S + 1) * 32, 0, st>>>(a.iqk, nullptr, L, nullptr, a.ppos, a.eps, a.sc, a.scs, base, hist, before == 0 ? tail : nullptr);
    else lg::k_l_pick<<<T, 1024, 0, st>>>(a.sc, a.scs, a.ppos, hist, a.pl, a.pln);
    before = step;
    return true;
}
}  // namespace
bool long_index(int T, int step, const LongCall& a, float base, int* hist, cudaStream_t st) {
    switch (T) {
    case 1: return go_index<1>(step, a, base, hist, st);
    case 2: return go_index<2>(step, a, base, hist, st);
    case 3: return go_index<3>(step, a, base, hist, st);
    case 4: return go_index<4>(step, a, base, hist, st);
    case 5: return go_index<5>(step, a, base, hist, st);
    default: return false;
    }
}
void long_parts(int T, const PartsCall& a, cudaStream_t st) {
    lg::KvTier kt;   // (the same struct as the caller's, in this file's namespace)
    std::memcpy((void*) &kt, a.kt, sizeof kt);
    const dim3 g(lg::LP_GX, T);
    const __half *K = (const __half*) a.K, *V = (const __half*) a.V;
    const auto* mt = (const lg::MTab*) a.mt;
    const auto* sp = (const lg::SPtr*) a.sp;
    if (mt) lg::k_l_parts<true><<<g, 64, 0, st>>>(a.qkv, K, V, a.ppos, a.pl, a.pln, a.plstride, a.scale, a.part, a.pT, kt, mt, sp);
    else lg::k_l_parts<false><<<g, 64, 0, st>>>(a.qkv, K, V, a.ppos, a.pl, a.pln, a.plstride, a.scale, a.part, a.pT, kt, mt, sp);
}
void long_turns(const void* rot_tab) {
    const cudaError_t e = cudaMemcpyToSymbol(lg::c_rot, rot_tab, sizeof(lg::RotTab));
    if (e != cudaSuccess) throw std::runtime_error(std::string("q4e_long: ") + cudaGetErrorString(e));
}
bool long_att(int T, const LongCall& a, cudaStream_t st) {
    switch (T) {
    case 1: return go<1>(a, st);
    case 2: return go<2>(a, st);
    case 3: return go<3>(a, st);
    case 4: return go<4>(a, st);
    case 5: return go<5>(a, st);
    default: return false;
    }
}
}  // namespace q4e
