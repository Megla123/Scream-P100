// q4e_long.hpp (28 Dec 2026, 404 Engine): q4e_long.cuh's launches for q4e.cu, a translation unit of its own (q4e_long.cu). f16 arrays come as void*. False: no launch for this window
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace q4e {
constexpr int LONG_T = 5, LONG_NV = 16384;   // rows a window, blocks of 4 positions at most
// an attention layer behind more than 2,051 positions, one chat, one tier: iqk [t][640] the index's projection, qkv [t][4608] the attention's; its norms, turns and new K / V, the lists pl, pln and the
// blocks' parts, as k_w_attn_prep, k_idx_kpq, k_idx_score_p, k_idx_selq (k_sel_bound, k_sel_fin) and k_w_attn3p make them. rot: the turns of the places ppos[0] - 3 .. ppos[0] + T - 1 (k_l_rot)
struct LongCall {
    const float* iqk; float* qkv; const float *iqn, *ikn, *aqn, *akn; void *Kraw, *Kpool, *K, *V; const float2* rot; const int* ppos; float eps, scale; float* sc; int scs; int *pl, *pln; float* part;
    const void* iw; const float* x;   // long_index's step 0: the index's BF16 weights [640][2048] and its input [t][2048]; iqk its output
    const void* kt;                   // .. its step 1 with qkv set (Q4E_ON=lline): the attention's q, K and V as well (aqn, akn, K, V); kt: a KvTier
};
bool long_att(int T, const LongCall& a, cudaStream_t st);
// Q4E_ON=lidx (1 Jan 2027): the index's three launches alone (step 0: its projection; 1: its norms, turns, new keys and the scores; 2: the lists), beside the attention's: what k_bbf16, k_idx_kpq,
// k_idx_score_p and k_idx_selq make, for windows whose tokens all see fewer than LONG_NV blocks. base: RoPE's
// hist [LONG_T][LONG_BINS]: zeros between windows
constexpr int LONG_BINS = 2048;
bool long_index(int T, int step, const LongCall& a, float base, int* hist, cudaStream_t st);
// Q4E_ON=a3f (1 Jan 2027): the parts of the attention alone, as k_w_attn3p makes them: any window, one K / V tier or two, one conversation or (mt, sp) several. kt: a KvTier
struct PartsCall {
    const float* qkv; const void *K, *V; const int *ppos, *pl, *pln; int plstride; float scale; float* part; const int* pT; const void *kt, *mt, *sp;
};
void long_parts(int T, const PartsCall& a, cudaStream_t st);
void long_turns(const void* rot_tab);   // slot 0's RoPE table (q4e_win.cuh's c_rot) for these launches, on the current card
}  // namespace q4e
