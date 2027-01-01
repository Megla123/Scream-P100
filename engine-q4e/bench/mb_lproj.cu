// mb_lproj.cu (1 Jan 2027): the index's projection of a window behind 2,051 positions: k_bbf16 over idx_qk's 640 rows against q4e_long.cuh's k_l_proj (Q4E_ON=lidx). T_ONLY tokens; the same bits
#include "mb_chain_fw.hpp"
#include "q4e_long.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
int main() {
    constexpr int T = T_ONLY; Bench B; B.init(); cudaStream_t st = B.st;
    show("k_bbf16", T, k_bbf16<1, T>, 256, 0); show("k_l_proj", T, k_l_proj<T>, LP_W * 32, 0);
    const uint16_t* W = up(bf16s((size_t) 640 * N, .02f)); const float* X = up(vec((size_t) T * N, 1.f)); float* Y = dz<float>((size_t) T * 640);
    __half* tl = dz<__half>(4 * 128); int* pT = dz<int>(1); { const int t = T; CK(cudaMemcpy(pT, &t, 4, cudaMemcpyHostToDevice)); }
    auto zero = [&] { CK(cudaMemset(Y, 0xFF, (size_t) T * 640 * 4)); }; auto outs = [&] { std::vector<unsigned> o; put_bits(o, Y, (size_t) T * 640); return o; };
    Cmp C{B, T, {}};
    C.one("k_bbf16", zero, [&] { k_bbf16<1, T><<<80, 256, 0, st>>>(W, N, X, N, Y, 640, 640, pT); }, outs);
    C.one("k_l_proj", zero, [&] { k_l_proj<T><<<LP_B + 1, LP_W * 32, 0, st>>>(W, X, Y, pT, tl, tl); }, outs);
}
