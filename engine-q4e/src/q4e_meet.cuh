// q4e_meet.cuh (28 Dec 2026, 404 Engine): how the blocks of a launch hand each other their results without ending the launch.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
namespace q4e {
// a 16-bit float as it lies in memory (its upper half: anything), one HADD2.F32
__device__ __forceinline__ float h2f(uint32_t u) { return __half22float2(*(const __half2*) &u).x; }
// a launch's own time line (bench/mb_leap.cu, -DQ4E_STAMP): when each warp of each block came by place i, in clocks of its SM. Nothing without the flag
#ifdef Q4E_STAMP
__device__ unsigned g_st[56][20][24];
__device__ __forceinline__ unsigned st_clock() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
__device__ __forceinline__ unsigned st_timer() { unsigned c; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(c)); return c; }
#define Q4E_ST(i) do { __syncwarp(); if ((threadIdx.x & 31) == 0) ((volatile unsigned*) g_st[blockIdx.y * gridDim.x + blockIdx.x][threadIdx.x >> 5])[i] = st_clock(); __syncwarp(); } while (0)
// at a kernel's end: the SM's clock at a step of the card's own timer (ns), so all SMs' stamps can be put on one clock. (An SM's clock stands still while the SM is empty)
#define Q4E_ST_SYNC() do { if (threadIdx.x == 0) { const unsigned t0 = st_timer(); unsigned t, c; do { t = st_timer(), c = st_clock(); } while (t == t0); \
    volatile unsigned* const st_p = (volatile unsigned*) g_st[blockIdx.y * gridDim.x + blockIdx.x][0]; st_p[22] = t, st_p[23] = c; } } while (0)
#else
#define Q4E_ST(i) ((void) 0)
#define Q4E_ST_SYNC() ((void) 0)
#endif

// ---------------------------------------------------------------- all blocks of a launch meet
// Every block adds one to *ctr when its threads are done; thread 0 reads it until `to` have come. The counter only grows (no reset, no second word to release the
// blocks: one trip less than mb_mega's gbar). All blocks must be on the card at once. What the others wrote is then read with __ldcg (the SM's L1 may hold old lines).
// That a block's words can be read there is not said by the counter but by the threads that wrote them: each reads its own back from the L2, which all SMs share, before the
// block's barrier (seen). A MEMBAR.GL would do it too, but by the manual it waits for all a thread has under way, the loads of the step after next too. Q4E_MEET=1: the MEMBAR
// (bench/mb_fence.cu measures both)
#ifndef Q4E_MEET
#if defined(Q4E_V100) && Q4E_V100
// Volta (sm_70) has a write-back L1 cache: seen() polling ld.volatile.global cannot observe plain stores stuck in the writer SM's L1.
// Use __threadfence() in grid_meet on V100 so all prior stores reach L2 before atomicAdd.
#define Q4E_MEET 1
#else
#define Q4E_MEET 0
#endif
#endif
// L1-bypassing stores/loads for inter-block (L2: .cg) and cross-card P2P (system: .wt) handoffs on Volta sm_70.
// On the other cards these are macros, the plain store or load itself: as functions they gave the P100 other machine code (the place is then worked out before the value, and
// `x + a + b` in two 64-bit steps). For the same reason a call gives its place as &x[a + b]
#if defined(Q4E_V100) && Q4E_V100
__device__ __forceinline__ void q4e_stcg_u32(unsigned* p, unsigned v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void q4e_stcg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void q4e_stcg_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void q4e_stcg_f4(float4* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float q4e_ldcg_f32(const float* p) {
    return __ldcg(p);
}
__device__ __forceinline__ float4 q4e_ldcg_f4(const float4* p) {
    return __ldcg(p);
}
__device__ __forceinline__ void q4e_stwt_u32(unsigned* p, unsigned v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void q4e_stwt_f32(float* p, float v) {
    asm volatile("st.global.wt.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void q4e_stwt_i4(int4* p, int4 v) {
    asm volatile("st.global.wt.v4.s32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#else
#define q4e_stcg_u32(p, v) (*(p) = (v))
#define q4e_stcg_f32(p, v) (*(p) = (v))
#define q4e_stcg_u4(p, v) (*(p) = (v))
#define q4e_stcg_f4(p, v) (*(p) = (v))
#define q4e_ldcg_f32(p) (*(p))
#define q4e_ldcg_f4(p) (*(p))
#define q4e_stwt_u32(p, v) (*(p) = (v))
#define q4e_stwt_f32(p, v) (*(p) = (v))
#define q4e_stwt_i4(p, v) (*(p) = (v))
#endif
// the K words v that this thread has stored at at(0) .. at(K - 1) are in the L2 when this returns (mine: whether it stored any)
template <int K, class P>
__device__ __forceinline__ void seen(bool mine, const float (&v)[K], P at) {
    if (Q4E_MEET == 0 && mine)
        for (;;) {
            unsigned u[K];
#pragma unroll
            for (int k = 0; k < K; ++k) u[k] = *(const volatile unsigned*) at(k);
            bool ok = true;
#pragma unroll
            for (int k = 0; k < K; ++k) ok = ok && u[k] == __float_as_uint(v[k]);
            if (ok) break;
        }
}
__device__ __forceinline__ void grid_meet(unsigned* ctr, unsigned to) {
    if (Q4E_MEET == 1) __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctr, 1u) + 1u != to) {
        const long long t0 = clock64();
        while ((int) (*(volatile unsigned*) ctr - to) < 0)
            if (clock64() - t0 > 30000000000LL) __trap();   // 22 s: a block is missing or the other card has stopped
    }
    __syncthreads();
}
}  // namespace q4e
