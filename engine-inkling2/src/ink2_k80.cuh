// ink2_k80.cuh: standalone Kepler (sm_37) FP32 & host-memory helpers for engine-inkling2
// Implements per-engine K80 (sm_37) FP32 and CUDA 11.8 fallbacks:
//   - chunked single-expert F32 scratch (20.25 MiB) + planar NVFP4 / Q8_0 cublasSgemm (INK2_K80_EXPCUBLAS)
//   - opt-in 2 MiB aligned MADV_HUGEPAGE host alloc for parked KV buffers (INK2_K80_HUGEPAGE)
//   - opt-in cudaDeviceScheduleYield for K80 host waits (INK2_K80_YIELD)
//   - one-shot K80 dispatch trace (INK2_K80_TRACE)
#pragma once
#include "ink2_pf.cuh"

#include <sys/mman.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ink2 {

// Zero-THP-stall NUMA-local mapped pinned host allocator for 1M host-backed KV cache.
// Caller should bind to the target GPU's NUMA node before invoking so every 4 KiB page
// faults in locally on that socket without kernel 2 MiB THP compaction stalls.
// Returns the GPU-accessible device pointer from cudaHostGetDevicePointer, and writes
// the host virtual address into *host_out if provided (may differ on R470 + cudaHostRegister).
inline void* k80_mapped_alloc(size_t bytes, void** host_out = nullptr) {
    const size_t sz = (bytes + 4095) & ~size_t(4095);
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("ink2-k80: mmap failed for host KV");
#ifdef MADV_NOHUGEPAGE
    madvise(p, sz, MADV_NOHUGEPAGE);
#endif
    volatile char* cp = (volatile char*) p;
    for (size_t off = 0; off < sz; off += 4096) cp[off] = 0;
    cudaError_t err = cudaHostRegister(p, sz, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (err != cudaSuccess) {
        munmap(p, sz);
        throw std::runtime_error(std::string("ink2-k80: cudaHostRegister failed: ") + cudaGetErrorString(err));
    }
    void* dp = nullptr;
    err = cudaHostGetDevicePointer(&dp, p, 0);
    if (err != cudaSuccess || !dp) {
        cudaHostUnregister(p);
        munmap(p, sz);
        throw std::runtime_error(std::string("ink2-k80: cudaHostGetDevicePointer failed: ") + cudaGetErrorString(err));
    }
    if (host_out) *host_out = p;
    return dp;
}

inline bool k80_trace_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("INK2_K80_TRACE");
        return v && std::atoi(v) != 0;
    }();
    return on;
}

#define INK2_K80_TRACE_ONCE(tag, fmt, ...)                                                        \
    do {                                                                                          \
        if (ink2::k80_trace_enabled()) {                                                          \
            static std::atomic<bool> k80_traced_##tag{false};                                     \
            if (!k80_traced_##tag.exchange(true, std::memory_order_relaxed)) {                    \
                std::fprintf(stderr, "[ink2-k80] " #tag ": " fmt "\n", ##__VA_ARGS__);            \
            }                                                                                     \
        }                                                                                         \
    } while (0)

inline bool k80_is_kepler(int dev) {
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return maj > 0 && maj < 5;
}

// Opt-in cudaDeviceScheduleYield before context creation on Kepler
inline void k80_maybe_set_yield(int dev) {
    const char* v = std::getenv("INK2_K80_YIELD");
    if (v && std::atoi(v) != 0) {
        cudaSetDevice(dev);
        cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleYield | cudaDeviceMapHost);
        if (err == cudaSuccess) {
            INK2_K80_TRACE_ONCE(yield, "cudaDeviceScheduleYield enabled (dev %d)", dev);
        } else {
            cudaGetLastError();
        }
    }
}

// Opt-in 2 MiB aligned MADV_HUGEPAGE host allocator (std::free compatible)
inline void* k80_host_alloc(size_t bytes) {
    static const bool hp = []() {
        const char* v = std::getenv("INK2_K80_HUGEPAGE");
        return v && std::atoi(v) != 0;
    }();
    if (hp && bytes >= (2u << 20)) {
        void* p = nullptr;
        if (posix_memalign(&p, 2u << 20, bytes) == 0 && p) {
#ifdef MADV_HUGEPAGE
            madvise(p, bytes, MADV_HUGEPAGE);
#endif
            INK2_K80_TRACE_ONCE(hugepage, "MADV_HUGEPAGE host alloc (%zu MiB)", bytes >> 20);
            return p;
        }
    }
    return std::malloc(bytes);
}

// Planar NVFP4 single-expert [rows][cols] -> f32 [rows][cols], one coalesced float4 store per thread.
// Reads the planar layout created by place_experts (pcodes [rows][cols/2], then pscales [rows][cols/16]).
__global__ void k_fp4_planar_f32(const uint8_t* __restrict__ EB, size_t rows, int cols, float* out) {
    __shared__ float c_fp4s[16];
    if (threadIdx.x < 16) c_fp4s[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4 = rows * (size_t) (cols / 4);
    if (i >= n4) return;
    const size_t r = i / (size_t) (cols / 4);
    const int c4 = (int) (i % (size_t) (cols / 4));
    const int s = c4 >> 2, u = c4 & 3;
    const size_t nblk = (size_t) (cols / 64);
    const uint8_t* pcodes = EB + r * nblk * 32;
    const uint8_t* pscales = EB + rows * nblk * 32 + r * nblk * 4;
    const float d = ue4m3(__ldg(pscales + (size_t) (s >> 2) * 4 + (s & 3)));
    const uint32_t q = __ldg((const uint32_t*) (pcodes + (size_t) (s >> 2) * 32 + (s & 3) * 8 + (u & 1) * 4));
    const int sh = u >= 2 ? 4 : 0;
    float4 o;
    o.x = c_fp4s[(q >> sh) & 15] * d;
    o.y = c_fp4s[(q >> (8 + sh)) & 15] * d;
    o.z = c_fp4s[(q >> (16 + sh)) & 15] * d;
    o.w = c_fp4s[(q >> (24 + sh)) & 15] * d;
    ((float4*) out)[i] = o;
}

}  // namespace ink2
