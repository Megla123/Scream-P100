// q4e_host_deq.hpp: host SSE2 table dequantizers (IQ4_NL, Q5_0, Q5_1, Q8_0) with scalar fallback and
// a persistent C++17 worker pool (PleHostPool) for embedding + 16-head PLE lookup.
//
// Runtime controls:
//   Q4E_PLE_HOST=0      : disable SSE2 + thread-pool path and run the original scalar loops (default 1 = on)
//   Q4E_PLE_THREADS=N   : override worker thread count (default min(8, hardware_concurrency); 1 = main thread only)
//
// Bitwise exact (memcmp == 0 vs scalar reference) and 0 bytes of GPU VRAM.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if (defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)) && !defined(Q4E_SCALAR_HOST)
#include <emmintrin.h>   // (nvcc 12.4 does not read all of immintrin.h of GCC 13)
#ifndef Q4E_HOST_SSE2
#define Q4E_HOST_SSE2 1
#endif
#endif

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

namespace q4e {

inline bool ple_host_on() {
    static const bool v = [] {
        const char* e = std::getenv("Q4E_PLE_HOST");
        return !(e && std::string(e) == "0");
    }();
    return v;
}

inline int ple_host_threads() {
    static const int v = [] {
        if (const char* e = std::getenv("Q4E_PLE_THREADS"); e && *e) {
            const int x = std::atoi(e);
            if (x > 0) return std::min(64, x);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return (int) std::min<unsigned>(8u, std::max<unsigned>(1u, hw));
    }();
    return v;
}

inline const char* ple_host_simd_name() {
#ifdef Q4E_HOST_SSE2
    return "SSE2";
#else
    return "scalar";
#endif
}

// IEEE-754 exact FP16 -> FP32 conversion for plain C++ host builds (matches CUDA __half2float).
inline float ple_h2f_bits(uint16_t h) {
    const uint32_t s = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float ple_h2f_host(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
#ifdef __CUDACC__
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
#else
    return ple_h2f_bits(h);
#endif
}

#ifdef Q4E_HOST_SSE2

inline __m128i ple_loadu_si128(const uint8_t* p) {
#if (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 7)) || (defined(__clang__) && (__clang_major__ >= 9))
    return _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(p));
#else
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
#endif
}

inline void ple_store_i8x16_scaled(const __m128i v8, const __m128 vd, float* dst) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i sgn8 = _mm_cmpgt_epi8(zero, v8);
    const __m128i lo16 = _mm_unpacklo_epi8(v8, sgn8);
    const __m128i hi16 = _mm_unpackhi_epi8(v8, sgn8);
    const __m128i slo = _mm_cmpgt_epi16(zero, lo16);
    const __m128i shi = _mm_cmpgt_epi16(zero, hi16);
    _mm_storeu_ps(dst + 0, _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, slo))));
    _mm_storeu_ps(dst + 4, _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, slo))));
    _mm_storeu_ps(dst + 8, _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, shi))));
    _mm_storeu_ps(dst + 12, _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, shi))));
}

inline void ple_store_u8x16_scale_add(const __m128i v8, const __m128 vd, const __m128 vm, float* dst) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i lo16 = _mm_unpacklo_epi8(v8, zero);
    const __m128i hi16 = _mm_unpackhi_epi8(v8, zero);
    _mm_storeu_ps(dst + 0, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, zero)), vd), vm));
    _mm_storeu_ps(dst + 4, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, zero)), vd), vm));
    _mm_storeu_ps(dst + 8, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, zero)), vd), vm));
    _mm_storeu_ps(dst + 12, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, zero)), vd), vm));
}

inline void iq4nl_row_sse2(const uint8_t* row, int n, float* y) {
    static constexpr float kv[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                     1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + 18 * b;
        const __m128 vd = _mm_set1_ps(ple_h2f_host(p));
        float* yb = y + 32 * b;
        for (int g = 0; g < 4; ++g) {
            uint32_t w;
            std::memcpy(&w, p + 2 + 4 * g, 4);
            const __m128 vlo = _mm_set_ps(kv[(w >> 24) & 15u], kv[(w >> 16) & 15u], kv[(w >> 8) & 15u], kv[w & 15u]);
            const __m128 vhi = _mm_set_ps(kv[(w >> 28) & 15u], kv[(w >> 20) & 15u], kv[(w >> 12) & 15u], kv[(w >> 4) & 15u]);
            _mm_storeu_ps(yb + 4 * g, _mm_mul_ps(vd, vlo));
            _mm_storeu_ps(yb + 16 + 4 * g, _mm_mul_ps(vd, vhi));
        }
    }
}

inline void q5_0_row_sse2(const uint8_t* row, int n, float* y) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(16);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + 22 * b;
        const __m128 vd = _mm_set1_ps(ple_h2f_host(p));
        uint32_t qh;
        std::memcpy(&qh, p + 2, 4);
        const __m128i qs = ple_loadu_si128(p + 6);
        const __m128i lo = _mm_and_si128(qs, mask_lo);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo);
        const __m128i v0 = _mm_unpacklo_epi64(_mm_set1_epi8(static_cast<char>(qh & 0xFFu)),
                                              _mm_set1_epi8(static_cast<char>((qh >> 8) & 0xFFu)));
        const __m128i v1 = _mm_unpacklo_epi64(_mm_set1_epi8(static_cast<char>((qh >> 16) & 0xFFu)),
                                              _mm_set1_epi8(static_cast<char>((qh >> 24) & 0xFFu)));
        const __m128i hb0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(v0, bmask), zero), bit16);
        const __m128i hb1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(v1, bmask), zero), bit16);
        const __m128i x0 = _mm_sub_epi8(_mm_or_si128(lo, hb0), bit16);
        const __m128i x1 = _mm_sub_epi8(_mm_or_si128(hi, hb1), bit16);
        ple_store_i8x16_scaled(x0, vd, y + 32 * b);
        ple_store_i8x16_scaled(x1, vd, y + 32 * b + 16);
    }
}

inline void q5_1_row_sse2(const uint8_t* row, int n, float* y) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(16);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + 24 * b;
        const __m128 vd = _mm_set1_ps(ple_h2f_host(p));
        const __m128 vm = _mm_set1_ps(ple_h2f_host(p + 2));
        uint32_t qh;
        std::memcpy(&qh, p + 4, 4);
        const __m128i qs = ple_loadu_si128(p + 8);
        const __m128i lo = _mm_and_si128(qs, mask_lo);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo);
        const __m128i v0 = _mm_unpacklo_epi64(_mm_set1_epi8(static_cast<char>(qh & 0xFFu)),
                                              _mm_set1_epi8(static_cast<char>((qh >> 8) & 0xFFu)));
        const __m128i v1 = _mm_unpacklo_epi64(_mm_set1_epi8(static_cast<char>((qh >> 16) & 0xFFu)),
                                              _mm_set1_epi8(static_cast<char>((qh >> 24) & 0xFFu)));
        const __m128i hb0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(v0, bmask), zero), bit16);
        const __m128i hb1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(v1, bmask), zero), bit16);
        const __m128i x0 = _mm_or_si128(lo, hb0);
        const __m128i x1 = _mm_or_si128(hi, hb1);
        ple_store_u8x16_scale_add(x0, vd, vm, y + 32 * b);
        ple_store_u8x16_scale_add(x1, vd, vm, y + 32 * b + 16);
    }
}

inline void q8_0_row_sse2(const uint8_t* row, int n, float* y) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + 34 * b;
        const __m128 vd = _mm_set1_ps(ple_h2f_host(p));
        const __m128i q0 = ple_loadu_si128(p + 2);
        const __m128i q1 = ple_loadu_si128(p + 18);
        ple_store_i8x16_scaled(q0, vd, y + 32 * b);
        ple_store_i8x16_scaled(q1, vd, y + 32 * b + 16);
    }
}

#else

inline void iq4nl_row_sse2(const uint8_t* row, int n, float* y) {
    static constexpr int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 18 * b;
        const float d = ple_h2f_host(p);
        for (int l = 0; l < 16; ++l) {
            y[32 * b + l] = d * kv[p[2 + l] & 0xF];
            y[32 * b + l + 16] = d * kv[p[2 + l] >> 4];
        }
    }
}

inline void q5_0_row_sse2(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 22 * b;
        const float d = ple_h2f_host(p);
        uint32_t qh;
        std::memcpy(&qh, p + 2, 4);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = ((qs[j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16;
            const int x1 = ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
            y[32 * b + j] = d * x0;
            y[32 * b + j + 16] = d * x1;
        }
    }
}

inline void q5_1_row_sse2(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 24 * b;
        const float d = ple_h2f_host(p), m = ple_h2f_host(p + 2);
        uint32_t qh;
        std::memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10);
            const int x1 = (qs[j] >> 4) | ((qh >> (j + 12)) & 0x10);
            y[32 * b + j] = x0 * d + m;
            y[32 * b + j + 16] = x1 * d + m;
        }
    }
}

inline void q8_0_row_sse2(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const float d = ple_h2f_host(row + 34 * b);
        for (int l = 0; l < 32; ++l) y[32 * b + l] = d * (float) (int8_t) row[34 * b + 2 + l];
    }
}

#endif

// Precomputed 3-token context [ctx0, ctx1, ctx2] matching Engine::ple_rows() so workers read immutable inputs.
struct PleCtx3 {
    int c[3];
};

inline PleCtx3 ple_make_ctx3(int tok, int prev1, int prev2, int ple_eos, int ple_image, int image_tok_base) {
    auto pt = [&](int t) { return t >= image_tok_base ? ple_image : t; };
    PleCtx3 out;
    out.c[0] = pt(tok);
    bool cut = false;
    const int p1 = prev1 < 0 ? -1 : pt(prev1);
    cut = cut || p1 < 0 || p1 == ple_eos;
    out.c[1] = cut ? ple_eos : p1;
    const int p2 = cut || prev2 < 0 ? -1 : pt(prev2);
    cut = cut || p2 < 0 || p2 == ple_eos;
    out.c[2] = cut ? ple_eos : p2;
    return out;
}

// Rows from which the pool is asked: waking its threads takes longer than a short window's rows. On two Xeon Bronze 3106, one thread and the pool of 8: 5 rows
// 74 and 177 us, 12 rows 253 and 253, 16 rows 333 and 259, 4,096 rows 40.7 and 8.5 ms (the loops before: 106, 337 and 442 us, 52.3 ms)
constexpr int PLE_POOL_MIN = 16;
// Persistent host worker pool (lazily started on first parallel_for call with nt > 1; cleanly joined on exit).
class PleHostPool {
public:
    static PleHostPool& instance() {
        static PleHostPool pool;
        return pool;
    }

    int threads() const { return n_threads_; }

    // Execute fn(lo, hi) over disjoint sub-ranges partitioning [0, count) across up to n_threads_.
    // Main thread runs slice 0 directly; exceptions from any worker are rethrown after all workers finish.
    void parallel_for(int count, const std::function<void(int, int)>& fn) {
        if (count <= 0) return;
        const int nt = std::min(n_threads_, count);
        if (nt <= 1) {
            fn(0, count);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        ensure_started();
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_fn_ = &fn;
            active_count_ = count;
            active_nt_ = nt;
            pending_.store(nt - 1, std::memory_order_relaxed);
            worker_err_ = nullptr;
            ++gen_;
        }
        cv_.notify_all();

        std::exception_ptr main_err;
        try {
            const int hi0 = (count + nt - 1) / nt;
            fn(0, std::min(hi0, count));
        } catch (...) {
            main_err = std::current_exception();
        }

        if (pending_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
        }
        std::exception_ptr werr = worker_err_;
        worker_err_ = nullptr;
        if (main_err) std::rethrow_exception(main_err);
        if (werr) std::rethrow_exception(werr);
    }

    ~PleHostPool() {
        if (started_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            for (auto& th : workers_)
                if (th.joinable()) th.join();
        }
    }

    PleHostPool(const PleHostPool&) = delete;
    PleHostPool& operator=(const PleHostPool&) = delete;

private:
    PleHostPool() : n_threads_(ple_host_threads()) {}

    void ensure_started() {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(start_mu_);
        if (started_.load(std::memory_order_relaxed)) return;
        workers_.reserve((size_t) (n_threads_ - 1));
        for (int tid = 1; tid < n_threads_; ++tid) {
            workers_.emplace_back([this, tid] { worker_loop(tid); });
        }
        started_.store(true, std::memory_order_release);
    }

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn = nullptr;
            int count = 0, nt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != my_gen || stop_; });
                if (stop_) return;
                my_gen = gen_;
                fn = active_fn_;
                count = active_count_;
                nt = active_nt_;
            }
            if (tid < nt && fn) {
                const int chunk = (count + nt - 1) / nt;
                const int lo = tid * chunk;
                const int hi = std::min(lo + chunk, count);
                if (lo < hi) {
                    try {
                        (*fn)(lo, hi);
                    } catch (...) {
                        std::lock_guard<std::mutex> elk(err_mu_);
                        if (!worker_err_) worker_err_ = std::current_exception();
                    }
                }
                if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    int n_threads_ = 1;
    std::atomic<bool> started_{false};
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(int, int)>* active_fn_ = nullptr;
    int active_count_ = 0;
    int active_nt_ = 0;
    std::atomic<int> pending_{0};
    std::mutex call_mu_, start_mu_, mu_, done_mu_, err_mu_;
    std::condition_variable cv_, done_cv_;
    std::exception_ptr worker_err_;
    std::vector<std::thread> workers_;
};

}  // namespace q4e
