// nc_cpu_mxfp4_avx512.cpp — AVX-512F/BW/DQ/VL MXFP4 CPU expert kernels (i9-9820X / Skylake-X+).
// Isolated TU: only called when runtime CPUID confirms AVX-512 support.
#include "nc_cpu_mxfp4.hpp"
#include <cstring>
#include <immintrin.h>

namespace strata::nemochonk {

static inline float e8m0_to_f32_512(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v; std::memcpy(&v, &bits, sizeof(float)); return v;
}
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
static inline float hsum512_ps(__m512 v) noexcept {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    __m128 b = _mm_add_ps(a, _mm_movehdup_ps(a));
    b = _mm_add_ss(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(b);
}
static inline void decode_block32_512(const uint8_t* pb, __m512& q0f, __m512& q1f,
                                      const __m128i lut_2x, const __m128i mask_lo) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb));
    const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
    const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
    const __m128i qa = _mm_unpacklo_epi8(lo, hi);  // weights 0..15
    const __m128i qb = _mm_unpackhi_epi8(lo, hi);  // weights 16..31
    q0f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qa));
    q1f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qb));
}
#endif

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 total = _mm512_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_512(e));
        __m512 w0, w1; decode_block32_512(packed_row + (b << 4), w0, w1, lut_2x, mask_lo);
        const float* xb = x + (b << 5);
        __m512 ba = _mm512_mul_ps(w0, _mm512_loadu_ps(xb));
        ba = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), ba);
        total = _mm512_fmadd_ps(ba, vs, total);
    }
    return hsum512_ps(total);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K; return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    // Process each row sequentially (W1 rows are 384 B, W2 rows 2048 B) so the hardware
    // prefetcher sees contiguous streams instead of four interleaved strided row streams.
    for (int r = 0; r < 4; ++r) {
        const uint8_t* pp = packed_base + (size_t)r * packed_stride;
        const uint8_t* sp = scale_base + (size_t)r * scale_stride;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t e = sp[b];
            if (e == 0) continue;
            const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_512(e));
            __m512 w0, w1;
            decode_block32_512(pp + (b << 4), w0, w1, lut_2x, mask_lo);
            const float* xb = x + (b << 5);
            __m512 ba = _mm512_mul_ps(w0, _mm512_loadu_ps(xb));
            ba = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), ba);
            acc = _mm512_fmadd_ps(ba, vs, acc);
        }
        out4[r] = hsum512_ps(acc);
    }
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0]=out4[1]=out4[2]=out4[3]=0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm512_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_512(e));
        __m512 w0, w1; decode_block32_512(packed_row + (b << 4), w0, w1, lut_2x, mask_lo);
        w0 = _mm512_mul_ps(w0, vs);
        w1 = _mm512_mul_ps(w1, vs);
        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            acc[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), acc[m]);
            acc[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum512_ps(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)cnt; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

}  // namespace strata::nemochonk
