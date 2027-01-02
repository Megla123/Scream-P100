// test_kv_int8.cu: unit checks for the compile-time int8 KV cache build (Q4E_KV_INT8=1) of q4e_kern.cuh.
//
// The int8 layout is a separate build (-DQ4E_KV_INT8=1, KV_INT8=1 in build.sh); this file only compiles for that build.
// Plain nvcc/pytest-free executable; host checks run anywhere, the device checks use the current CUDA device (Q4E_TEST_NO_GPU=1
// runs only the host checks; without it, no CUDA device is a distinct skip exit status, not a pass). Build from the repo root with
// your CUDA 12.x toolkit and host compiler; use -arch=sm_60 (P100) or -arch=sm_61 (Titan Xp, GTX 1080 Ti):
//
//   CUDA=/path/to/cuda CXX=g++-13
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN -DQ4E_KV_INT8=1 \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_kv_int8.cu -o /tmp/test_kv_int8
//   /tmp/test_kv_int8
//
// Covers: kv_q8_scale (zero, near-zero f16-subnormal floor, normal, rounding, NaN/+inf/overflow clamp), kv_q8_store (clamps to [-127, 127], zero and
// tiny blocks, per-block scales, exactly 8 blocks a row, K and V and host rows kh/vh, null host rows, mixed NaN/+inf lanes,
// row boundaries), kv_ld4p<true> == kv_ld4p<false>, kv_up / kv_ld4 / kv_ld4<true> / kv_ld1 exact dequant, contiguous copies of a
// non-multiple-of-4 number of positions, the compile-time layout constants (kv_int8(), 136/272 bytes, 17 uint4s; fixed at
// build time, no runtime environment switch), the forced-off f16 staging switches (att_kh, qsa_vh), the copy and gather kernels (k_kv_ident, k_kv_claim, k_kv_fill, k_kv_copy,
// k_kv_claim_mt, k_kv_fill_mt, k_kv_copy_mt, k_seg_gather), including the default k_kv_fill fl-list -> k_kv_copy chain (grid 32), the identity shortcut and the kvrows rl list,
// the prepared/attention consumers (k_attn_prep, k_attn_dec2, k_w_attn_prep, k_w_attn, k_w_attn3, k_w_attn3p, k_w_attn3c, k_pf_attn,
// k_pf_qsa, k_pf_qsap, k_pf_attn3c) against a CPU dequantized-f32 reference, exactly representable fixtures, varying per-block
// scales in the fixtures, two-tier bt/Kh/Vh reads and the MS templates, staged QSA segments (both k_pf_qsa and k_pf_qsap, contiguous
// and smap-gathered, one launch and segment-by-segment), the reader's combined two-tier + staged inputs (non-empty KvTier with staged
// Ks/Vs, kv_stage_range offsets shared with Chunk::stage_rows and k_seg_gather + per-segment smap; the staged/gather launches get a
// poisoned KvTier and card rows so a read of kv_at instead of the staged rows fails; the engine's Stage/attn_qsa/own_qsa wiring itself
// is only covered end-to-end), and the int8 Q4E_CHECK guard traps in a fresh child process (all four f16-staging guards plus
// kv_q8_store's block-shape check; the trap error must be the __trap() one, not an illegal access).
// k_pf_qsa2 with int8 rows (Q4E_PF_QSA2=1) is covered by tests/test_qsa2_int8.cu.
#if !defined(Q4E_KV_INT8) || Q4E_KV_INT8 != 1
#error "test_kv_int8.cu must be compiled with -DQ4E_KV_INT8=1 (the int8 build)"
#endif
#include <cstdio>
#include "../src/q4e_kern.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "../src/q4e_win.cuh"
#include "../src/q4e_pf.cuh"

using namespace q4e;
using namespace q4e::pf;

static int g_fails = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);             \
            ++g_fails;                                                           \
        }                                                                        \
    } while (0)
#define CUCHECK(c)                                                                       \
    do {                                                                                 \
        const cudaError_t e_ = (c);                                                      \
        if (e_ != cudaSuccess) {                                                         \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #c, cudaGetErrorString(e_)); \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

// ------------------------------------------------------------------ device helpers
__global__ void t_store_rows(uint8_t* K, uint8_t* V, uint8_t* Kh, uint8_t* Vh, const float* kf, const float* vf, int rows) {
    const int i = threadIdx.x;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const size_t off = (size_t) r * kv_row_bytes();
    kv_q8_store(K + off, V + off, Kh ? Kh + off : nullptr, Vh ? Vh + off : nullptr, i, kf[r * 256 + i], vf[r * 256 + i]);
}

// the same store with other valid block shapes: blockDim 32 / 64 / 128, i = blockIdx.y * blockDim.x + threadIdx.x
__global__ void t_store_rows_bw(uint8_t* K, uint8_t* V, const float* kf, const float* vf, int rows) {
    const int r = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows || i >= 256) return;
    const size_t off = (size_t) r * kv_row_bytes();
    kv_q8_store(K + off, V + off, nullptr, nullptr, i, kf[r * 256 + i], vf[r * 256 + i]);
}

// loads through kv_ld4p<G>, kv_up, kv_ld4 and kv_ld1; cache-mismatch count for <true> vs <false>
__global__ void t_loads(const uint8_t* rows, int nrows, float* out4, float* out1, int* mismatches) {
    const int r = blockIdx.x, lane = threadIdx.x;   // 64 threads: one 4-value group each (256 / 4)
    if (r >= nrows) return;
    const uint8_t* row = rows + (size_t) r * kv_row_bytes();
    const int i4 = lane;
    const uint2 p0 = kv_ld4p<false>(row, i4), p1 = kv_ld4p<true>(row, i4);
    if (p0.x != p1.x || p0.y != p1.y) atomicAdd(mismatches, 1);
    const float4 a = kv_up(p0), b = kv_up(p1), c = kv_ld4(row, i4);
    const float4 ct = kv_ld4<true>(row, i4), cf = kv_ld4<false>(row, i4);
    if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicAdd(mismatches, 1);
    if (a.x != c.x || a.y != c.y || a.z != c.z || a.w != c.w) atomicAdd(mismatches, 1);
    if (a.x != ct.x || a.y != ct.y || a.z != ct.z || a.w != ct.w) atomicAdd(mismatches, 1);
    if (a.x != cf.x || a.y != cf.y || a.z != cf.z || a.w != cf.w) atomicAdd(mismatches, 1);
    float* o = out4 + ((size_t) r * 64 + lane) * 4;
    o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w;
    for (int j = 0; j < 4; ++j) out1[(size_t) r * 256 + 4 * i4 + j] = kv_ld1(row, 4 * i4 + j);
}

// same contiguous row copies the placement code uses (npos * kv_row_bytes_h bytes, npos not necessarily a multiple of 4)
__global__ void t_probe(int* out) {
    out[0] = Q4E_KV_INT8;
    out[1] = (int) kv_row_bytes();
    out[2] = kv_row_u4();
}

// ------------------------------------------------------------------ host reference
static uint16_t ref_scale_bits(float amax) {
    if (!(amax > 0.f) || !(amax <= 3.402823466e38f)) return 0;   // zero, negative, NaN, +inf
    const __half h = __float2half_rn(amax * (1.f / 127.f));
    uint16_t u;
    std::memcpy(&u, &h, 2);
    if (u > 0x7BFFu) u = 0x7BFFu;   // a finite amax whose scale rounds to f16 inf: largest finite f16
    if (u == 0) u = 1;
    return u;
}
static float half_from_bits(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}
static int ref_quant(float x, float s) {
    if (!(s > 0.f)) return 0;
    long q = std::lrintf(x / s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int) q;
}
static uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// ------------------------------------------------------------------ host tests
static void test_scale_host() {
    uint16_t bits = 0xAAAA;
    // zero and non-positive/non-finite amax: scale 0, bits 0
    CHECK(kv_q8_scale(0.f, bits) == 0.f && bits == 0);
    CHECK(kv_q8_scale(-0.f, bits) == 0.f && bits == 0);
    CHECK(kv_q8_scale(-1.f, bits) == 0.f && bits == 0);
    bits = 0xAAAA;
    CHECK(kv_q8_scale(NAN, bits) == 0.f && bits == 0);
    bits = 0xAAAA;
    CHECK(kv_q8_scale(INFINITY, bits) == 0.f && bits == 0);
    bits = 0xAAAA;
    CHECK(kv_q8_scale(-INFINITY, bits) == 0.f && bits == 0);
    // finite amax whose scale would round to f16 +inf: clamped to the largest finite f16 (0x7BFF), never inf/NaN
    for (float a : {1.0e9f, 3.402823466e38f}) {
        const float s = kv_q8_scale(a, bits);
        CHECK(bits == 0x7BFF);
        CHECK(s == 65504.f && std::isfinite(s));
    }
    // near-zero amax: the old scale rounded to half zero (amax < 127 * 2^-25 ~ 3.785e-6); now floored at bits 0x0001
    const float tiny[] = {1e-8f, 1e-7f, 1e-6f, 2e-6f, 3.0e-6f, 3.7e-6f};
    for (float a : tiny) {
        const float s = kv_q8_scale(a, bits);
        CHECK(bits == 1);
        CHECK(s == half_from_bits(1));   // 2^-24
        CHECK(s > 0.f && std::isfinite(s));
    }
    // normal range: same rounded f16 as amax * (1/127), returned exactly as f32
    const float vals[] = {1e-3f, 1.f, 2.f, 127.f, 1000.f, 65504.f};
    for (float a : vals) {
        const float s = kv_q8_scale(a, bits);
        CHECK(bits == ref_scale_bits(a));
        CHECK(bits != 0);
        CHECK(s == half_from_bits(bits));
        CHECK(s > 0.f);
        // amax / 127 rounded to half is within f16 relative resolution of the true scale
        CHECK(std::fabs(s * 127.f - a) <= a * 1e-3f + 1e-7f);
    }
    // 127.0 * (1/127) in f32 rounds to 1.0 -> half 0x3C00
    CHECK(kv_q8_scale(127.f, bits) == 1.f && bits == 0x3C00);
}

static void test_host_layout_compile_time() {
    // the layout is fixed by Q4E_KV_INT8 at compile time; the old Q4E_KV_INT8 environment variable is not read
    CHECK(kv_int8());
    CHECK(kv_row_hs() == 136 && kv_row_bytes_h() == 272);

    // the f16-staging switches do not exist in the int8 build (host helpers force them off, kernel checks trap);
    // Q4E_PF_QSA2 is still honoured (k_pf_qsa2 reads the int8 rows; parity and dispatch are in test_qsa2_int8.cu), so
    // qsa2_on() caches its env read here with Q4E_PF_QSA2 unset
    unsetenv("Q4E_PF_QSA2");
    CHECK(!att_kh());
    CHECK(!qsa_vh());
    CHECK(!qsa2_on());
    setenv("Q4E_ATT_KH", "1", 1);
    setenv("Q4E_PF_QSAH", "1", 1);
    CHECK(!att_kh());
    CHECK(!qsa_vh());
    unsetenv("Q4E_ATT_KH");
    unsetenv("Q4E_PF_QSAH");
}

// ------------------------------------------------------------------ device tests
template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    CUCHECK(cudaMalloc(&p, (n ? n : 1) * sizeof(T)));
    if (p) CUCHECK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}

// kernel-level copy of the K/V tier (k_kv_ident + k_kv_copy on the device, int8 layout): the
// copy kernel moves blocks of 4 positions in 16-byte units (kv_row_u4) from host-tier rows to cache slots and updates bt
static void test_kv_device_copy() {
    const size_t rbytes = kv_row_bytes_h();
    const int nb = 6, cb = 4;
    const int nrows_tier = nb * 4, nrows_card = cb * 4;
    std::vector<uint8_t> hhK((size_t) nrows_tier * rbytes), hhV((size_t) nrows_tier * rbytes);
    for (int p = 0; p < nrows_tier; ++p)
        for (size_t j = 0; j < rbytes; ++j) {
            hhK[(size_t) p * rbytes + j] = (uint8_t) ((p * 131 + j * 7 + 3) & 0xFF);
            hhV[(size_t) p * rbytes + j] = (uint8_t) ((p * 197 + j * 11 + 5) & 0xFF);
        }
    uint8_t* dhK = dalloc<uint8_t>((size_t) nrows_tier * rbytes);
    uint8_t* dhV = dalloc<uint8_t>((size_t) nrows_tier * rbytes);
    uint8_t* dcK = dalloc<uint8_t>((size_t) nrows_card * rbytes + 64);
    uint8_t* dcV = dalloc<uint8_t>((size_t) nrows_card * rbytes + 64);
    CUCHECK(cudaMemcpy(dhK, hhK.data(), hhK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dhV, hhV.data(), hhV.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemset(dcK, 0xCD, (size_t) nrows_card * rbytes + 64));
    CUCHECK(cudaMemset(dcV, 0xCD, (size_t) nrows_card * rbytes + 64));
    int* dbt = dalloc<int>(nb);
    int* down = dalloc<int>(cb);
    unsigned char* dref = dalloc<unsigned char>(cb);
    unsigned* dhand = dalloc<unsigned>(1);
    int* didn = dalloc<int>(1);
    int* dfl = dalloc<int>(1 + 2 * KV_MISS);
    KvTier kt{};
    kt.Kh = (__half*) dhK, kt.Vh = (__half*) dhV;
    kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.fl = dfl, kt.idn = didn, kt.cb = cb;
    k_kv_ident<<<256, 256>>>(kt, nb);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<int> hbt(nb), hown(cb);
    std::vector<unsigned char> href(cb);
    unsigned hhand = 0;
    int hidn = 0;
    CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(href.data(), dref, cb, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(&hhand, dhand, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(&hidn, didn, sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < nb; ++b) CHECK(hbt[b] == (b < cb ? b : -1));
    for (int s = 0; s < cb; ++s) CHECK(hown[s] == s && href[s] == 0);
    CHECK(hhand == 0 && hidn == 1);
    // a k_kv_fill list (count, blocks, slots): blocks 4, 5, 2 into slots 0, 2, 3; copy with a 2-block grid
    const int fbs[3] = {4, 5, 2}, fss[3] = {0, 2, 3}, nfl = 3;
    std::vector<int> hfl(1 + 2 * KV_MISS, 0);
    hfl[0] = nfl;
    for (int i = 0; i < nfl; ++i) hfl[1 + i] = fbs[i], hfl[1 + KV_MISS + i] = fss[i];
    CUCHECK(cudaMemcpy(dfl, hfl.data(), hfl.size() * sizeof(int), cudaMemcpyHostToDevice));
    k_kv_copy<<<2, 256>>>((__half*) dcK, (__half*) dcV, kt);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hcK((size_t) nrows_card * rbytes + 64), hcV((size_t) nrows_card * rbytes + 64);
    CUCHECK(cudaMemcpy(hcK.data(), dcK, hcK.size(), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hcV.data(), dcV, hcV.size(), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < nfl; ++i) {
        CHECK(hbt[fbs[i]] == fss[i]);
        for (int o = 0; o < 4; ++o) {
            const uint8_t* sk = hhK.data() + (size_t) (4 * fbs[i] + o) * rbytes;
            const uint8_t* sv = hhV.data() + (size_t) (4 * fbs[i] + o) * rbytes;
            const uint8_t* dk = hcK.data() + (size_t) (4 * fss[i] + o) * rbytes;
            const uint8_t* dv = hcV.data() + (size_t) (4 * fss[i] + o) * rbytes;
            CHECK(std::memcmp(dk, sk, rbytes) == 0);
            CHECK(std::memcmp(dv, sv, rbytes) == 0);
        }
    }
    // untouched slot (slot 1: rows 4..7) and the guard bytes keep 0xCD
    for (int o = 0; o < 4; ++o)
        for (size_t j = 0; j < rbytes; ++j) {
            CHECK(hcK[(size_t) (4 + o) * rbytes + j] == 0xCD);
            CHECK(hcV[(size_t) (4 + o) * rbytes + j] == 0xCD);
        }
    for (int j = 0; j < 64; ++j) {
        CHECK(hcK[(size_t) nrows_card * rbytes + j] == 0xCD);
        CHECK(hcV[(size_t) nrows_card * rbytes + j] == 0xCD);
    }
    // blocks not in the list keep the table entries k_kv_ident set
    CHECK(hbt[0] == 0 && hbt[1] == 1 && hbt[3] == 3);
    cudaFree(dhK), cudaFree(dhV), cudaFree(dcK), cudaFree(dcV), cudaFree(dbt), cudaFree(down), cudaFree(dref), cudaFree(dhand),
        cudaFree(didn), cudaFree(dfl);
}


// ------------------------------------------------------------------ layout, encoding and CPU reference helpers

static uint32_t rng_next(uint32_t& s) {
    s ^= s << 13, s ^= s >> 17, s ^= s << 5;
    return s;
}

// values exactly representable both as f16 and as int8 * scale (q in [-127, 127], every 32-block has a +-127 so its scale is
// exactly the chosen power of two). Per-block scales vary (the uniform 0.0625 fixture could not catch a consumer reading a
// neighbouring block's scale).
static void make_eq_rows(std::vector<float>& kf, std::vector<float>& vf, int nrows, uint32_t seed) {
    static const float scales[4] = {0.03125f, 0.0625f, 0.125f, 0.25f};
    kf.resize((size_t) nrows * 256);
    vf.resize((size_t) nrows * 256);
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (int r = 0; r < nrows; ++r) {
        for (int blk = 0; blk < 8; ++blk) {
            const float sk = scales[(int) (rng_next(s) & 3)], sv = scales[(int) (rng_next(s) & 3)];
            const int kmax = (int) (rng_next(s) & 31), vmax = (int) (rng_next(s) & 31);
            for (int l = 0; l < 32; ++l) {
                int qk = (int) (rng_next(s) % 255) - 127;
                int qv = (int) (rng_next(s) % 255) - 127;
                if (l == kmax) qk = (int) (rng_next(s) & 1) ? 127 : -127;
                if (l == vmax) qv = (int) (rng_next(s) & 1) ? 127 : -127;
                kf[(size_t) r * 256 + 32 * blk + l] = (float) qk * sk;
                vf[(size_t) r * 256 + 32 * blk + l] = (float) qv * sv;
            }
        }
    }
}

// the fixture must really vary its block scales (see make_eq_rows)
static void check_eq_rows_varied(const std::vector<float>& kf, const std::vector<float>& vf, int nrows) {
    uint16_t first = 0, firstv = 0;
    bool varied = false;
    for (int r = 0; r < nrows; ++r)
        for (int b = 0; b < 8; ++b) {
            float ak = 0.f, av = 0.f;
            for (int l = 0; l < 32; ++l) {
                ak = std::fmax(ak, std::fabs(kf[(size_t) r * 256 + 32 * b + l]));
                av = std::fmax(av, std::fabs(vf[(size_t) r * 256 + 32 * b + l]));
            }
            const uint16_t bk = ref_scale_bits(ak), bv = ref_scale_bits(av);
            if (r == 0 && b == 0) first = bk, firstv = bv;
            if (bk != first || bv != firstv) varied = true;
        }
    CHECK(varied);
}

// encode rows in the int8 layout (values here are exactly representable)
static void enc_rows(const std::vector<float>& vals, int nrows, std::vector<uint8_t>& out) {
    const size_t rb = kv_row_bytes_h();
    out.assign((size_t) nrows * rb, 0);
    for (int r = 0; r < nrows; ++r) {
        uint8_t* row = out.data() + (size_t) r * rb;
        for (int b = 0; b < 8; ++b) {
            float amax = 0.f;
            for (int l = 0; l < 32; ++l) amax = std::fmax(amax, std::fabs(vals[(size_t) r * 256 + 32 * b + l]));
            uint16_t bits;
            const float sc = kv_q8_scale(amax, bits);
            row[256 + 2 * b] = (uint8_t) (bits & 0xFF);
            row[256 + 2 * b + 1] = (uint8_t) (bits >> 8);
            for (int l = 0; l < 32; ++l)
                row[32 * b + l] = (uint8_t) (int8_t) ref_quant(vals[(size_t) r * 256 + 32 * b + l], sc);
        }
    }
}

static float deq_ref(const uint8_t* row, int i) {
    return (float) (int8_t) row[i] * half_from_bits(rd16(row + 256 + 2 * (i >> 5)));
}

// query/gate rows: q small (moderate softmax scores), gate in [-1, 1]
static void make_qkv_floats(std::vector<float>& qkv, int T, uint32_t seed) {
    qkv.resize((size_t) T * 4608);
    uint32_t s = seed ? seed : 0x1234567u;
    for (size_t i = 0; i < qkv.size(); ++i) {
        const size_t within = i % 512;
        const int v = (int) (rng_next(s) % 201) - 100;
        qkv[i] = within < 256 ? (float) v * 0.0025f : (float) v * 0.01f;
    }
}

static bool approx(float a, float b) { return std::fabs(a - b) <= 3e-3f * std::max(std::fabs(a), std::fabs(b)) + 2e-4f; }

// CPU reference attention over positions pos (already the rows to attend): one head, 256 dims, f32 sums, double exp
static void ref_attn_head(const std::vector<float>& kf, const std::vector<float>& vf, const std::vector<int>& pos, const float* qh, float scale,
                          float* out) {
    const int n = (int) pos.size();
    std::vector<double> sc(n), e(n);
    double mx = -1e300;
    for (int j = 0; j < n; ++j) {
        const int p = pos[j];
        float a = 0.f;
        for (int i = 0; i < 256; ++i) a += qh[i] * kf[(size_t) p * 256 + i];
        a *= scale;
        sc[j] = a;
        if (a > mx) mx = a;
    }
    double sum = 0.0;
    for (int j = 0; j < n; ++j) e[j] = std::exp(sc[j] - mx), sum += e[j];
    for (int d = 0; d < 256; ++d) {
        double acc = 0.0;
        for (int j = 0; j < n; ++j) acc += e[j] * (double) vf[(size_t) pos[j] * 256 + d];
        const double g = 1.0 / (1.0 + std::exp(-(double) qh[256 + d]));
        out[d] = (float) (acc / sum * g);
    }
}

// ------------------------------------------------------------------ special-value store test (L5)
static void test_store_special() {
    const int rows = 4;
    const size_t rb = kv_row_bytes_h();
    CHECK(rb == 272);
    std::vector<float> kf((size_t) rows * 256, 0.f), vf((size_t) rows * 256, 0.f);
    // row 0 K: block 0 finite siblings + one NaN; block 1 finite siblings + +inf; block 2 finite + -inf;
    //          block 3 all NaN; blocks 4..7 finite normal
    for (int i = 0; i < 256; ++i) {
        const int b = i >> 5;
        float k = 0.1f * (float) ((i % 7) - 3), v = 0.2f * (float) ((i % 5) - 2);
        if (b == 0) k = (i == 5) ? NAN : 0.25f * (float) ((i % 9) - 4);
        if (b == 1) k = (i == 37) ? INFINITY : 0.5f * (float) ((i % 11) - 5);
        if (b == 2) k = (i == 70) ? -INFINITY : 0.75f * (float) ((i % 6) - 2);
        if (b == 3) k = NAN;
        kf[(size_t) 0 * 256 + i] = k;
        vf[(size_t) 0 * 256 + i] = v;
    }
    // row 1: finite normal (V has +inf in block 7, NaN in block 2; K finite)
    for (int i = 0; i < 256; ++i) {
        const int b = i >> 5;
        kf[(size_t) 1 * 256 + i] = 0.3f * (float) ((i % 13) - 6);
        float v = 0.4f * (float) ((i % 17) - 8);
        if (b == 7 && i == 7 * 32 + 7) v = INFINITY;
        if (b == 2 && i == 66) v = NAN;
        vf[(size_t) 1 * 256 + i] = v;
    }
    // rows 2, 3: finite
    for (int i = 0; i < 256; ++i) {
        kf[(size_t) 2 * 256 + i] = 0.05f * (float) ((i % 23) - 11);
        vf[(size_t) 2 * 256 + i] = -0.07f * (float) ((i % 19) - 9);
        kf[(size_t) 3 * 256 + i] = (float) ((i % 255) - 127) * 0.0625f;
        vf[(size_t) 3 * 256 + i] = (float) ((i % 255) - 127) * 0.03125f;
    }
    uint8_t *dK = dalloc<uint8_t>(rows * rb + 64), *dV = dalloc<uint8_t>(rows * rb + 64);
    uint8_t *dKh = dalloc<uint8_t>(rows * rb + 64), *dVh = dalloc<uint8_t>(rows * rb + 64);
    CUCHECK(cudaMemset(dK + rows * rb, 0xAB, 64));
    CUCHECK(cudaMemset(dV + rows * rb, 0xAB, 64));
    float *dkf = dalloc<float>((size_t) rows * 256), *dvf = dalloc<float>((size_t) rows * 256);
    CUCHECK(cudaMemcpy(dkf, kf.data(), kf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dvf, vf.data(), vf.size() * sizeof(float), cudaMemcpyHostToDevice));
    t_store_rows<<<rows, 256>>>(dK, dV, dKh, dVh, dkf, dvf, rows);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hK(rows * rb), hV(rows * rb), hKh(rows * rb), hVh(rows * rb);
    CUCHECK(cudaMemcpy(hK.data(), dK, rows * rb, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hV.data(), dV, rows * rb, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hKh.data(), dKh, rows * rb, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hVh.data(), dVh, rows * rb, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hK.data(), hKh.data(), rows * rb) == 0);
    CHECK(std::memcmp(hV.data(), hVh.data(), rows * rb) == 0);
    // row 0 K, block 0: finite siblings keep their scale and values; the NaN lane stores 0
    {
        const uint8_t* row = hK.data();
        float amax = 0.f;
        for (int l = 0; l < 32; ++l) amax = std::fmax(amax, std::fabs(kf[l]));
        uint16_t sb;
        const float sc = kv_q8_scale(amax, sb);
        CHECK(rd16(row + 256) == sb && sb != 0);
        for (int l = 0; l < 32; ++l) {
            const int q = (int8_t) row[l];
            if (l == 5) CHECK(q == 0);   // NaN lane only
            else CHECK(q == ref_quant(kf[l], sc));
        }
        // block 1: +inf lane zeroes the whole 32-value block (scale 0, all q 0)
        CHECK(rd16(row + 256 + 2) == 0);
        for (int l = 0; l < 32; ++l) CHECK(row[32 + l] == 0);
        // block 2: -inf lane likewise
        CHECK(rd16(row + 256 + 4) == 0);
        for (int l = 0; l < 32; ++l) CHECK(row[64 + l] == 0);
        // block 3: all NaN -> scale 0, all q 0
        CHECK(rd16(row + 256 + 6) == 0);
        for (int l = 0; l < 32; ++l) CHECK(row[96 + l] == 0);
        // finite blocks 4..7 use the normal reference
        for (int b = 4; b < 8; ++b) {
            float am = 0.f;
            for (int l = 0; l < 32; ++l) am = std::fmax(am, std::fabs(kf[32 * b + l]));
            uint16_t bits;
            const float s = kv_q8_scale(am, bits);
            CHECK(rd16(row + 256 + 2 * b) == bits);
            for (int l = 0; l < 32; ++l) CHECK((int) (int8_t) row[32 * b + l] == ref_quant(kf[32 * b + l], s));
        }
        // row 0 V is finite: every block scales normally
        const uint8_t* vrow = hV.data();
        for (int b = 0; b < 8; ++b) {
            float am = 0.f;
            for (int l = 0; l < 32; ++l) am = std::fmax(am, std::fabs(vf[32 * b + l]));
            uint16_t bits;
            const float s = kv_q8_scale(am, bits);
            CHECK(rd16(vrow + 256 + 2 * b) == bits);
            for (int l = 0; l < 32; ++l) CHECK((int) (int8_t) vrow[32 * b + l] == ref_quant(vf[32 * b + l], s));
        }
    }
    // row 1 V: block 2 NaN lane -> 0 only there; block 7 +inf -> all 0
    {
        const uint8_t* vrow = hV.data() + rb;
        const uint8_t* krow = hK.data() + rb;
        (void) krow;
        // block 2 finite siblings + NaN at lane 2 (i=66): 66 = 2*32 + 2
        float am = 0.f;
        for (int l = 0; l < 32; ++l) am = std::fmax(am, std::fabs(vf[256 + 64 + l]));
        uint16_t bits;
        const float s = kv_q8_scale(am, bits);
        CHECK(rd16(vrow + 256 + 4) == bits && bits != 0);
        for (int l = 0; l < 32; ++l) CHECK((int) (int8_t) vrow[64 + l] == (l == 2 ? 0 : ref_quant(vf[256 + 64 + l], s)));
        CHECK(rd16(vrow + 256 + 14) == 0);
        for (int l = 0; l < 32; ++l) CHECK(vrow[224 + l] == 0);
    }
    // guard bytes intact
    uint8_t guard[64];
    CUCHECK(cudaMemcpy(guard, dK + rows * rb, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);
    CUCHECK(cudaMemcpy(guard, dV + rows * rb, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);
    cudaFree(dK), cudaFree(dV), cudaFree(dKh), cudaFree(dVh), cudaFree(dkf), cudaFree(dvf);
}

// ------------------------------------------------------------------ k_kv_claim, k_kv_fill (direct copy), k_seg_gather in the int8 layout
static void test_kv_claim_fill_gather() {
    const size_t rb = kv_row_bytes_h();
    CHECK(rb == 272u);
    // source rows (bytes distinct): 40 rows of K and V
    const int nrows = 40;
    std::vector<uint8_t> hK((size_t) nrows * rb), hV((size_t) nrows * rb);
    for (int p = 0; p < nrows; ++p)
        for (size_t j = 0; j < rb; ++j) {
            hK[(size_t) p * rb + j] = (uint8_t) ((p * 37 + j * 13 + 1) & 0xFF);
            hV[(size_t) p * rb + j] = (uint8_t) ((p * 53 + j * 17 + 7) & 0xFF);
        }
    uint8_t* dSrcK = dalloc<uint8_t>((size_t) nrows * rb);
    uint8_t* dSrcV = dalloc<uint8_t>((size_t) nrows * rb);
    CUCHECK(cudaMemcpy(dSrcK, hK.data(), hK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dSrcV, hV.data(), hV.size(), cudaMemcpyHostToDevice));

    // ---- k_seg_gather: blocks 2, 0 into destination blocks 0, 1 (block 2 stays untouched)
    {
        std::vector<int> hlist = {2, 0};
        int* dlist = dalloc<int>(2);
        int* dcnt = dalloc<int>(1);
        CUCHECK(cudaMemcpy(dlist, hlist.data(), 2 * sizeof(int), cudaMemcpyHostToDevice));
        int one = 2;
        CUCHECK(cudaMemcpy(dcnt, &one, sizeof(int), cudaMemcpyHostToDevice));
        uint8_t* dKs = dalloc<uint8_t>(3 * 4 * rb + 64);
        uint8_t* dVs = dalloc<uint8_t>(3 * 4 * rb + 64);
        CUCHECK(cudaMemset(dKs, 0xCD, 3 * 4 * rb + 64));
        CUCHECK(cudaMemset(dVs, 0xCD, 3 * 4 * rb + 64));
        k_seg_gather<<<1, 256>>>((const __half*) dSrcK, (const __half*) dSrcV, dlist, dcnt, (__half*) dKs, (__half*) dVs);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hdK(3 * 4 * rb + 64), hdV(3 * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hdK.data(), dKs, hdK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hdV.data(), dVs, hdV.size(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 2; ++i)
            for (int o = 0; o < 4; ++o) {
                const size_t src = (size_t) (4 * hlist[i] + o) * rb, dst = (size_t) (4 * i + o) * rb;
                CHECK(std::memcmp(hdK.data() + dst, hK.data() + src, rb) == 0);
                CHECK(std::memcmp(hdV.data() + dst, hV.data() + src, rb) == 0);
            }
        for (size_t j = 0; j < 4 * rb; ++j) {
            CHECK(hdK[8 * rb + j] == 0xCD);   // destination block 2 untouched
            CHECK(hdV[8 * rb + j] == 0xCD);
        }
        for (int j = 0; j < 64; ++j) {
            CHECK(hdK[12 * rb + j] == 0xCD);
            CHECK(hdV[12 * rb + j] == 0xCD);
        }
        cudaFree(dlist), cudaFree(dcnt), cudaFree(dKs), cudaFree(dVs);
    }

    // ---- k_kv_claim: one slot holding block 0, window positions 5..6 needs block 1; slot 0 is handed to block 1 and
    //      block 1's earlier row (position 4) is copied from the host tier into the slot's row 0
    {
        const int cb = 1, nb = 4;
        uint8_t* dKh = dalloc<uint8_t>(8 * rb);
        uint8_t* dVh = dalloc<uint8_t>(8 * rb);
        CUCHECK(cudaMemcpy(dKh, hK.data(), 8 * rb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVh, hV.data(), 8 * rb, cudaMemcpyHostToDevice));
        uint8_t* dKc = dalloc<uint8_t>(cb * 4 * rb + 64);
        uint8_t* dVc = dalloc<uint8_t>(cb * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc, 0xCD, cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc, 0xCD, cb * 4 * rb + 64));
        int* dbt = dalloc<int>(nb);
        int* down = dalloc<int>(cb);
        unsigned* dhand = dalloc<unsigned>(1);
        unsigned char* dref = dalloc<unsigned char>(cb);
        int* didn = dalloc<int>(1);
        std::vector<int> hbt = {0, -1, -1, -1};
        std::vector<int> hown = {0};
        unsigned hhand = 0;
        int hidn = 0;
        CUCHECK(cudaMemcpy(dbt, hbt.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down, hown.data(), cb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand, &hhand, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref, &hidn, 1, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn, &hidn, sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.idn = didn, kt.cb = cb;
        int* dpos = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int pos0 = 5, T = 2;
        CUCHECK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &T, sizeof(int), cudaMemcpyHostToDevice));
        k_kv_claim<<<1, 32>>>((__half*) dKc, (__half*) dVc, kt, dpos, dT);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(&hhand, dhand, sizeof(unsigned), cudaMemcpyDeviceToHost));
        CHECK(hbt[1] == 0 && hbt[0] == -1 && hown[0] == 1 && hhand == 1);
        std::vector<uint8_t> hcK(cb * 4 * rb + 64), hcV(cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hcK.data(), hK.data() + 4 * rb, rb) == 0);   // position 4 -> slot 0 row 0
        CHECK(std::memcmp(hcV.data(), hV.data() + 4 * rb, rb) == 0);
        for (size_t j = 0; j < 3 * rb + 64; ++j) {
            CHECK(hcK[rb + j] == 0xCD);
            CHECK(hcV[rb + j] == 0xCD);
        }
        cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dbt), cudaFree(down), cudaFree(dhand), cudaFree(dref),
            cudaFree(didn), cudaFree(dpos), cudaFree(dT);
    }

    // ---- k_kv_fill's own copy branch (kt.fl == nullptr): two cards slots, block 2 picked for every k_kv_fill entry
    {
        const int cb = 2, nb = 8;
        uint8_t* dKh = dalloc<uint8_t>((size_t) nb * 4 * rb);
        uint8_t* dVh = dalloc<uint8_t>((size_t) nb * 4 * rb);
        CUCHECK(cudaMemcpy(dKh, hK.data(), (size_t) nb * 4 * rb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVh, hV.data(), (size_t) nb * 4 * rb, cudaMemcpyHostToDevice));
        uint8_t* dKc = dalloc<uint8_t>(cb * 4 * rb + 64);
        uint8_t* dVc = dalloc<uint8_t>(cb * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc, 0xCD, cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc, 0xCD, cb * 4 * rb + 64));
        int* dbt = dalloc<int>(nb);
        int* down = dalloc<int>(cb);
        unsigned* dhand = dalloc<unsigned>(1);
        unsigned char* dref = dalloc<unsigned char>(cb);
        int* didn = dalloc<int>(1);
        std::vector<int> hbt(nb, -1), hown = {0, 1};
        unsigned hhand = 0;
        int hidn = 0;
        std::vector<unsigned char> href(cb, 0);
        CUCHECK(cudaMemcpy(dbt, hbt.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down, hown.data(), cb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand, &hhand, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref, href.data(), cb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn, &hidn, sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.idn = didn, kt.cb = cb;
        std::vector<int> hpl((size_t) QSA_PL, 9);   // position 9 -> block 2
        int* dpl = dalloc<int>(QSA_PL);
        int* dpln = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int one = 1;
        CUCHECK(cudaMemcpy(dpl, hpl.data(), QSA_PL * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpln, &one, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &one, sizeof(int), cudaMemcpyHostToDevice));
        k_kv_fill<<<1, 1024>>>((__half*) dKc, (__half*) dVc, kt, dpl, dpln, QSA_PL, dT, KV_MISS);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hbt[2] == 0);   // first slot handed to the missing block
        for (int b = 0; b < nb; ++b)
            if (b != 2) CHECK(hbt[b] == -1);
        std::vector<uint8_t> hcK(cb * 4 * rb + 64), hcV(cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        for (int o = 0; o < 4; ++o) {
            CHECK(std::memcmp(hcK.data() + (size_t) o * rb, hK.data() + (size_t) (8 + o) * rb, rb) == 0);
            CHECK(std::memcmp(hcV.data() + (size_t) o * rb, hV.data() + (size_t) (8 + o) * rb, rb) == 0);
        }
        for (size_t j = 0; j < 4 * rb + 64; ++j) {
            CHECK(hcK[4 * rb + j] == 0xCD);   // slot 1 untouched
            CHECK(hcV[4 * rb + j] == 0xCD);
        }
        cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dbt), cudaFree(down), cudaFree(dhand), cudaFree(dref),
            cudaFree(didn), cudaFree(dpl), cudaFree(dpln), cudaFree(dT);
    }
    cudaFree(dSrcK), cudaFree(dSrcV);
}

// k_kv_fill's default fl-list -> k_kv_copy chain (the production pair: k_kv_fill does not copy or update bt, k_kv_copy
// copies every listed block and points bt at its slot), the idn shortcut, and the kvrows rl list.
static void test_kv_fill_chain() {
    const size_t rb = kv_row_bytes_h();
    const int nrows = 32;
    std::vector<uint8_t> hK((size_t) nrows * rb), hV((size_t) nrows * rb);
    for (int p = 0; p < nrows; ++p)
        for (size_t j = 0; j < rb; ++j) {
            hK[(size_t) p * rb + j] = (uint8_t) ((p * 37 + j * 13 + 1) & 0xFF);
            hV[(size_t) p * rb + j] = (uint8_t) ((p * 53 + j * 17 + 7) & 0xFF);
        }
    uint8_t* dKh = dalloc<uint8_t>((size_t) nrows * rb);
    uint8_t* dVh = dalloc<uint8_t>((size_t) nrows * rb);
    CUCHECK(cudaMemcpy(dKh, hK.data(), hK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVh, hV.data(), hV.size(), cudaMemcpyHostToDevice));

    // ---- case A: identity shortcut, then fl-list fill (three blocks, four slots) and k_kv_copy<<<32,256>>>
    {
        const int nb = 8, cb = 4;
        uint8_t* dKc = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        uint8_t* dVc = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc, 0xEE, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc, 0xEE, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemcpy(dKc, hK.data(), (size_t) cb * 4 * rb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVc, hV.data(), (size_t) cb * 4 * rb, cudaMemcpyHostToDevice));
        int* dbt = dalloc<int>(nb);
        int* down = dalloc<int>(cb);
        unsigned* dhand = dalloc<unsigned>(1);
        unsigned char* dref = dalloc<unsigned char>(cb);
        int* didn = dalloc<int>(1);
        int* dfl = dalloc<int>(1 + 2 * KV_MISS);
        CUCHECK(cudaMemset(dfl, 0xA5, (size_t) (1 + 2 * KV_MISS) * sizeof(int)));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.fl = dfl, kt.idn = didn, kt.cb = cb;
        k_kv_ident<<<1, 128>>>(kt, nb);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<int> hpl((size_t) QSA_PL, 8);   // block 2, on the card
        int* dpl = dalloc<int>(QSA_PL);
        int* dpln = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int one = 1;
        CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpln, &one, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &one, sizeof(int), cudaMemcpyHostToDevice));
        int hfl0 = -1;
        CUCHECK(cudaMemcpy(dfl, &hfl0, sizeof(int), cudaMemcpyHostToDevice));
        k_kv_fill<<<1, 1024>>>((__half*) dKc, (__half*) dVc, kt, dpl, dpln, QSA_PL, dT, KV_MISS);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(&hfl0, dfl, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hfl0 == 0);   // idn: fl[0] = 0, no slot taken, bt untouched
        std::vector<int> hbt(nb), hown(cb);
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
        for (int b = 0; b < nb; ++b) CHECK(hbt[b] == (b < cb ? b : -1));
        for (int s = 0; s < cb; ++s) CHECK(hown[s] == s);
        std::vector<uint8_t> hcK((size_t) cb * 4 * rb + 64), hcV((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hcK.data(), hK.data(), (size_t) cb * 4 * rb) == 0);
        CHECK(std::memcmp(hcV.data(), hV.data(), (size_t) cb * 4 * rb) == 0);

        // clear the identity and list blocks 4, 5, 6 in the scanned entries pl[4*k]
        int zero = 0;
        CUCHECK(cudaMemcpy(didn, &zero, sizeof(int), cudaMemcpyHostToDevice));
        std::fill(hpl.begin(), hpl.end(), 16);
        hpl[4] = 20;
        hpl[8] = 24;
        CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
        hfl0 = -1;
        CUCHECK(cudaMemcpy(dfl, &hfl0, sizeof(int), cudaMemcpyHostToDevice));
        k_kv_fill<<<1, 1024>>>((__half*) dKc, (__half*) dVc, kt, dpl, dpln, QSA_PL, dT, KV_MISS);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<int> hfl(1 + 2 * KV_MISS);
        CUCHECK(cudaMemcpy(hfl.data(), dfl, hfl.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hfl[0] == 3);
        const int missA[3] = {hfl[1], hfl[2], hfl[3]};
        const int slotA[3] = {hfl[1 + KV_MISS], hfl[2 + KV_MISS], hfl[3 + KV_MISS]};
        bool seenBlk[8] = {}, seenSlot[4] = {};
        for (int i = 0; i < 3; ++i) {
            CHECK(missA[i] >= 4 && missA[i] <= 6 && !seenBlk[missA[i]]);
            seenBlk[missA[i]] = true;
            CHECK(slotA[i] >= 0 && slotA[i] < cb && !seenSlot[slotA[i]]);
            seenSlot[slotA[i]] = true;
        }
        CHECK(seenBlk[4] && seenBlk[5] && seenBlk[6]);
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hbt[0] == -1 && hbt[1] == -1 && hbt[2] == -1 && hbt[3] == 3 && hbt[7] == -1);
        for (int i = 0; i < 3; ++i) {
            CHECK(hbt[missA[i]] == -2);   // k_kv_copy still has to fill the row and point bt
            CHECK(hown[slotA[i]] == missA[i]);
        }
        // k_kv_fill with fl did not copy: all card slots still hold their earlier rows
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hcK.data(), hK.data(), (size_t) cb * 4 * rb) == 0);
        CHECK(std::memcmp(hcV.data(), hV.data(), (size_t) cb * 4 * rb) == 0);
        k_kv_copy<<<32, 256>>>((__half*) dKc, (__half*) dVc, kt);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        CHECK(hbt[0] == -1 && hbt[1] == -1 && hbt[2] == -1 && hbt[3] == 3 && hbt[7] == -1);
        int slotBlk[4] = {-1, -1, -1, -1};
        slotBlk[3] = 3;
        for (int i = 0; i < 3; ++i) {
            CHECK(hbt[missA[i]] == slotA[i]);
            slotBlk[slotA[i]] = missA[i];
        }
        for (int s = 0; s < cb; ++s) {
            CHECK(slotBlk[s] >= 0);
            for (int o = 0; o < 4; ++o) {
                CHECK(std::memcmp(hcK.data() + (size_t) (4 * s + o) * rb, hK.data() + (size_t) (4 * slotBlk[s] + o) * rb, rb) == 0);
                CHECK(std::memcmp(hcV.data() + (size_t) (4 * s + o) * rb, hV.data() + (size_t) (4 * slotBlk[s] + o) * rb, rb) == 0);
            }
        }
        for (size_t j = (size_t) cb * 4 * rb; j < hcK.size(); ++j) CHECK(hcK[j] == 0xEE && hcV[j] == 0xEE);
        cudaFree(dKc), cudaFree(dVc), cudaFree(dbt), cudaFree(down), cudaFree(dhand), cudaFree(dref), cudaFree(didn), cudaFree(dfl),
            cudaFree(dpl), cudaFree(dpln), cudaFree(dT);
    }

    // ---- case B: fl + rl (kvrows): k_kv_fill sets bt and resolves rl from bt (and k_kv_copy copies the rows later)
    {
        const int nb = 8, cb = 2;
        uint8_t* dKc = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        uint8_t* dVc = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc, 0xEE, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc, 0xEE, (size_t) cb * 4 * rb + 64));
        int* dbt = dalloc<int>(nb);
        int* down = dalloc<int>(cb);
        unsigned* dhand = dalloc<unsigned>(1);
        unsigned char* dref = dalloc<unsigned char>(cb);
        int* didn = dalloc<int>(1);
        int* dfl = dalloc<int>(1 + 2 * KV_MISS);
        int* drl = dalloc<int>(QSA_PL);
        std::vector<int> hbt = {0, 1, -1, -1, -1, -1, -1, -1}, hown = {0, 1};
        unsigned hhand = 0;
        int zero = 0;
        std::vector<unsigned char> href(cb, 0);
        CUCHECK(cudaMemcpy(dbt, hbt.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down, hown.data(), cb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand, &hhand, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref, href.data(), cb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn, &zero, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemset(dfl, 0xA5, (size_t) (1 + 2 * KV_MISS) * sizeof(int)));
        CUCHECK(cudaMemset(drl, 0x5A, QSA_PL * sizeof(int)));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.fl = dfl, kt.idn = didn, kt.rl = drl, kt.cb = cb;
        // scanned entries pl[4*k]: hpl[0]=8 (block 2) and every other scanned entry 16 (block 4) -> misses {2, 4}
        // rl list pl[0..3]: 8 (block 2), 17 (block 4 row 1), 5 (block 1, evicted -> host row 5), 16 (block 4 row 0)
        std::vector<int> hpl((size_t) QSA_PL, 16);
        hpl[0] = 8;
        hpl[1] = 17;
        hpl[2] = 5;
        hpl[3] = 16;
        int* dpl = dalloc<int>(QSA_PL);
        int* dpln = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int nlist = 4, one = 1;
        CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpln, &nlist, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &one, sizeof(int), cudaMemcpyHostToDevice));
        k_kv_fill<<<1, 1024>>>((__half*) dKc, (__half*) dVc, kt, dpl, dpln, QSA_PL, dT, KV_MISS);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<int> hfl(1 + 2 * KV_MISS), hrl(QSA_PL);
        CUCHECK(cudaMemcpy(hfl.data(), dfl, hfl.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hrl.data(), drl, hrl.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hfl[0] == 2);
        int s2 = -1, s4 = -1;
        for (int i = 0; i < 2; ++i) {
            if (hfl[1 + i] == 2) s2 = hfl[1 + KV_MISS + i];
            if (hfl[1 + i] == 4) s4 = hfl[1 + KV_MISS + i];
        }
        CHECK(s2 >= 0 && s4 >= 0 && s2 != s4 && s2 < cb && s4 < cb);
        CHECK(hrl[0] == 4 * s2 + 0);
        CHECK(hrl[1] == 4 * s4 + 1);
        CHECK(hrl[2] == ~5);
        CHECK(hrl[3] == 4 * s4 + 0);
        for (int j = 4; j < QSA_PL; ++j) CHECK(hrl[j] == (int) 0x5A5A5A5Au);   // only pln[0] entries resolved
        CHECK(hbt[0] == -1 && hbt[1] == -1 && hbt[2] == s2 && hbt[4] == s4);
        for (int b = 3; b < nb; ++b)
            if (b != 4) CHECK(hbt[b] == -1);
        CHECK(hown[s2] == 2 && hown[s4] == 4);
        std::vector<uint8_t> hcK((size_t) cb * 4 * rb + 64), hcV((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < (size_t) cb * 4 * rb + 64; ++j) CHECK(hcK[j] == 0xEE && hcV[j] == 0xEE);   // not copied yet
        k_kv_copy<<<32, 256>>>((__half*) dKc, (__half*) dVc, kt);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hcK.data(), dKc, hcK.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV.data(), dVc, hcV.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hbt[2] == s2 && hbt[4] == s4 && hbt[0] == -1 && hbt[1] == -1);
        for (int o = 0; o < 4; ++o) {
            CHECK(std::memcmp(hcK.data() + (size_t) (4 * s2 + o) * rb, hK.data() + (size_t) (8 + o) * rb, rb) == 0);
            CHECK(std::memcmp(hcV.data() + (size_t) (4 * s2 + o) * rb, hV.data() + (size_t) (8 + o) * rb, rb) == 0);
            CHECK(std::memcmp(hcK.data() + (size_t) (4 * s4 + o) * rb, hK.data() + (size_t) (16 + o) * rb, rb) == 0);
            CHECK(std::memcmp(hcV.data() + (size_t) (4 * s4 + o) * rb, hV.data() + (size_t) (16 + o) * rb, rb) == 0);
        }
        cudaFree(dKc), cudaFree(dVc), cudaFree(dbt), cudaFree(down), cudaFree(dhand), cudaFree(dref), cudaFree(didn), cudaFree(dfl),
            cudaFree(drl), cudaFree(dpl), cudaFree(dpln), cudaFree(dT);
    }
    cudaFree(dKh), cudaFree(dVh);
}

// ------------------------------------------------------------------ multi-window copy kernels (k_kv_claim_mt, k_kv_fill_mt, k_kv_copy_mt)
static void test_kv_mt() {
    const size_t rb = kv_row_bytes_h();
    const int nrows = 32;   // 8 blocks of 4 positions
    std::vector<uint8_t> hK((size_t) nrows * rb), hV((size_t) nrows * rb);
    for (int p = 0; p < nrows; ++p)
        for (size_t j = 0; j < rb; ++j) {
            hK[(size_t) p * rb + j] = (uint8_t) ((p * 41 + j * 7 + 3) & 0xFF);
            hV[(size_t) p * rb + j] = (uint8_t) ((p * 59 + j * 11 + 5) & 0xFF);
        }
    uint8_t* dKh = dalloc<uint8_t>((size_t) nrows * rb);
    uint8_t* dVh = dalloc<uint8_t>((size_t) nrows * rb);
    CUCHECK(cudaMemcpy(dKh, hK.data(), hK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVh, hV.data(), hV.size(), cudaMemcpyHostToDevice));

    // ---- k_kv_claim_mt: entry 0 (slot 0, host-tiered) holds block 0 and its window 5..6 takes slot 0 for block 1, copying
    //      block 1's earlier row 4 from host memory; entry 1 (slot 1, no tier) is left alone
    {
        const int nb = 4, cb0 = 1, cb1 = 2;
        uint8_t* dKc0 = dalloc<uint8_t>((size_t) cb0 * 4 * rb + 64);
        uint8_t* dVc0 = dalloc<uint8_t>((size_t) cb0 * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc0, 0xCD, (size_t) cb0 * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc0, 0xCD, (size_t) cb0 * 4 * rb + 64));
        int* dbt0 = dalloc<int>(nb);
        int* down0 = dalloc<int>(cb0);
        unsigned* dhand0 = dalloc<unsigned>(1);
        unsigned char* dref0 = dalloc<unsigned char>(cb0);
        int* didn0 = dalloc<int>(1);
        std::vector<int> hbt0 = {0, -1, -1, -1}, hown0 = {0};
        unsigned hhand0 = 0;
        unsigned char href0 = 0;
        int hidn0 = 0;
        CUCHECK(cudaMemcpy(dbt0, hbt0.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down0, hown0.data(), cb0 * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand0, &hhand0, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref0, &href0, 1, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn0, &hidn0, sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt0{};
        kt0.Kh = (__half*) dKh, kt0.Vh = (__half*) dVh;
        kt0.bt = dbt0, kt0.own = down0, kt0.hand = dhand0, kt0.ref = dref0, kt0.idn = didn0, kt0.cb = cb0;
        uint8_t* dKc1 = dalloc<uint8_t>((size_t) cb1 * 4 * rb + 64);
        uint8_t* dVc1 = dalloc<uint8_t>((size_t) cb1 * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc1, 0xAB, (size_t) cb1 * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc1, 0xAB, (size_t) cb1 * 4 * rb + 64));
        SPtr hsp[2]{};
        hsp[0].Kc = (__half*) dKc0, hsp[0].Vc = (__half*) dVc0, hsp[0].kt = kt0;
        hsp[1].Kc = (__half*) dKc1, hsp[1].Vc = (__half*) dVc1;   // kt zero: bt null, every position on the card
        SPtr* dsp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(dsp, hsp, 2 * sizeof(SPtr), cudaMemcpyHostToDevice));
        MTab hmt{};
        hmt.n = 2, hmt.r0 = 0, hmt.p0 = 0;
        hmt.slot[0] = 0, hmt.o[0] = 0, hmt.r[0] = 2, hmt.b[0] = 0, hmt.pos[0] = 5;
        hmt.slot[1] = 1, hmt.o[1] = 2, hmt.r[1] = 2, hmt.b[1] = 0, hmt.pos[1] = 4;
        hmt.re[0] = 0, hmt.re[1] = 1;
        MTab* dmt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(dmt, &hmt, sizeof(MTab), cudaMemcpyHostToDevice));
        k_kv_claim_mt<<<2, 32>>>(dmt, dsp);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hbt0.data(), dbt0, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown0.data(), down0, cb0 * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(&hhand0, dhand0, sizeof(unsigned), cudaMemcpyDeviceToHost));
        CHECK(hbt0[1] == 0 && hbt0[0] == -1 && hbt0[2] == -1 && hbt0[3] == -1 && hown0[0] == 1 && hhand0 == 1);
        std::vector<uint8_t> hcK0((size_t) cb0 * 4 * rb + 64), hcV0((size_t) cb0 * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK0.data(), dKc0, hcK0.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV0.data(), dVc0, hcV0.size(), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hcK0.data(), hK.data() + 4 * rb, rb) == 0);   // block 1's earlier position 4 -> slot 0 row 0
        CHECK(std::memcmp(hcV0.data(), hV.data() + 4 * rb, rb) == 0);
        for (size_t j = rb; j < hcK0.size(); ++j) CHECK(hcK0[j] == 0xCD && hcV0[j] == 0xCD);
        std::vector<uint8_t> uK1((size_t) cb1 * 4 * rb + 64), uV1((size_t) cb1 * 4 * rb + 64);
        CUCHECK(cudaMemcpy(uK1.data(), dKc1, uK1.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(uV1.data(), dVc1, uV1.size(), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < uK1.size(); ++j) CHECK(uK1[j] == 0xAB && uV1[j] == 0xAB);
        cudaFree(dKc0), cudaFree(dVc0), cudaFree(dbt0), cudaFree(down0), cudaFree(dhand0), cudaFree(dref0), cudaFree(didn0), cudaFree(dKc1),
            cudaFree(dVc1), cudaFree(dsp), cudaFree(dmt);
    }

    // ---- k_kv_fill_mt + k_kv_copy_mt: entry 0 (slot 0, fl list) records blocks 4, 5, 6, then k_kv_copy_mt moves their rows;
    //      entry 1 (slot 1, no fl) copies blocks 1, 2, 3 directly inside k_kv_fill_mt
    {
        const int nb = 8, cb = 4;
        std::vector<int> hneg((size_t) nb, -1);
        std::vector<unsigned char> hz((size_t) cb, 0);
        uint8_t* dKc0 = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        uint8_t* dVc0 = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        uint8_t* dKc1 = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        uint8_t* dVc1 = dalloc<uint8_t>((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemset(dKc0, 0xEE, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc0, 0xEE, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dKc1, 0x77, (size_t) cb * 4 * rb + 64));
        CUCHECK(cudaMemset(dVc1, 0x77, (size_t) cb * 4 * rb + 64));
        int* dbt0 = dalloc<int>(nb);
        int* down0 = dalloc<int>(cb);
        unsigned* dhand0 = dalloc<unsigned>(1);
        unsigned char* dref0 = dalloc<unsigned char>(cb);
        int* didn0 = dalloc<int>(1);
        int* dfl0 = dalloc<int>(1 + 2 * KV_MISS);
        int* dbt1 = dalloc<int>(nb);
        int* down1 = dalloc<int>(cb);
        unsigned* dhand1 = dalloc<unsigned>(1);
        unsigned char* dref1 = dalloc<unsigned char>(cb);
        int* didn1 = dalloc<int>(1);
        unsigned hzeroU = 0;
        int hzeroI = 0;
        CUCHECK(cudaMemcpy(dbt0, hneg.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down0, hneg.data(), cb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand0, &hzeroU, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref0, hz.data(), cb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn0, &hzeroI, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemset(dfl0, 0xA5, (size_t) (1 + 2 * KV_MISS) * sizeof(int)));
        CUCHECK(cudaMemcpy(dbt1, hneg.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(down1, hneg.data(), cb * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dhand1, &hzeroU, sizeof(unsigned), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dref1, hz.data(), cb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn1, &hzeroI, sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt0{}, kt1{};
        kt0.Kh = (__half*) dKh, kt0.Vh = (__half*) dVh;
        kt0.bt = dbt0, kt0.own = down0, kt0.hand = dhand0, kt0.ref = dref0, kt0.fl = dfl0, kt0.idn = didn0, kt0.cb = cb;
        kt1.Kh = (__half*) dKh, kt1.Vh = (__half*) dVh;
        kt1.bt = dbt1, kt1.own = down1, kt1.hand = dhand1, kt1.ref = dref1, kt1.idn = didn1, kt1.cb = cb;
        SPtr hsp[2]{};
        hsp[0].Kc = (__half*) dKc0, hsp[0].Vc = (__half*) dVc0, hsp[0].kt = kt0;
        hsp[1].Kc = (__half*) dKc1, hsp[1].Vc = (__half*) dVc1, hsp[1].kt = kt1;
        SPtr* dsp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(dsp, hsp, 2 * sizeof(SPtr), cudaMemcpyHostToDevice));
        MTab hmt{};
        hmt.n = 2, hmt.r0 = 0, hmt.p0 = 0;
        hmt.slot[0] = 0, hmt.o[0] = 0, hmt.r[0] = 1, hmt.b[0] = 0, hmt.pos[0] = 0;
        hmt.slot[1] = 1, hmt.o[1] = 1, hmt.r[1] = 1, hmt.b[1] = 0, hmt.pos[1] = 0;
        hmt.re[0] = 0, hmt.re[1] = 1;
        MTab* dmt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(dmt, &hmt, sizeof(MTab), cudaMemcpyHostToDevice));
        std::vector<int> hpl((size_t) 2 * QSA_PL, 0), hpln = {1, 1};
        std::fill(hpl.begin(), hpl.begin() + QSA_PL, 16);   // row 0: blocks 4, 5, 6
        hpl[4] = 20, hpl[8] = 24;
        std::fill(hpl.begin() + QSA_PL, hpl.end(), 4);      // row 1: blocks 1, 2, 3
        hpl[QSA_PL + 4] = 8, hpl[QSA_PL + 8] = 12;
        int* dpl = dalloc<int>((size_t) 2 * QSA_PL);
        int* dpln = dalloc<int>(2);
        CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpln, hpln.data(), 2 * sizeof(int), cudaMemcpyHostToDevice));
        k_kv_fill_mt<<<2, 1024>>>(dmt, dsp, dpl, dpln, QSA_PL, KV_MISS);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());

        // entry 0: fl list filled, rows not copied yet
        std::vector<int> hfl0(1 + 2 * KV_MISS);
        CUCHECK(cudaMemcpy(hfl0.data(), dfl0, hfl0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(hfl0[0] == 3);
        int fm0[3], fs0[3];
        bool seen0[8] = {}, slotSeen0[4] = {};
        for (int i = 0; i < 3; ++i) {
            fm0[i] = hfl0[1 + i], fs0[i] = hfl0[1 + KV_MISS + i];
            CHECK(fm0[i] >= 4 && fm0[i] <= 6 && !seen0[fm0[i]]);
            seen0[fm0[i]] = true;
            CHECK(fs0[i] >= 0 && fs0[i] < cb && !slotSeen0[fs0[i]]);
            slotSeen0[fs0[i]] = true;
        }
        CHECK(seen0[4] && seen0[5] && seen0[6]);
        std::vector<int> hbt0v(nb), hown0v(cb), hbt1v(nb), hown1v(cb);
        CUCHECK(cudaMemcpy(hbt0v.data(), dbt0, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown0v.data(), down0, cb * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 3; ++i) {
            CHECK(hbt0v[fm0[i]] == -2);
            CHECK(hown0v[fs0[i]] == fm0[i]);
        }
        for (int b = 0; b < nb; ++b)
            if (b < 4 || b > 6) CHECK(hbt0v[b] == -1);
        std::vector<uint8_t> hcK0((size_t) cb * 4 * rb + 64), hcV0((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK0.data(), dKc0, hcK0.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV0.data(), dVc0, hcV0.size(), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < hcK0.size(); ++j) CHECK(hcK0[j] == 0xEE && hcV0[j] == 0xEE);

        // entry 1: direct copy in k_kv_fill_mt
        CUCHECK(cudaMemcpy(hbt1v.data(), dbt1, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hown1v.data(), down1, cb * sizeof(int), cudaMemcpyDeviceToHost));
        int fm1[3], fs1[3], n1 = 0;
        for (int b = 0; b < nb; ++b)
            if (hbt1v[b] >= 0) {
                CHECK(n1 < 3 && b >= 1 && b <= 3 && hbt1v[b] < cb);
                fm1[n1] = b, fs1[n1] = hbt1v[b];
                ++n1;
            }
        CHECK(n1 == 3);
        bool seen1[8] = {}, slotSeen1[4] = {};
        for (int i = 0; i < 3; ++i) {
            CHECK(!seen1[fm1[i]] && !slotSeen1[fs1[i]]);
            seen1[fm1[i]] = true, slotSeen1[fs1[i]] = true;
            CHECK(hown1v[fs1[i]] == fm1[i]);
        }
        CHECK(seen1[1] && seen1[2] && seen1[3]);
        std::vector<uint8_t> hcK1((size_t) cb * 4 * rb + 64), hcV1((size_t) cb * 4 * rb + 64);
        CUCHECK(cudaMemcpy(hcK1.data(), dKc1, hcK1.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV1.data(), dVc1, hcV1.size(), cudaMemcpyDeviceToHost));
        int slotBlk1[4] = {-1, -1, -1, -1};
        for (int i = 0; i < 3; ++i) slotBlk1[fs1[i]] = fm1[i];
        for (int s = 0; s < cb; ++s) {
            if (slotBlk1[s] >= 0) {
                for (int o = 0; o < 4; ++o) {
                    CHECK(std::memcmp(hcK1.data() + (size_t) (4 * s + o) * rb, hK.data() + (size_t) (4 * slotBlk1[s] + o) * rb, rb) == 0);
                    CHECK(std::memcmp(hcV1.data() + (size_t) (4 * s + o) * rb, hV.data() + (size_t) (4 * slotBlk1[s] + o) * rb, rb) == 0);
                }
            } else {
                for (size_t j = 0; j < 4 * rb; ++j) CHECK(hcK1[(size_t) s * 4 * rb + j] == 0x77 && hcV1[(size_t) s * 4 * rb + j] == 0x77);
            }
        }
        for (size_t j = (size_t) cb * 4 * rb; j < hcK1.size(); ++j) CHECK(hcK1[j] == 0x77 && hcV1[j] == 0x77);
        const std::vector<uint8_t> preK1 = hcK1, preV1 = hcV1;
        const std::vector<int> preBt1 = hbt1v;

        // k_kv_copy_mt: entry 0's fl list copies its rows and sets bt; entry 1 has no fl and stays as it is
        k_kv_copy_mt<<<dim3(16, 2), 256>>>(dmt, dsp);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(hbt0v.data(), dbt0, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcK0.data(), dKc0, hcK0.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV0.data(), dVc0, hcV0.size(), cudaMemcpyDeviceToHost));
        int slotBlk0[4] = {-1, -1, -1, -1};
        for (int i = 0; i < 3; ++i) {
            CHECK(hbt0v[fm0[i]] == fs0[i]);
            slotBlk0[fs0[i]] = fm0[i];
        }
        for (int b = 0; b < nb; ++b)
            if (b < 4 || b > 6) CHECK(hbt0v[b] == -1);
        for (int s = 0; s < cb; ++s) {
            if (slotBlk0[s] >= 0) {
                for (int o = 0; o < 4; ++o) {
                    CHECK(std::memcmp(hcK0.data() + (size_t) (4 * s + o) * rb, hK.data() + (size_t) (4 * slotBlk0[s] + o) * rb, rb) == 0);
                    CHECK(std::memcmp(hcV0.data() + (size_t) (4 * s + o) * rb, hV.data() + (size_t) (4 * slotBlk0[s] + o) * rb, rb) == 0);
                }
            } else {
                for (size_t j = 0; j < 4 * rb; ++j) CHECK(hcK0[(size_t) s * 4 * rb + j] == 0xEE && hcV0[(size_t) s * 4 * rb + j] == 0xEE);
            }
        }
        for (size_t j = (size_t) cb * 4 * rb; j < hcK0.size(); ++j) CHECK(hcK0[j] == 0xEE && hcV0[j] == 0xEE);
        CUCHECK(cudaMemcpy(hcK1.data(), dKc1, hcK1.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hcV1.data(), dVc1, hcV1.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hbt1v.data(), dbt1, nb * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hcK1.data(), preK1.data(), hcK1.size()) == 0 && std::memcmp(hcV1.data(), preV1.data(), hcV1.size()) == 0);
        CHECK(hbt1v == preBt1);
        cudaFree(dKc0), cudaFree(dVc0), cudaFree(dKc1), cudaFree(dVc1), cudaFree(dbt0), cudaFree(down0), cudaFree(dhand0), cudaFree(dref0),
            cudaFree(didn0), cudaFree(dfl0), cudaFree(dbt1), cudaFree(down1), cudaFree(dhand1), cudaFree(dref1), cudaFree(didn1), cudaFree(dsp),
            cudaFree(dmt), cudaFree(dpl), cudaFree(dpln);
    }
    cudaFree(dKh), cudaFree(dVh);
}

// ------------------------------------------------------------------ prep kernels (k_attn_prep, k_w_attn_prep) in the int8 layout
// CPU norm + rope for one token's key vector (rot_pos identity: pos); return r
static void ref_prep_key(const float* kin, const float* kn, int pos, float eps, float base, float* r) {
    double ss = 0.0;
    for (int i = 0; i < 256; ++i) ss += (double) kin[i] * kin[i];
    const float inv = 1.f / std::sqrt((float) (ss / 256.0) + eps);
    float t[256];
    for (int i = 0; i < 256; ++i) t[i] = kin[i] * inv * kn[i];
    for (int i = 0; i < 256; ++i) {
        r[i] = t[i];
        if (i < 64) {
            const int p = i & 31;
            const double th = (double) pos * std::pow((double) base, -(double) (2 * p) / 64.0);
            const double sn = std::sin(th), cs = std::cos(th);
            r[i] = (float) (i < 32 ? (double) t[i] * cs - (double) t[i + 32] * sn : (double) t[i - 32] * sn + (double) t[i] * cs);
        }
    }
}

static void check_prep_kv_row(const uint8_t* row, const float* ref) {
    for (int b = 0; b < 8; ++b) {
        float amax = 0.f;
        for (int l = 0; l < 32; ++l) amax = std::fmax(amax, std::fabs(ref[32 * b + l]));
        const float sc = half_from_bits(rd16(row + 256 + 2 * b));
        CHECK(sc > 0.f);
        // folded into the f16 scale's rounding plus the kernel's norm/rope vs the CPU reference
        CHECK(std::fabs(sc * 127.f - amax) <= 0.03f * amax + 2e-4f);
        for (int l = 0; l < 32; ++l) {
            const float got = deq_ref(row, 32 * b + l);
            CHECK(std::fabs(got - ref[32 * b + l]) <= 0.6f * sc + 2e-3f * amax + 2e-4f);
            CHECK((int8_t) row[32 * b + l] >= -127 && (int8_t) row[32 * b + l] <= 127);
        }
    }
}

static void check_prep_v_exact(const uint8_t* row, const float* vals) {
    for (int i = 0; i < 256; ++i) {
        const float got = deq_ref(row, i);
        CHECK(got == vals[i]);
    }
}

static void test_prep() {
    const size_t rb = kv_row_bytes_h();
    // shared inputs
    std::vector<float> qn(256), kn(256);
    for (int i = 0; i < 256; ++i) {
        qn[i] = 0.5f + 0.01f * (float) (i % 37) + 0.002f * (float) (i % 5);
        kn[i] = 0.75f + 0.013f * (float) ((i * 7) % 29);
    }
    std::vector<float> eqk, eqv;
    make_eq_rows(eqk, eqv, 4, 0x51a7u);

    // ---- k_attn_prep: one key row at pos 0 (rope identity), V exactly representable
    std::vector<float> qkv0((size_t) 9 * 512);
    uint32_t rs = 0x77u;
    for (int i = 0; i < 4096; ++i) qkv0[i] = ((float) ((int) (rng_next(rs) % 201) - 100)) * 0.01f;
    std::vector<float> k_in(256);
    for (int i = 0; i < 256; ++i) k_in[i] = ((float) ((int) (rng_next(rs) % 201) - 100)) * 0.01f + 0.1f * (float) ((i % 7) - 3);
    for (int i = 0; i < 256; ++i) qkv0[8 * 512 + i] = k_in[i], qkv0[8 * 512 + 256 + i] = eqv[i];
    float refK0[256];
    ref_prep_key(k_in.data(), kn.data(), 0, 1e-6f, 1e7f, refK0);
    {
        float* dqkv = dalloc<float>((size_t) 9 * 512);
        float* dqn = dalloc<float>(256);
        float* dkn = dalloc<float>(256);
        uint8_t* dKr = dalloc<uint8_t>(rb + 64);
        uint8_t* dVr = dalloc<uint8_t>(rb + 64);
        CUCHECK(cudaMemcpy(dqkv, qkv0.data(), qkv0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dqn, qn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dkn, kn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemset(dKr, 0xEE, rb + 64));
        CUCHECK(cudaMemset(dVr, 0xEE, rb + 64));
        int* dpos = dalloc<int>(1);
        int pos0 = 0;
        CUCHECK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        k_attn_prep<<<9, 256>>>(dqkv, dqn, dkn, (__half*) dKr, (__half*) dVr, dpos, 1e7f, 1e-6f);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> Krow(rb), Vrow(rb);
        CUCHECK(cudaMemcpy(Krow.data(), dKr, rb, cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(Vrow.data(), dVr, rb, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> g(64);
        CUCHECK(cudaMemcpy(g.data(), dKr + rb, 64, cudaMemcpyDeviceToHost));
        for (int j = 0; j < 64; ++j) CHECK(g[j] == 0xEE);
        CUCHECK(cudaMemcpy(g.data(), dVr + rb, 64, cudaMemcpyDeviceToHost));
        for (int j = 0; j < 64; ++j) CHECK(g[j] == 0xEE);
        check_prep_kv_row(Krow.data(), refK0);
        check_prep_v_exact(Vrow.data(), eqv.data());
        cudaFree(dqkv), cudaFree(dqn), cudaFree(dkn), cudaFree(dKr), cudaFree(dVr), cudaFree(dpos);
    }

    // ---- k_w_attn_prep: T=2 at pos0=3, two tiers (host rows at pos, card rows in slot bt[pos>>2], cb=2)
    const int T = 2, pos0 = 3, cb = 2;
    std::vector<float> qkvw((size_t) T * 4608);
    uint32_t ws = 0x991u;
    for (int t = 0; t < T; ++t) {
        float* row = qkvw.data() + (size_t) t * 4608;
        for (int i = 0; i < 4096; ++i) row[i] = ((float) ((int) (rng_next(ws) % 201) - 100)) * 0.01f;
        for (int i = 0; i < 256; ++i) row[8 * 512 + i] = ((float) ((int) (rng_next(ws) % 201) - 100)) * 0.01f + 0.1f * (float) ((i % 5) - 2);
        for (int i = 0; i < 256; ++i) row[8 * 512 + 256 + i] = eqv[(size_t) (t + 1) * 256 + i];
    }
    std::vector<float> refKw[2];
    for (int t = 0; t < T; ++t) {
        refKw[t].resize(256);
        ref_prep_key(&qkvw[(size_t) t * 4608 + 8 * 512], kn.data(), pos0 + t, 1e-6f, 1e7f, refKw[t].data());
    }
    std::vector<uint8_t> wKh, wVh, wKc, wVc;
    const int host_rows = 8, card_rows = cb * 4;
    {
        float* dqkv = dalloc<float>((size_t) T * 4608);
        float* dqn = dalloc<float>(256);
        float* dkn = dalloc<float>(256);
        uint8_t* dKh = dalloc<uint8_t>((size_t) host_rows * rb + 64);
        uint8_t* dVh = dalloc<uint8_t>((size_t) host_rows * rb + 64);
        uint8_t* dKc = dalloc<uint8_t>((size_t) card_rows * rb + 64);
        uint8_t* dVc = dalloc<uint8_t>((size_t) card_rows * rb + 64);
        CUCHECK(cudaMemcpy(dqkv, qkvw.data(), qkvw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dqn, qn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dkn, kn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemset(dKh, 0xEE, (size_t) host_rows * rb + 64));
        CUCHECK(cudaMemset(dVh, 0xEE, (size_t) host_rows * rb + 64));
        CUCHECK(cudaMemset(dKc, 0xEE, (size_t) card_rows * rb + 64));
        CUCHECK(cudaMemset(dVc, 0xEE, (size_t) card_rows * rb + 64));
        int* dpos = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int* dbt = dalloc<int>(2);
        int hp = pos0, hT = T, hbt[2] = {0, 1};
        CUCHECK(cudaMemcpy(dpos, &hp, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &hT, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dbt, hbt, 2 * sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.cb = cb;
        k_w_attn_prep<false><<<dim3(9, T), 256>>>(dqkv, dqn, dkn, (__half*) dKc, (__half*) dVc, dpos, 1e7f, 1e-6f, dT, kt);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        wKh.resize((size_t) host_rows * rb), wVh.resize((size_t) host_rows * rb);
        wKc.resize((size_t) card_rows * rb), wVc.resize((size_t) card_rows * rb);
        CUCHECK(cudaMemcpy(wKh.data(), dKh, wKh.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wVh.data(), dVh, wVh.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wKc.data(), dKc, wKc.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wVc.data(), dVc, wVc.size(), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const int p = pos0 + t, s = hbt[p >> 2], crow = 4 * s + (p & 3);
            const uint8_t* hKr = wKh.data() + (size_t) p * rb;
            const uint8_t* hVr = wVh.data() + (size_t) p * rb;
            const uint8_t* cKr = wKc.data() + (size_t) crow * rb;
            const uint8_t* cVr = wVc.data() + (size_t) crow * rb;
            CHECK(std::memcmp(hKr, cKr, rb) == 0);
            CHECK(std::memcmp(hVr, cVr, rb) == 0);
            check_prep_kv_row(hKr, refKw[t].data());
            check_prep_v_exact(hVr, &eqv[(size_t) (t + 1) * 256]);
        }
        // untouched rows stay 0xEE (host positions 0..2, 5..7 and card rows other than 3 and 4)
        for (int p = 0; p < host_rows; ++p)
            if (p < pos0 || p >= pos0 + T) {
                for (size_t j = 0; j < rb; ++j) {
                    CHECK(wKh[(size_t) p * rb + j] == 0xEE);
                    CHECK(wVh[(size_t) p * rb + j] == 0xEE);
                }
            }
        for (int r = 0; r < card_rows; ++r)
            if (r != 3 && r != 4) {
                for (size_t j = 0; j < rb; ++j) {
                    CHECK(wKc[(size_t) r * rb + j] == 0xEE);
                    CHECK(wVc[(size_t) r * rb + j] == 0xEE);
                }
            }
        cudaFree(dqkv), cudaFree(dqn), cudaFree(dkn), cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dpos),
            cudaFree(dT), cudaFree(dbt);
    }
}


// ------------------------------------------------------------------ attention consumers (k_attn_dec2, k_w_attn, k_w_attn3/3p/3c, k_pf_attn, k_pf_qsa/qsap/attn3c)
struct ConsumerOut {
    std::vector<float> dec2;         // 8 * 256
    std::vector<float> wattn;        // 2 * 2048
    std::vector<float> wattn3;       // k_w_attn3<false>, 2 * 2048
    std::vector<float> wattn3p;      // k_w_attn3p<true>, 2 * 2048
    std::vector<float> pfattn;       // 5 * 2048
    std::vector<float> pfqsa;        // 2 * 2048
    std::vector<float> pfqsap;       // 2 * 2048
};

static std::vector<float> half_to_float(const std::vector<__half>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = __half2float(h[i]);
    return f;
}

static void run_attn(const std::vector<float>& kf, const std::vector<float>& vf, const std::vector<float>& qkv, ConsumerOut& o) {
    const int nrows = 80, T = 5;
    std::vector<uint8_t> kb, vb;
    enc_rows(kf, nrows, kb);
    enc_rows(vf, nrows, vb);
    uint8_t* dK = dalloc<uint8_t>(kb.size() + 64);
    uint8_t* dV = dalloc<uint8_t>(vb.size() + 64);
    CUCHECK(cudaMemcpy(dK, kb.data(), kb.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dV, vb.data(), vb.size(), cudaMemcpyHostToDevice));
    float* dqkv = dalloc<float>((size_t) T * 4608);
    CUCHECK(cudaMemcpy(dqkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));

    // ---- k_attn_dec2 at pos 33 (keys 0..33)
    {
        const int pos = 33, maxpos = 64;
        int* dpos = dalloc<int>(1);
        CUCHECK(cudaMemcpy(dpos, &pos, sizeof(int), cudaMemcpyHostToDevice));
        float* dsc = dalloc<float>(8 * maxpos);
        float* dout = dalloc<float>(8 * 256);
        k_attn_dec2<<<8, 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dpos, maxpos, 1.f / 16.f, dsc, dout);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        o.dec2.resize(8 * 256);
        CUCHECK(cudaMemcpy(o.dec2.data(), dout, o.dec2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(dpos), cudaFree(dsc), cudaFree(dout);
    }

    // ---- k_w_attn (dense, T=2, pos0=31)
    const int T_w = 2, pos0_w = 31, maxpos_w = 64;
    {
        int* dppos = dalloc<int>(1);
        int* dpT = dalloc<int>(1);
        CUCHECK(cudaMemcpy(dppos, &pos0_w, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpT, &T_w, sizeof(int), cudaMemcpyHostToDevice));
        float* dsc = dalloc<float>(T_w * 8 * maxpos_w);
        float* dout = dalloc<float>(T_w * 2048);
        k_w_attn<<<dim3(8, T_w), 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dppos, maxpos_w, 1.f / 16.f, dsc, dout, dpT);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        o.wattn.resize(T_w * 2048);
        CUCHECK(cudaMemcpy(o.wattn.data(), dout, o.wattn.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(dsc), cudaFree(dout);
        // ---- k_w_attn3 / k_w_attn3p dense (same T, pos0, G=2 blocks + k_w_attn3c combine)
        const int G = 2;
        float* dpart = dalloc<float>((size_t) T_w * G * 8 * 258);
        float* douth = dalloc<float>(T_w * 2048);
        auto combine = [&](std::vector<float>& dst) {
            CUCHECK(cudaMemset(douth, 0, T_w * 2048 * sizeof(float)));
            k_w_attn3c<<<dim3(8, T_w), 256>>>(dpart, G, dppos, nullptr, nullptr, dqkv, douth, dpT);
            CUCHECK(cudaGetLastError());
            CUCHECK(cudaDeviceSynchronize());
            dst.resize(T_w * 2048);
            CUCHECK(cudaMemcpy(dst.data(), douth, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
        };
        auto clear_part = [&] { CUCHECK(cudaMemset(dpart, 0, (size_t) T_w * G * 8 * 258 * sizeof(float))); };
        clear_part();
        k_w_attn3<false><<<dim3(G, T_w), 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dppos, nullptr, nullptr, QSA_PL, 1.f / 16.f, dpart,
                                                dpT);
        CUCHECK(cudaGetLastError());
        combine(o.wattn3);
        clear_part();
        k_w_attn3p<true><<<dim3(G, T_w), 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dppos, nullptr, nullptr, QSA_PL, 1.f / 16.f, dpart,
                                                dpT);
        CUCHECK(cudaGetLastError());
        combine(o.wattn3p);
        cudaFree(dppos), cudaFree(dpT), cudaFree(dpart), cudaFree(douth);
    }

    // ---- k_pf_attn (T=5, pos0=31; keys 0..31+t)
    {
        const int T_pf = 5, pos0_pf = 31;
        __half* dout = dalloc<__half>((size_t) T_pf * 2048);
        k_pf_attn<<<2, 256>>>(dqkv, (const __half*) dK, (const __half*) dV, pos0_pf, T_pf, 1.f / 16.f, dout);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<__half> hh((size_t) T_pf * 2048);
        CUCHECK(cudaMemcpy(hh.data(), dout, hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        o.pfattn = half_to_float(hh);
        cudaFree(dout);
    }

    // ---- k_pf_qsa / k_pf_qsap (T=2, 70 selected positions, G=2 blocks + k_pf_attn3c combine)
    {
        const int Tq = 2, G = 2, nlist = 70;
        std::vector<int> hpl((size_t) Tq * QSA_PL, 0), hpln(Tq, nlist);
        for (int t = 0; t < Tq; ++t)
            for (int j = 0; j < nlist; ++j) hpl[(size_t) t * QSA_PL + j] = j + 1;
        int* dpl = dalloc<int>((size_t) Tq * QSA_PL);
        int* dpln = dalloc<int>(Tq);
        CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dpln, hpln.data(), Tq * sizeof(int), cudaMemcpyHostToDevice));
        float* dpart = dalloc<float>((size_t) Tq * G * 8 * 258);
        __half* dout = dalloc<__half>((size_t) Tq * 2048);
        std::vector<float> parts[2];
        auto run_pf = [&](bool qsap, std::vector<float>& dst, std::vector<float>& part) {
            CUCHECK(cudaMemset(dpart, 0, (size_t) Tq * G * 8 * 258 * sizeof(float)));
            if (qsap)
                k_pf_qsap<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dpl, dpln, QSA_PL, 1.f / 16.f, dpart);
            else
                k_pf_qsa<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dK, (const __half*) dV, dpl, dpln, QSA_PL, 1.f / 16.f, dpart);
            CUCHECK(cudaGetLastError());
            CUCHECK(cudaDeviceSynchronize());
            part.resize((size_t) Tq * G * 8 * 258);
            CUCHECK(cudaMemcpy(part.data(), dpart, part.size() * sizeof(float), cudaMemcpyDeviceToHost));
            k_pf_attn3c<<<dim3(8, Tq), 256>>>(dpart, G, dpln, dqkv, dout);
            CUCHECK(cudaGetLastError());
            CUCHECK(cudaDeviceSynchronize());
            std::vector<__half> hh((size_t) Tq * 2048);
            CUCHECK(cudaMemcpy(hh.data(), dout, hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            dst = half_to_float(hh);
        };
        run_pf(false, o.pfqsa, parts[0]);
        run_pf(true, o.pfqsap, parts[1]);
        // the two kernels' f32 partials (m, l, acc) must be bit for bit equal, before the f16 rounding in attn3c hides differences
        CHECK(std::memcmp(parts[0].data(), parts[1].data(), parts[0].size() * sizeof(float)) == 0);
        cudaFree(dpl), cudaFree(dpln), cudaFree(dpart), cudaFree(dout);
    }
    cudaFree(dK), cudaFree(dV), cudaFree(dqkv);
}

static void check_attn_cpu(const ConsumerOut& o, const std::vector<float>& kf, const std::vector<float>& vf, const std::vector<float>& qkv) {
    const float scale = 1.f / 16.f;
    std::vector<float> ref(256);
    // k_attn_dec2: pos 33, token 0 represented by qkv[0..4095]
    {
        std::vector<int> pos;
        for (int p = 0; p <= 33; ++p) pos.push_back(p);
        for (int h = 0; h < 8; ++h) {
            ref_attn_head(kf, vf, pos, qkv.data() + h * 512, scale, ref.data());
            for (int d = 0; d < 256; ++d) CHECK(approx(o.dec2[h * 256 + d], ref[d]));
        }
    }
    // k_w_attn, k_w_attn3, k_w_attn3p: T=2, pos0=31
    for (int t = 0; t < 2; ++t) {
        std::vector<int> pos;
        for (int p = 0; p <= 31 + t; ++p) pos.push_back(p);
        for (int h = 0; h < 8; ++h) {
            const float* qh = qkv.data() + (size_t) t * 4608 + h * 512;
            ref_attn_head(kf, vf, pos, qh, scale, ref.data());
            for (int d = 0; d < 256; ++d) {
                const int at = t * 2048 + h * 256 + d;
                CHECK(approx(o.wattn[at], ref[d]));
                CHECK(approx(o.wattn3[at], ref[d]));
                CHECK(approx(o.wattn3p[at], ref[d]));
            }
        }
    }
    // k_pf_attn: T=5, pos0=31
    for (int t = 0; t < 5; ++t) {
        std::vector<int> pos;
        for (int p = 0; p <= 31 + t; ++p) pos.push_back(p);
        for (int h = 0; h < 8; ++h) {
            const float* qh = qkv.data() + (size_t) t * 4608 + h * 512;
            ref_attn_head(kf, vf, pos, qh, scale, ref.data());
            for (int d = 0; d < 256; ++d) CHECK(approx(o.pfattn[t * 2048 + h * 256 + d], ref[d]));
        }
    }
    // k_pf_qsa / k_pf_qsap: T=2, list positions 1..70
    {
        std::vector<int> pos;
        for (int j = 0; j < 70; ++j) pos.push_back(j + 1);
        for (int t = 0; t < 2; ++t) {
            for (int h = 0; h < 8; ++h) {
                const float* qh = qkv.data() + (size_t) t * 4608 + h * 512;
                ref_attn_head(kf, vf, pos, qh, scale, ref.data());
                for (int d = 0; d < 256; ++d) {
                    const int at = t * 2048 + h * 256 + d;
                    CHECK(approx(o.pfqsa[at], ref[d]));
                    CHECK(approx(o.pfqsap[at], ref[d]));
                }
            }
        }
    }
}

static void test_attn() {
    std::vector<float> kf, vf, qkv;
    make_eq_rows(kf, vf, 80, 0xa11cu);
    check_eq_rows_varied(kf, vf, 80);
    make_qkv_floats(qkv, 5, 0xb22du);
    ConsumerOut out;
    run_attn(kf, vf, qkv, out);
    check_attn_cpu(out, kf, vf, qkv);
}


// ------------------------------------------------------------------ QSA segments staged from host memory (k_pf_qsa/qsap<false> with Ks/Vs)
struct PfSegOut {
    std::vector<float> qsa_part, qsap_part;     // unstaged f32 parts [t][g][8][258]
    std::vector<float> qsa_out, qsap_out;       // unstaged f16-rounded outputs
    std::vector<float> split_qsa, split_qsap;   // two launches seg0=0..1, 1..2, contiguous Ks/Vs
    std::vector<float> both_qsa, both_qsap;     // one launch over both segments, contiguous Ks/Vs
    std::vector<float> map_qsa, map_qsap;       // one launch over both segments, smap-gathered Ks/Vs
};

static PfSegOut run_pf_seg(const std::vector<float>& base_kf, const std::vector<float>& base_vf,
                            const std::vector<float>& qkv) {
    const int Tq = 2, G = 2, nlist = 70, base = 80;
    const int nfull = QSA_SEG + 32;
    const size_t rb = kv_row_bytes_h();
    std::vector<uint8_t> kb, vb;
    enc_rows(base_kf, base, kb);
    enc_rows(base_vf, base, vb);
    // full row p repeats base row p % base
    std::vector<uint8_t> fullK((size_t) nfull * rb), fullV((size_t) nfull * rb);
    for (int p = 0; p < nfull; ++p) {
        std::memcpy(fullK.data() + (size_t) p * rb, kb.data() + (size_t) (p % base) * rb, rb);
        std::memcpy(fullV.data() + (size_t) p * rb, vb.data() + (size_t) (p % base) * rb, rb);
    }
    std::vector<int> hpos(nlist);
    for (int j = 0; j < nlist; ++j) hpos[j] = j < 40 ? QSA_SEG - 40 + j : QSA_SEG + (j - 40);
    std::vector<int> hpl((size_t) Tq * QSA_PL, 0), hpln(Tq, nlist);
    for (int t = 0; t < Tq; ++t)
        for (int j = 0; j < nlist; ++j) hpl[(size_t) t * QSA_PL + j] = hpos[j];
    uint8_t* dKFull = dalloc<uint8_t>(fullK.size());
    uint8_t* dVFull = dalloc<uint8_t>(fullV.size());
    CUCHECK(cudaMemcpy(dKFull, fullK.data(), fullK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVFull, fullV.data(), fullV.size(), cudaMemcpyHostToDevice));
    float* dqkv = dalloc<float>((size_t) Tq * 4608);
    CUCHECK(cudaMemcpy(dqkv, qkv.data(), (size_t) Tq * 4608 * sizeof(float), cudaMemcpyHostToDevice));
    int* dpl = dalloc<int>((size_t) Tq * QSA_PL);
    int* dpln = dalloc<int>(Tq);
    CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dpln, hpln.data(), Tq * sizeof(int), cudaMemcpyHostToDevice));
    float* dpart = dalloc<float>((size_t) Tq * G * 8 * 258);
    __half* dout = dalloc<__half>((size_t) Tq * 2048);
    const size_t npart = (size_t) Tq * G * 8 * 258;
    auto combine = [&]() {
        k_pf_attn3c<<<dim3(8, Tq), 256>>>(dpart, G, dpln, dqkv, dout);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<__half> hh((size_t) Tq * 2048);
        CUCHECK(cudaMemcpy(hh.data(), dout, hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        return half_to_float(hh);
    };
    auto capture = [&](std::vector<float>& dst) {
        dst.resize(npart);
        CUCHECK(cudaMemcpy(dst.data(), dpart, npart * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto run = [&](bool qsap, int seg0, int seg1, const __half* Ks, const __half* Vs, const int* smap) {
        if (qsap)
            k_pf_qsap<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dKFull, (const __half*) dVFull, dpl, dpln, QSA_PL, 1.f / 16.f, dpart,
                                                  KvTier{}, seg0, seg1, Ks, Vs, smap);
        else
            k_pf_qsa<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dKFull, (const __half*) dVFull, dpl, dpln, QSA_PL, 1.f / 16.f, dpart,
                                                 KvTier{}, seg0, seg1, Ks, Vs, smap);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
    };
    PfSegOut o;
    // unstaged: one launch over both segments, rows straight from the full K/V (kv_at); both kernels
    for (int q = 0; q < 2; ++q) {
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 2, nullptr, nullptr, nullptr);
        capture(q ? o.qsap_part : o.qsa_part);
        (q ? o.qsap_out : o.qsa_out) = combine();
    }
    // contiguous staging of both segments in one Ks/Vs buffer (segment 0 rows near its end, segment 1 rows at 0..29)
    uint8_t* dKs = dalloc<uint8_t>((size_t) QSA_SEG * rb);
    uint8_t* dVs = dalloc<uint8_t>((size_t) QSA_SEG * rb);
    CUCHECK(cudaMemset(dKs, 0, (size_t) QSA_SEG * rb));
    CUCHECK(cudaMemset(dVs, 0, (size_t) QSA_SEG * rb));
    CUCHECK(cudaMemcpy(dKs + (size_t) (QSA_SEG - 40) * rb, fullK.data() + (size_t) (QSA_SEG - 40) * rb, 40 * rb, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVs + (size_t) (QSA_SEG - 40) * rb, fullV.data() + (size_t) (QSA_SEG - 40) * rb, 40 * rb, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dKs, fullK.data() + (size_t) QSA_SEG * rb, 30 * rb, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVs, fullV.data() + (size_t) QSA_SEG * rb, 30 * rb, cudaMemcpyHostToDevice));
    for (int q = 0; q < 2; ++q) {
        // two launches, one per segment (seg0 = 0 then 1): the second continues from the first's m, l, sums
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 1, (const __half*) dKs, (const __half*) dVs, nullptr);
        run(q != 0, 1, 2, (const __half*) dKs, (const __half*) dVs, nullptr);
        capture(q ? o.split_qsap : o.split_qsa);
        // one launch over both segments, all rows staged: qsap's prefetch crosses the segment boundary
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 2, (const __half*) dKs, (const __half*) dVs, nullptr);
        capture(q ? o.both_qsap : o.both_qsa);
    }
    // smap gather: 10 blocks in segment 0 (local blocks nblk-10 .. nblk-1) and 8 in segment 1 (local blocks 0..7)
    // mapped to a non-identity permutation of places 0..17
    const int nblk = QSA_SEG / 4;
    const int ngb = 18;
    std::vector<int> hmap(nblk, -1);
    struct GB { int s, b, place; };
    std::vector<GB> gbs;
    for (int i = 0; i < 10; ++i) {
        const int b = nblk - 10 + i, place = ((int) gbs.size() * 5 + 1) % ngb;
        hmap[b] = place;
        gbs.push_back({0, b, place});
    }
    for (int i = 0; i < 8; ++i) {
        const int b = i, place = ((int) gbs.size() * 5 + 1) % ngb;
        CHECK(hmap[b] == -1);
        hmap[b] = place;
        gbs.push_back({1, b, place});
    }
    std::vector<uint8_t> gK((size_t) ngb * 4 * rb, 0xCC), gV((size_t) ngb * 4 * rb, 0xCC);
    for (const GB& g : gbs)
        for (int row = 0; row < 4; ++row) {
            const size_t src = ((size_t) g.s * QSA_SEG + (size_t) g.b * 4 + row) * rb;
            const size_t dst = ((size_t) g.place * 4 + row) * rb;
            std::memcpy(gK.data() + dst, fullK.data() + src, rb);
            std::memcpy(gV.data() + dst, fullV.data() + src, rb);
        }
    uint8_t* dKsMap = dalloc<uint8_t>(gK.size());
    uint8_t* dVsMap = dalloc<uint8_t>(gV.size());
    int* dmap = dalloc<int>(nblk);
    CUCHECK(cudaMemcpy(dKsMap, gK.data(), gK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVsMap, gV.data(), gV.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dmap, hmap.data(), hmap.size() * sizeof(int), cudaMemcpyHostToDevice));
    for (int q = 0; q < 2; ++q) {
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 2, (const __half*) dKsMap, (const __half*) dVsMap, dmap);
        capture(q ? o.map_qsap : o.map_qsa);
    }
    // CPU reference on the selected rows (base row p % base)
    std::vector<float> selK((size_t) nlist * 256), selV((size_t) nlist * 256);
    for (int j = 0; j < nlist; ++j) {
        const int br = hpos[j] % base;
        for (int d = 0; d < 256; ++d) selK[(size_t) j * 256 + d] = base_kf[(size_t) br * 256 + d], selV[(size_t) j * 256 + d] = base_vf[(size_t) br * 256 + d];
    }
    std::vector<int> sel_pos(nlist);
    for (int j = 0; j < nlist; ++j) sel_pos[j] = j;
    std::vector<float> ref(256);
    for (int t = 0; t < Tq; ++t)
        for (int h = 0; h < 8; ++h) {
            ref_attn_head(selK, selV, sel_pos, qkv.data() + (size_t) t * 4608 + h * 512, 1.f / 16.f, ref.data());
            for (int d = 0; d < 256; ++d) {
                CHECK(approx(o.qsa_out[t * 2048 + h * 256 + d], ref[d]));
                CHECK(approx(o.qsap_out[t * 2048 + h * 256 + d], ref[d]));
            }
        }
    cudaFree(dKFull), cudaFree(dVFull), cudaFree(dqkv), cudaFree(dpl), cudaFree(dpln), cudaFree(dpart), cudaFree(dout), cudaFree(dKs),
        cudaFree(dVs), cudaFree(dKsMap), cudaFree(dVsMap), cudaFree(dmap);
    return o;
}

static void test_pf_segments() {
    std::vector<float> kf, vf, qkv;
    make_eq_rows(kf, vf, 80, 0x5e9u);
    make_qkv_floats(qkv, 2, 0x7a3u);
    PfSegOut i = run_pf_seg(kf, vf, qkv);
    const std::vector<float>* ii[] = {&i.qsa_part, &i.qsap_part, &i.split_qsa,  &i.split_qsap, &i.both_qsa,
                                      &i.both_qsap, &i.map_qsa,  &i.map_qsap,  &i.qsa_out,    &i.qsap_out};
    for (int k = 0; k < 10; ++k) {
        const auto& b = *ii[k];
        CHECK(!b.empty());
        if (k < 8) {   // every f32 parts variant equals unstaged k_pf_qsa bit for bit
            CHECK(b.size() == i.qsa_part.size());
            CHECK(std::memcmp(b.data(), i.qsa_part.data(), b.size() * sizeof(float)) == 0);
        } else {
            CHECK(std::memcmp(i.qsa_out.data(), i.qsap_out.data(), i.qsa_out.size() * sizeof(float)) == 0);
        }
    }
}

// ------------------------------------------------------------------ two-tier (kt) + staged QSA segments (the reader's int8 path)
// The engine's staged read passes a non-empty two-tier KvTier and staged Ks/Vs together: contiguous segment staging
// (stage_rows' kv_row_hs()/kv_row_bytes_h() offsets) and the Q4E_PF_GATHER path (k_seg_gather's global block indices into
// the same staged buffers, smap per segment). Both run with kt present and match the unstaged kt-only k_pf_qsa/qsap parts.
static void test_pf_segments_two_tier() {
    const int Tq = 2, G = 2, nlist = 70, base = 80;
    const int pre = QSA_SEG - 40, pend = QSA_SEG + 30;
    const int nfull = QSA_SEG + 32, nb = nfull / 4, nblk = QSA_SEG / 4, cb = 8;
    const float scale = 1.f / 16.f;
    const size_t rb = kv_row_bytes_h();
    const size_t stage_bytes = (size_t) QSA_SEG * kv_row_hs() * sizeof(__half);
    CHECK(stage_bytes == (size_t) QSA_SEG * rb);
    std::vector<float> base_kf, base_vf, qkv;
    make_eq_rows(base_kf, base_vf, base, 0x93bu);
    check_eq_rows_varied(base_kf, base_vf, base);
    make_qkv_floats(qkv, Tq, 0x91fu);
    std::vector<uint8_t> kb, vb;
    enc_rows(base_kf, base, kb);
    enc_rows(base_vf, base, vb);
    // host tier rows for every position (the engine writes rows through to host memory); card slots hold mapped blocks.
    // A poisoned twin (every row r carries base row (r + 1) % base, card slots included) is what the staged and gathered
    // launches are given as their KvTier: if they read kv_at (their Ks/Vs or the gather ignored) they return the poisoned
    // rows and fail the bit comparison against the unstaged true-tier run.
    std::vector<uint8_t> hKh((size_t) nfull * rb), hVh((size_t) nfull * rb);
    for (int p = 0; p < nfull; ++p) {
        std::memcpy(hKh.data() + (size_t) p * rb, kb.data() + (size_t) (p % base) * rb, rb);
        std::memcpy(hVh.data() + (size_t) p * rb, vb.data() + (size_t) (p % base) * rb, rb);
    }
    const int hnfull = (int) hKh.size() / (int) rb;
    std::vector<uint8_t> pKh(hKh.size()), pVh(hVh.size());
    for (int p = 0; p < hnfull; ++p) {
        std::memcpy(pKh.data() + (size_t) p * rb, kb.data() + (size_t) ((p + 1) % base) * rb, rb);
        std::memcpy(pVh.data() + (size_t) p * rb, vb.data() + (size_t) ((p + 1) % base) * rb, rb);
    }
    const int mappedSeg0[4] = {nblk - 10, nblk - 8, nblk - 5, nblk - 2};
    const int mappedSeg1[4] = {0, 2, 5, 7};
    std::vector<int> hbt((size_t) nb, -1);
    std::vector<uint8_t> cK((size_t) cb * 4 * rb), cV((size_t) cb * 4 * rb);
    std::vector<uint8_t> pcK(cK.size()), pcV(cV.size());
    for (int i = 0; i < 8; ++i) {
        const int b = i < 4 ? mappedSeg0[i] : nblk + mappedSeg1[i - 4];
        hbt[(size_t) b] = i;
        for (int row = 0; row < 4; ++row) {
            const size_t src = (size_t) (4 * b + row) * rb, dst = ((size_t) i * 4 + row) * rb;
            std::memcpy(cK.data() + dst, hKh.data() + src, rb);
            std::memcpy(cV.data() + dst, hVh.data() + src, rb);
            std::memcpy(pcK.data() + dst, pKh.data() + src, rb);
            std::memcpy(pcV.data() + dst, pVh.data() + src, rb);
        }
    }
    uint8_t* dKh = dalloc<uint8_t>(hKh.size());
    uint8_t* dVh = dalloc<uint8_t>(hVh.size());
    uint8_t* dKc = dalloc<uint8_t>(cK.size());
    uint8_t* dVc = dalloc<uint8_t>(cV.size());
    uint8_t* dKhP = dalloc<uint8_t>(pKh.size());
    uint8_t* dVhP = dalloc<uint8_t>(pVh.size());
    uint8_t* dKcP = dalloc<uint8_t>(pcK.size());
    uint8_t* dVcP = dalloc<uint8_t>(pcV.size());
    CUCHECK(cudaMemcpy(dKh, hKh.data(), hKh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVh, hVh.data(), hVh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dKc, cK.data(), cK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVc, cV.data(), cV.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dKhP, pKh.data(), pKh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVhP, pVh.data(), pVh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dKcP, pcK.data(), pcK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVcP, pcV.data(), pcV.size(), cudaMemcpyHostToDevice));
    int* dbt = dalloc<int>(nb);
    int* didn = dalloc<int>(1);
    CUCHECK(cudaMemcpy(dbt, hbt.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
    const int zero = 0;
    CUCHECK(cudaMemcpy(didn, &zero, sizeof(int), cudaMemcpyHostToDevice));
    KvTier kt{};
    kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
    kt.bt = dbt, kt.idn = didn, kt.cb = cb, kt.npos = nfull;
    KvTier ktP = kt;
    ktP.Kh = (__half*) dKhP, ktP.Vh = (__half*) dVhP;

    std::vector<int> hpos(nlist);
    for (int j = 0; j < nlist; ++j) hpos[(size_t) j] = j < 40 ? pre + j : QSA_SEG + (j - 40);
    std::vector<int> hpl((size_t) Tq * QSA_PL, 0), hpln(Tq, nlist);
    for (int t = 0; t < Tq; ++t)
        for (int j = 0; j < nlist; ++j) hpl[(size_t) t * QSA_PL + j] = hpos[(size_t) j];
    int* dpl = dalloc<int>((size_t) Tq * QSA_PL);
    int* dpln = dalloc<int>(Tq);
    CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dpln, hpln.data(), Tq * sizeof(int), cudaMemcpyHostToDevice));
    float* dqkv = dalloc<float>((size_t) Tq * 4608);
    CUCHECK(cudaMemcpy(dqkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));

    // contiguous staging as Chunk::stage_rows places it: two segment buffers of QSA_SEG * kv_row_hs() __half, rows at
    // (r0 - s * QSA_SEG) * kv_row_hs() __half from the host rows, r1 clamped to the segment's end
    std::vector<uint8_t> sK[2], sV[2];
    for (int s = 0; s < 2; ++s) sK[s].assign(stage_bytes, 0), sV[s].assign(stage_bytes, 0);
    auto stage_rows_host = [&](int s, int r0, int r1) {   // the same kv_stage_range Chunk::stage_rows uses
        size_t src, off, nbytes;
        kv_stage_range(QSA_SEG, s, r0, r1, src, off, nbytes);
        if (nbytes == 0) return;
        const __half* srcK = (const __half*) hKh.data();
        const __half* srcV = (const __half*) hVh.data();
        std::memcpy((__half*) sK[s].data() + off, srcK + src, nbytes);
        std::memcpy((__half*) sV[s].data() + off, srcV + src, nbytes);
    };
    for (int s = 0; s < 2; ++s) stage_rows_host(s, std::max(pre, s * QSA_SEG), pend);
    uint8_t *dStgK[2], *dStgV[2];
    for (int s = 0; s < 2; ++s) {
        dStgK[s] = dalloc<uint8_t>(stage_bytes);
        dStgV[s] = dalloc<uint8_t>(stage_bytes);
        CUCHECK(cudaMemcpy(dStgK[s], sK[s].data(), stage_bytes, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dStgV[s], sV[s].data(), stage_bytes, cudaMemcpyHostToDevice));
    }

    // gather mode (Q4E_PF_GATHER=1): 10 blocks in segment 0 and 8 in segment 1, per-segment smap; k_seg_gather fills
    // the staged buffers from the global block indices in list order
    const int ngb[2] = {10, 8};
    std::vector<int> hmap[2], hlist[2];
    hmap[0].assign((size_t) nblk, -1), hmap[1].assign((size_t) nblk, -1);
    hlist[0].resize((size_t) ngb[0]), hlist[1].resize((size_t) ngb[1]);
    for (int i = 0; i < ngb[0]; ++i) {
        const int local = nblk - ngb[0] + i, place = (i * 3 + 1) % ngb[0];
        hmap[0][(size_t) local] = place;
        hlist[0][(size_t) place] = local;   // segment 0: global block = local
    }
    for (int i = 0; i < ngb[1]; ++i) {
        const int local = i, place = (i * 3 + 1) % ngb[1];
        hmap[1][(size_t) local] = place;
        hlist[1][(size_t) place] = nblk + local;
    }
    uint8_t *dGathK[2], *dGathV[2];
    int *dmap[2], *dlist[2], *dcnt[2];
    for (int s = 0; s < 2; ++s) {
        dGathK[s] = dalloc<uint8_t>((size_t) ngb[s] * 4 * rb);
        dGathV[s] = dalloc<uint8_t>((size_t) ngb[s] * 4 * rb);
        dmap[s] = dalloc<int>((size_t) nblk);
        dlist[s] = dalloc<int>((size_t) ngb[s]);
        dcnt[s] = dalloc<int>(1);
        const int cnt = ngb[s];
        CUCHECK(cudaMemcpy(dmap[s], hmap[s].data(), (size_t) nblk * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dlist[s], hlist[s].data(), (size_t) ngb[s] * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dcnt[s], &cnt, sizeof(int), cudaMemcpyHostToDevice));
        k_seg_gather<<<64, 256>>>((const __half*) dKh, (const __half*) dVh, dlist[s], dcnt[s], (__half*) dGathK[s],
                                  (__half*) dGathV[s]);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
    }

    const size_t npart = (size_t) Tq * G * 8 * 258;
    float* dpart = dalloc<float>(npart);
    __half* dout = dalloc<__half>((size_t) Tq * 2048);
    auto run = [&](bool qsap, int seg0, int seg1, const __half* Kc, const __half* Vc, const KvTier& kt_, const __half* Ks,
                   const __half* Vs, const int* smap) {
        if (qsap)
            k_pf_qsap<false><<<dim3(G, Tq), 256>>>(dqkv, Kc, Vc, dpl, dpln, QSA_PL, scale, dpart, kt_, seg0, seg1, Ks, Vs, smap);
        else
            k_pf_qsa<false><<<dim3(G, Tq), 256>>>(dqkv, Kc, Vc, dpl, dpln, QSA_PL, scale, dpart, kt_, seg0, seg1, Ks, Vs, smap);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
    };
    auto capture = [&](std::vector<float>& dst) {
        dst.resize(npart);
        CUCHECK(cudaMemcpy(dst.data(), dpart, npart * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto combine = [&]() {
        k_pf_attn3c<<<dim3(8, Tq), 256>>>(dpart, G, dpln, dqkv, dout);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<__half> hh((size_t) Tq * 2048);
        CUCHECK(cudaMemcpy(hh.data(), dout, hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        return half_to_float(hh);
    };

    std::vector<float> base_part;
    std::vector<float> unstaged_part[2], unstaged_out[2];
    for (int q = 0; q < 2; ++q) {
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 1 << 20, (const __half*) dKc, (const __half*) dVc, kt, nullptr, nullptr, nullptr);
        capture(q ? unstaged_part[1] : unstaged_part[0]);
        (q ? unstaged_out[1] : unstaged_out[0]) = combine();
    }
    base_part = unstaged_part[0];
    CHECK(std::memcmp(unstaged_part[0].data(), unstaged_part[1].data(), npart * sizeof(float)) == 0);
    // CPU reference on the selected rows (base row p % base)
    std::vector<float> selK((size_t) nlist * 256), selV((size_t) nlist * 256);
    for (int j = 0; j < nlist; ++j) {
        const int br = hpos[(size_t) j] % base;
        for (int d = 0; d < 256; ++d) selK[(size_t) j * 256 + d] = base_kf[(size_t) br * 256 + d], selV[(size_t) j * 256 + d] = base_vf[(size_t) br * 256 + d];
    }
    std::vector<int> sel_pos(nlist);
    for (int j = 0; j < nlist; ++j) sel_pos[(size_t) j] = j;
    std::vector<float> ref(256);
    for (int q = 0; q < 2; ++q)
        for (int t = 0; t < Tq; ++t)
            for (int h = 0; h < 8; ++h) {
                ref_attn_head(selK, selV, sel_pos, qkv.data() + (size_t) t * 4608 + h * 512, scale, ref.data());
                for (int d = 0; d < 256; ++d) CHECK(approx(unstaged_out[q][(size_t) t * 2048 + h * 256 + d], ref[d]));
            }

    // staged contiguous, one launch a segment (as Engine::attn_qsa runs it), with the poisoned ktP / card rows present: parts
    // bit-equal to the unstaged true kt (a read of kv_at instead of Ks/Vs would return poisoned rows)
    std::vector<float> staged_part[2];
    for (int q = 0; q < 2; ++q) {
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        run(q != 0, 0, 1, (const __half*) dKcP, (const __half*) dVcP, ktP, (const __half*) dStgK[0], (const __half*) dStgV[0],
            nullptr);
        run(q != 0, 1, 2, (const __half*) dKcP, (const __half*) dVcP, ktP, (const __half*) dStgK[1], (const __half*) dStgV[1],
            nullptr);
        capture(q ? staged_part[1] : staged_part[0]);
    }
    // staged gather (smap per segment, gathered from the true host rows), with the poisoned ktP / card rows present
    std::vector<float> gather_part[2];
    for (int q = 0; q < 2; ++q) {
        CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
        for (int s = 0; s < 2; ++s)
            run(q != 0, s, s + 1, (const __half*) dKcP, (const __half*) dVcP, ktP, (const __half*) dGathK[s],
                (const __half*) dGathV[s], dmap[s]);
        capture(q ? gather_part[1] : gather_part[0]);
    }
    for (int q = 0; q < 2; ++q) {
        CHECK(std::memcmp(staged_part[q].data(), base_part.data(), npart * sizeof(float)) == 0);
        CHECK(std::memcmp(gather_part[q].data(), base_part.data(), npart * sizeof(float)) == 0);
        // and one combined output of the staged runs still matches the CPU reference
        CUCHECK(cudaMemcpy(dpart, gather_part[q].data(), npart * sizeof(float), cudaMemcpyHostToDevice));
        const std::vector<float> go = combine();
        for (int t = 0; t < Tq; ++t)
            for (int h = 0; h < 8; ++h) {
                ref_attn_head(selK, selV, sel_pos, qkv.data() + (size_t) t * 4608 + h * 512, scale, ref.data());
                for (int d = 0; d < 256; ++d) CHECK(approx(go[(size_t) t * 2048 + h * 256 + d], ref[d]));
            }
    }

    cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dKhP), cudaFree(dVhP), cudaFree(dKcP), cudaFree(dVcP),
        cudaFree(dbt), cudaFree(didn), cudaFree(dpl), cudaFree(dpln), cudaFree(dqkv), cudaFree(dpart), cudaFree(dout);
    for (int s = 0; s < 2; ++s)
        cudaFree(dStgK[s]), cudaFree(dStgV[s]), cudaFree(dGathK[s]), cudaFree(dGathV[s]), cudaFree(dmap[s]), cudaFree(dlist[s]),
            cudaFree(dcnt[s]);
}

// ------------------------------------------------------------------ two-tier (bt/Kh/Vh) and multi-slot (MS) consumers
struct TwoTierOut {
    std::vector<float> pf_qsa, pf_qsap, pf_qsa_part, pf_qsap_part;
    std::vector<float> w3, w3p, w3_nostg;
    std::vector<float> pfattn;
};

static void run_two_tier(const std::vector<float>& kf, const std::vector<float>& vf,
                         const std::vector<float>& qkv, TwoTierOut& o) {
    const int nrows = 80, nb = 20, cb = 6, Tq = 2, Tw = 2, Tpf = 5, G = 2;
    const float scale = 1.f / 16.f;
    const size_t rb = kv_row_bytes_h();
    std::vector<uint8_t> kb, vb;
    enc_rows(kf, nrows, kb);
    enc_rows(vf, nrows, vb);
    int blkSlot[20];
    for (int b = 0; b < nb; ++b) blkSlot[b] = -1;
    blkSlot[0] = 0, blkSlot[2] = 1, blkSlot[5] = 2, blkSlot[7] = 3, blkSlot[10] = 4, blkSlot[19] = 5;
    // card slots hold the mapped blocks; host rows for those blocks stay 0xEE (so reading host memory for a mapped block fails)
    std::vector<uint8_t> hKh(kb.size(), 0xEE), hVh(vb.size(), 0xEE);
    std::vector<uint8_t> cK((size_t) cb * 4 * rb), cV((size_t) cb * 4 * rb);
    for (int b = 0; b < nb; ++b) {
        const int s = blkSlot[b];
        for (int row = 0; row < 4; ++row) {
            if (s >= 0) {
                std::memcpy(cK.data() + ((size_t) s * 4 + row) * rb, kb.data() + (size_t) (4 * b + row) * rb, rb);
                std::memcpy(cV.data() + ((size_t) s * 4 + row) * rb, vb.data() + (size_t) (4 * b + row) * rb, rb);
            } else {
                std::memcpy(hKh.data() + (size_t) (4 * b + row) * rb, kb.data() + (size_t) (4 * b + row) * rb, rb);
                std::memcpy(hVh.data() + (size_t) (4 * b + row) * rb, vb.data() + (size_t) (4 * b + row) * rb, rb);
            }
        }
    }
    uint8_t* dKh = dalloc<uint8_t>(hKh.size());
    uint8_t* dVh = dalloc<uint8_t>(hVh.size());
    uint8_t* dKc = dalloc<uint8_t>(cK.size());
    uint8_t* dVc = dalloc<uint8_t>(cV.size());
    CUCHECK(cudaMemcpy(dKh, hKh.data(), hKh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVh, hVh.data(), hVh.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dKc, cK.data(), cK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dVc, cV.data(), cV.size(), cudaMemcpyHostToDevice));
    int* dbt = dalloc<int>(nb);
    int* didn = dalloc<int>(1);
    std::vector<int> hbt(blkSlot, blkSlot + nb);
    int zero = 0;
    CUCHECK(cudaMemcpy(dbt, hbt.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(didn, &zero, sizeof(int), cudaMemcpyHostToDevice));
    KvTier kt{};
    kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
    kt.bt = dbt, kt.idn = didn, kt.cb = cb;

    const int selBlocks[14] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 19};
    std::vector<int> hpos;
    for (int b : selBlocks)
        for (int row = 0; row < 4; ++row) hpos.push_back(4 * b + row);
    const int nlist = (int) hpos.size();   // 56, ascending, mapped and host blocks mixed
    std::vector<int> hpl((size_t) Tq * QSA_PL, 0), hpln(Tq, nlist);
    for (int t = 0; t < Tq; ++t)
        for (int j = 0; j < nlist; ++j) hpl[(size_t) t * QSA_PL + j] = hpos[(size_t) j];
    int* dpl = dalloc<int>((size_t) Tq * QSA_PL);
    int* dpln = dalloc<int>(Tq);
    CUCHECK(cudaMemcpy(dpl, hpl.data(), hpl.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dpln, hpln.data(), Tq * sizeof(int), cudaMemcpyHostToDevice));
    int* dppos = dalloc<int>(1);
    int* dTw = dalloc<int>(1);
    int hppos = 31, hTw = Tw;
    CUCHECK(cudaMemcpy(dppos, &hppos, sizeof(int), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dTw, &hTw, sizeof(int), cudaMemcpyHostToDevice));
    float* dqkv = dalloc<float>(qkv.size());
    CUCHECK(cudaMemcpy(dqkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> ref(256);
    auto check_out = [&](const std::vector<float>& out, int T, const std::vector<int>& positions) {
        CHECK(out.size() == (size_t) T * 2048);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < 8; ++h) {
                ref_attn_head(kf, vf, positions, qkv.data() + (size_t) t * 4608 + h * 512, scale, ref.data());
                for (int d = 0; d < 256; ++d) CHECK(approx(out[(size_t) t * 2048 + h * 256 + d], ref[d]));
            }
    };

    // ---- k_pf_qsa / k_pf_qsap over the sparse list, two-tier (mapped blocks in card slots, others in host rows)
    const size_t npart_pf = (size_t) Tq * G * 8 * 258;
    float* dpart_pf = dalloc<float>(npart_pf);
    __half* dh_pf_out = dalloc<__half>((size_t) Tq * 2048);
    auto run_pf = [&](bool qsap, std::vector<float>& out, std::vector<float>& part) {
        CUCHECK(cudaMemset(dpart_pf, 0, npart_pf * sizeof(float)));
        if (qsap)
            k_pf_qsap<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dpl, dpln, QSA_PL, scale, dpart_pf, kt);
        else
            k_pf_qsa<false><<<dim3(G, Tq), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dpl, dpln, QSA_PL, scale, dpart_pf, kt);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        part.resize(npart_pf);
        CUCHECK(cudaMemcpy(part.data(), dpart_pf, npart_pf * sizeof(float), cudaMemcpyDeviceToHost));
        k_pf_attn3c<<<dim3(8, Tq), 256>>>(dpart_pf, G, dpln, dqkv, dh_pf_out);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<__half> hh((size_t) Tq * 2048);
        CUCHECK(cudaMemcpy(hh.data(), dh_pf_out, hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        out = half_to_float(hh);
    };
    run_pf(false, o.pf_qsa, o.pf_qsa_part);
    run_pf(true, o.pf_qsap, o.pf_qsap_part);
    CHECK(std::memcmp(o.pf_qsa_part.data(), o.pf_qsap_part.data(), npart_pf * sizeof(float)) == 0);
    check_out(o.pf_qsa, Tq, hpos);
    check_out(o.pf_qsap, Tq, hpos);

    // ---- window sparse list, two-tier: k_w_attn3<false>, k_w_attn3p<true>, and both k_w_attn3c variants
    const size_t npart_w = (size_t) Tw * G * 8 * 258;
    float* dpart_w = dalloc<float>(npart_w);
    float* dout_w = dalloc<float>((size_t) Tw * 2048);
    auto combine_w = [&](bool st, std::vector<float>& dst) {
        if (st)
            k_w_attn3c<false><<<dim3(8, Tw), 256>>>(dpart_w, G, dppos, dpl, dpln, dqkv, dout_w, dTw);
        else
            k_w_attn3c<false, false><<<dim3(8, Tw), 256>>>(dpart_w, G, dppos, dpl, dpln, dqkv, dout_w, dTw);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        dst.resize((size_t) Tw * 2048);
        CUCHECK(cudaMemcpy(dst.data(), dout_w, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto run_w = [&](bool p, std::vector<float>& out) {
        CUCHECK(cudaMemset(dpart_w, 0, npart_w * sizeof(float)));
        if (p)
            k_w_attn3p<true><<<dim3(G, Tw), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dppos, dpl, dpln, QSA_PL, scale,
                                                   dpart_w, dTw, kt);
        else
            k_w_attn3<false><<<dim3(G, Tw), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dppos, dpl, dpln, QSA_PL, scale,
                                                   dpart_w, dTw, kt);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        combine_w(true, out);
    };
    run_w(false, o.w3);
    run_w(true, o.w3p);
    combine_w(false, o.w3_nostg);   // combines the k_w_attn3p<true> parts left in dpart_w
    check_out(o.w3, Tw, hpos);
    check_out(o.w3p, Tw, hpos);
    check_out(o.w3_nostg, Tw, hpos);

    // ---- k_pf_attn dense keys 0..31+t, two-tier
    __half* dh_pfa = dalloc<__half>((size_t) Tpf * 2048);
    k_pf_attn<<<2, 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, 31, Tpf, scale, dh_pfa, kt);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<__half> hha((size_t) Tpf * 2048);
    CUCHECK(cudaMemcpy(hha.data(), dh_pfa, hha.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    o.pfattn = half_to_float(hha);
    for (int t = 0; t < Tpf; ++t) {
        std::vector<int> pos;
        for (int p = 0; p <= 31 + t; ++p) pos.push_back(p);
        for (int h = 0; h < 8; ++h) {
            ref_attn_head(kf, vf, pos, qkv.data() + (size_t) t * 4608 + h * 512, scale, ref.data());
            for (int d = 0; d < 256; ++d) CHECK(approx(o.pfattn[(size_t) t * 2048 + h * 256 + d], ref[d]));
        }
    }

    cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dbt), cudaFree(didn), cudaFree(dpl), cudaFree(dpln),
        cudaFree(dppos), cudaFree(dTw), cudaFree(dqkv), cudaFree(dpart_pf), cudaFree(dh_pf_out), cudaFree(dpart_w), cudaFree(dout_w),
        cudaFree(dh_pfa);
}

static void test_two_tier() {
    std::vector<float> kf, vf, qkv;
    make_eq_rows(kf, vf, 80, 0x71c3u);
    check_eq_rows_varied(kf, vf, 80);
    make_qkv_floats(qkv, 5, 0x8b4du);
    TwoTierOut i;
    run_two_tier(kf, vf, qkv, i);
    CHECK(!i.pf_qsa.empty() && !i.pf_qsap.empty() && !i.pf_qsa_part.empty() && !i.pf_qsap_part.empty());
    CHECK(!i.w3.empty() && !i.w3p.empty() && !i.w3_nostg.empty() && !i.pfattn.empty());
}

struct MsOut {
    std::vector<float> ms3_dense, ms3p_dense, ms3_sparse, ms3p_sparse;
};

static void run_ms(const std::vector<float>& kf, const std::vector<float>& vf,
                   const std::vector<float>& qkv, const std::vector<float>& qkvw, const std::vector<float>& qn,
                   const std::vector<float>& kn, const std::vector<float>& eqv, MsOut& o) {
    const size_t rb = kv_row_bytes_h();
    const int T = 2;
    const float scale = 1.f / 16.f;

    // ---- k_w_attn_prep<true> (MS): row t=0 slot 0 pos 3 in two tiers (host row 3 and slot 0 card row 3);
    //      row t=1 slot 1 pos 1 in its own card buffer (kt cleared for slot 1)
    {
        const int host_rows = 8, card_rows = 8;
        float* dqkvw = dalloc<float>((size_t) T * 4608);
        float* dqn = dalloc<float>(256);
        float* dkn = dalloc<float>(256);
        uint8_t* dKh = dalloc<uint8_t>((size_t) host_rows * rb);
        uint8_t* dVh = dalloc<uint8_t>((size_t) host_rows * rb);
        uint8_t* dKc0 = dalloc<uint8_t>((size_t) card_rows * rb);
        uint8_t* dVc0 = dalloc<uint8_t>((size_t) card_rows * rb);
        uint8_t* dKc1 = dalloc<uint8_t>((size_t) card_rows * rb);
        uint8_t* dVc1 = dalloc<uint8_t>((size_t) card_rows * rb);
        CUCHECK(cudaMemcpy(dqkvw, qkvw.data(), qkvw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dqn, qn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dkn, kn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemset(dKh, 0xEE, (size_t) host_rows * rb));
        CUCHECK(cudaMemset(dVh, 0xEE, (size_t) host_rows * rb));
        CUCHECK(cudaMemset(dKc0, 0xEE, (size_t) card_rows * rb));
        CUCHECK(cudaMemset(dVc0, 0xEE, (size_t) card_rows * rb));
        CUCHECK(cudaMemset(dKc1, 0xEE, (size_t) card_rows * rb));
        CUCHECK(cudaMemset(dVc1, 0xEE, (size_t) card_rows * rb));
        int* dpos = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int* dbt = dalloc<int>(1);
        int* didn = dalloc<int>(1);
        int hp = 3, hT = T, hbt0 = 0, hzero = 0;
        CUCHECK(cudaMemcpy(dpos, &hp, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &hT, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dbt, &hbt0, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn, &hzero, sizeof(int), cudaMemcpyHostToDevice));
        MTab hmt{};
        hmt.n = 2, hmt.r0 = 1, hmt.p0 = 3;
        hmt.slot[0] = 0, hmt.o[0] = 0, hmt.r[0] = 1, hmt.b[0] = 0, hmt.pos[0] = 3;
        hmt.slot[1] = 1, hmt.o[1] = 1, hmt.r[1] = 1, hmt.b[1] = 0, hmt.pos[1] = 1;
        hmt.re[0] = 0, hmt.re[1] = 1;
        MTab* dmt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(dmt, &hmt, sizeof(MTab), cudaMemcpyHostToDevice));
        SPtr hsp[2]{};
        hsp[0].Kc = (__half*) dKc0, hsp[0].Vc = (__half*) dVc0;
        hsp[1].Kc = (__half*) dKc1, hsp[1].Vc = (__half*) dVc1;
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.idn = didn, kt.cb = 1;
        hsp[0].kt = kt;   // MS reads each slot's tier from SPtr (slot 1: zeroed kt, its card rows hold every position)
        SPtr* dsp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(dsp, hsp, 2 * sizeof(SPtr), cudaMemcpyHostToDevice));
        k_w_attn_prep<true><<<dim3(9, T), 256>>>(dqkvw, dqn, dkn, nullptr, nullptr, dpos, 1e7f, 1e-6f, dT, kt, dmt, dsp);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> wKh((size_t) host_rows * rb), wVh((size_t) host_rows * rb), wKc0((size_t) card_rows * rb),
            wVc0((size_t) card_rows * rb), wKc1((size_t) card_rows * rb), wVc1((size_t) card_rows * rb);
        CUCHECK(cudaMemcpy(wKh.data(), dKh, wKh.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wVh.data(), dVh, wVh.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wKc0.data(), dKc0, wKc0.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wVc0.data(), dVc0, wVc0.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wKc1.data(), dKc1, wKc1.size(), cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(wVc1.data(), dVc1, wVc1.size(), cudaMemcpyDeviceToHost));
        const int poses[2] = {3, 1};
        for (int t = 0; t < T; ++t) {
            float refK[256];
            ref_prep_key(qkvw.data() + (size_t) t * 4608 + 8 * 512, kn.data(), poses[t], 1e-6f, 1e7f, refK);
            if (t == 0) {
                const uint8_t* hKr = wKh.data() + (size_t) 3 * rb;
                const uint8_t* hVr = wVh.data() + (size_t) 3 * rb;
                const uint8_t* cKr = wKc0.data() + (size_t) 3 * rb;
                const uint8_t* cVr = wVc0.data() + (size_t) 3 * rb;
                CHECK(std::memcmp(hKr, cKr, rb) == 0);
                CHECK(std::memcmp(hVr, cVr, rb) == 0);
                check_prep_kv_row(hKr, refK);
                check_prep_v_exact(hVr, &eqv[(size_t) 1 * 256]);
            } else {
                const uint8_t* cKr = wKc1.data() + (size_t) 1 * rb;
                const uint8_t* cVr = wVc1.data() + (size_t) 1 * rb;
                check_prep_kv_row(cKr, refK);
                check_prep_v_exact(cVr, &eqv[(size_t) 2 * 256]);
            }
        }
        for (int p = 0; p < host_rows; ++p)
            if (p != 3)
                for (size_t j = 0; j < rb; ++j) CHECK(wKh[(size_t) p * rb + j] == 0xEE && wVh[(size_t) p * rb + j] == 0xEE);
        for (int r = 0; r < card_rows; ++r)
            if (r != 3)
                for (size_t j = 0; j < rb; ++j) CHECK(wKc0[(size_t) r * rb + j] == 0xEE && wVc0[(size_t) r * rb + j] == 0xEE);
        for (int r = 0; r < card_rows; ++r)
            if (r != 1)
                for (size_t j = 0; j < rb; ++j) CHECK(wKc1[(size_t) r * rb + j] == 0xEE && wVc1[(size_t) r * rb + j] == 0xEE);
        cudaFree(dqkvw), cudaFree(dqn), cudaFree(dkn), cudaFree(dKh), cudaFree(dVh), cudaFree(dKc0), cudaFree(dVc0), cudaFree(dKc1),
            cudaFree(dVc1), cudaFree(dpos), cudaFree(dT), cudaFree(dbt), cudaFree(didn), cudaFree(dmt), cudaFree(dsp);
    }

    // ---- MS attention: row t=0 slot 0 pos 31 (two tiers on slot 0: blocks 0,2,5,7 in card slots, others in host rows);
    //      row t=1 slot 1 pos 15 (its own card rows 0..15, kt cleared)
    {
        const int nrows = 40, nb2 = 8, cb2 = 4, G = 2;
        std::vector<uint8_t> kb, vb;
        enc_rows(kf, nrows, kb);
        enc_rows(vf, nrows, vb);
        int blkSlot[8];
        for (int b = 0; b < nb2; ++b) blkSlot[b] = -1;
        blkSlot[0] = 0, blkSlot[2] = 1, blkSlot[5] = 2, blkSlot[7] = 3;
        std::vector<uint8_t> hKh((size_t) 32 * rb, 0xEE), hVh((size_t) 32 * rb, 0xEE);
        std::vector<uint8_t> cK((size_t) cb2 * 4 * rb), cV((size_t) cb2 * 4 * rb);
        for (int b = 0; b < nb2; ++b) {
            const int s = blkSlot[b];
            for (int row = 0; row < 4; ++row) {
                if (s >= 0) {
                    std::memcpy(cK.data() + ((size_t) s * 4 + row) * rb, kb.data() + (size_t) (4 * b + row) * rb, rb);
                    std::memcpy(cV.data() + ((size_t) s * 4 + row) * rb, vb.data() + (size_t) (4 * b + row) * rb, rb);
                } else {
                    std::memcpy(hKh.data() + (size_t) (4 * b + row) * rb, kb.data() + (size_t) (4 * b + row) * rb, rb);
                    std::memcpy(hVh.data() + (size_t) (4 * b + row) * rb, vb.data() + (size_t) (4 * b + row) * rb, rb);
                }
            }
        }
        uint8_t* dKh = dalloc<uint8_t>(hKh.size());
        uint8_t* dVh = dalloc<uint8_t>(hVh.size());
        uint8_t* dKc = dalloc<uint8_t>(cK.size());
        uint8_t* dVc = dalloc<uint8_t>(cV.size());
        uint8_t* dKc1 = dalloc<uint8_t>((size_t) 16 * rb);
        uint8_t* dVc1 = dalloc<uint8_t>((size_t) 16 * rb);
        CUCHECK(cudaMemcpy(dKh, hKh.data(), hKh.size(), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVh, hVh.data(), hVh.size(), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dKc, cK.data(), cK.size(), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVc, cV.data(), cV.size(), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dKc1, kb.data(), (size_t) 16 * rb, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dVc1, vb.data(), (size_t) 16 * rb, cudaMemcpyHostToDevice));
        int* dbt = dalloc<int>(nb2);
        int* didn = dalloc<int>(1);
        std::vector<int> hbt(blkSlot, blkSlot + nb2);
        int zero = 0;
        CUCHECK(cudaMemcpy(dbt, hbt.data(), nb2 * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(didn, &zero, sizeof(int), cudaMemcpyHostToDevice));
        KvTier kt{};
        kt.Kh = (__half*) dKh, kt.Vh = (__half*) dVh;
        kt.bt = dbt, kt.idn = didn, kt.cb = cb2;
        MTab hmt{};
        hmt.n = 2, hmt.r0 = 1, hmt.p0 = 31;
        hmt.slot[0] = 0, hmt.o[0] = 0, hmt.r[0] = 1, hmt.b[0] = 0, hmt.pos[0] = 31;
        hmt.slot[1] = 1, hmt.o[1] = 1, hmt.r[1] = 1, hmt.b[1] = 0, hmt.pos[1] = 15;
        hmt.re[0] = 0, hmt.re[1] = 1;
        MTab* dmt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(dmt, &hmt, sizeof(MTab), cudaMemcpyHostToDevice));
        SPtr hsp[2]{};
        hsp[0].Kc = (__half*) dKc, hsp[0].Vc = (__half*) dVc;
        hsp[1].Kc = (__half*) dKc1, hsp[1].Vc = (__half*) dVc1;
        hsp[0].kt = kt;   // slot 0's tier; slot 1 keeps the zeroed kt (its card rows hold every position)
        SPtr* dsp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(dsp, hsp, 2 * sizeof(SPtr), cudaMemcpyHostToDevice));
        float* dqkv = dalloc<float>(qkv.size());
        CUCHECK(cudaMemcpy(dqkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        int* dppos = dalloc<int>(1);
        int* dT = dalloc<int>(1);
        int hppos = 31, hT = T;
        CUCHECK(cudaMemcpy(dppos, &hppos, sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &hT, sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> lst0 = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31};
        std::vector<int> lst1 = {0, 1, 4, 5, 8, 9, 12, 13};
        std::vector<int> hpls((size_t) T * QSA_PL, 0);
        for (size_t j = 0; j < lst0.size(); ++j) hpls[j] = lst0[j];
        for (size_t j = 0; j < lst1.size(); ++j) hpls[(size_t) QSA_PL + j] = lst1[j];
        std::vector<int> hplsn = {(int) lst0.size(), (int) lst1.size()};
        int* dpls = dalloc<int>((size_t) T * QSA_PL);
        int* dplsn = dalloc<int>(T);
        CUCHECK(cudaMemcpy(dpls, hpls.data(), hpls.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dplsn, hplsn.data(), T * sizeof(int), cudaMemcpyHostToDevice));
        const size_t npart = (size_t) T * G * 8 * 258;
        float* dpart = dalloc<float>(npart);
        float* dout = dalloc<float>((size_t) T * 2048);
        auto run_ms = [&](int kind, std::vector<float>& out) {
            CUCHECK(cudaMemset(dpart, 0, npart * sizeof(float)));
            const bool p = (kind & 1) != 0, sparse = kind >= 2;
            const int* pl = sparse ? dpls : nullptr;
            const int* pln = sparse ? dplsn : nullptr;
            if (!p)
                k_w_attn3<false, true><<<dim3(G, T), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dppos, pl, pln, QSA_PL, scale,
                                                            dpart, dT, kt, dmt, dsp);
            else
                k_w_attn3p<true, true><<<dim3(G, T), 256>>>(dqkv, (const __half*) dKc, (const __half*) dVc, dppos, pl, pln, QSA_PL, scale,
                                                            dpart, dT, kt, dmt, dsp);
            CUCHECK(cudaGetLastError());
            CUCHECK(cudaDeviceSynchronize());
            k_w_attn3c<true><<<dim3(8, T), 256>>>(dpart, G, dppos, pl, pln, dqkv, dout, dT, dmt);
            CUCHECK(cudaGetLastError());
            CUCHECK(cudaDeviceSynchronize());
            out.resize((size_t) T * 2048);
            CUCHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        };
        run_ms(0, o.ms3_dense);
        run_ms(1, o.ms3p_dense);
        run_ms(2, o.ms3_sparse);
        run_ms(3, o.ms3p_sparse);
        std::vector<int> dense0, dense1;
        for (int p = 0; p <= 31; ++p) dense0.push_back(p);
        for (int p = 0; p <= 15; ++p) dense1.push_back(p);
        auto check_ms = [&](const std::vector<float>& out, const std::vector<int>& p0, const std::vector<int>& p1) {
            CHECK(out.size() == (size_t) T * 2048);
            const std::vector<int>* ps[2] = {&p0, &p1};
            std::vector<float> ref(256);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < 8; ++h) {
                    ref_attn_head(kf, vf, *ps[t], qkv.data() + (size_t) t * 4608 + h * 512, scale, ref.data());
                    for (int d = 0; d < 256; ++d) CHECK(approx(out[(size_t) t * 2048 + h * 256 + d], ref[d]));
                }
        };
        check_ms(o.ms3_dense, dense0, dense1);
        check_ms(o.ms3p_dense, dense0, dense1);
        check_ms(o.ms3_sparse, lst0, lst1);
        check_ms(o.ms3p_sparse, lst0, lst1);
        cudaFree(dKh), cudaFree(dVh), cudaFree(dKc), cudaFree(dVc), cudaFree(dKc1), cudaFree(dVc1), cudaFree(dbt), cudaFree(didn),
            cudaFree(dmt), cudaFree(dsp), cudaFree(dqkv), cudaFree(dppos), cudaFree(dT), cudaFree(dpls), cudaFree(dplsn), cudaFree(dpart),
            cudaFree(dout);
    }
}

static void test_ms() {
    std::vector<float> kf, vf, eqk, eqv, qkv;
    make_eq_rows(kf, vf, 80, 0xc31du);
    check_eq_rows_varied(kf, vf, 80);
    make_eq_rows(eqk, eqv, 4, 0xd42eu);
    (void) eqk;
    make_qkv_floats(qkv, 5, 0xe53fu);
    std::vector<float> qn(256), kn(256);
    for (int i = 0; i < 256; ++i) {
        qn[i] = 0.5f + 0.01f * (float) (i % 37) + 0.002f * (float) (i % 5);
        kn[i] = 0.75f + 0.013f * (float) ((i * 7) % 29);
    }
    std::vector<float> qkvw((size_t) 2 * 4608);
    uint32_t ws = 0xf64au;
    for (int t = 0; t < 2; ++t) {
        float* row = qkvw.data() + (size_t) t * 4608;
        for (int i = 0; i < 4096; ++i) row[i] = ((float) ((int) (rng_next(ws) % 201) - 100)) * 0.01f;
        for (int i = 0; i < 256; ++i) row[8 * 512 + i] = ((float) ((int) (rng_next(ws) % 201) - 100)) * 0.01f + 0.1f * (float) ((i % 5) - 2);
        for (int i = 0; i < 256; ++i) row[8 * 512 + 256 + i] = eqv[(size_t) (t + 1) * 256 + i];
    }
    MsOut i;
    run_ms(kf, vf, qkv, qkvw, qn, kn, eqv, i);
    CHECK(!i.ms3_dense.empty() && !i.ms3p_dense.empty() && !i.ms3_sparse.empty() && !i.ms3p_sparse.empty());
}

// ------------------------------------------------------------------ Q4E_CHECK guard traps (child process, fresh CUDA context)
// kv_q8_store's own Q4E_CHECK: every lane's i = (tid + 1) & 31 breaks i & 31 == lane (blockDim 32, warp converged at __syncwarp)
__global__ void k_guard_q8_store(uint8_t* row) {
    const int i = (threadIdx.x + 1) & 31;
    kv_q8_store(row, row + kv_row_bytes(), nullptr, nullptr, i, 1.f, 1.f);
}
static int run_guard_mode(const char* name) {
    float* dqkv = dalloc<float>(4608);
    float* dpart = dalloc<float>(4 * 8 * 258);
    __half* dKV = dalloc<__half>(512);
    int* dints = dalloc<int>(4);
    int hi[4] = {0, 1, 0, 0};   // ppos=0, pT[0]=1
    CUCHECK(cudaMemcpy(dints, hi, sizeof(hi), cudaMemcpyHostToDevice));
    int* dpl = dalloc<int>(QSA_PL);
    int* dpln = dalloc<int>(1);
    CUCHECK(cudaMemset(dpl, 0, QSA_PL * sizeof(int)));
    CUCHECK(cudaMemset(dpln, 0, sizeof(int)));
    if (g_fails) return 3;
    const int* ppos = dints;
    const int* pT = dints + 1;
    const float scale = 1.f / 16.f;
    if (!std::strcmp(name, "k_w_attn3<true>"))
        k_w_attn3<true><<<dim3(1, 1), 256>>>(dqkv, (const __half*) dKV, (const __half*) dKV, ppos, nullptr, nullptr, QSA_PL, scale, dpart, pT);
    else if (!std::strcmp(name, "k_w_attn3p<false>"))
        k_w_attn3p<false><<<dim3(1, 1), 256>>>(dqkv, (const __half*) dKV, (const __half*) dKV, ppos, nullptr, nullptr, QSA_PL, scale, dpart, pT);
    else if (!std::strcmp(name, "k_pf_qsa<true>"))
        k_pf_qsa<true><<<dim3(1, 1), 256>>>(dqkv, (const __half*) dKV, (const __half*) dKV, dpl, dpln, QSA_PL, scale, dpart);
    else if (!std::strcmp(name, "k_pf_qsap<true>"))
        k_pf_qsap<true><<<dim3(1, 1), 256>>>(dqkv, (const __half*) dKV, (const __half*) dKV, dpl, dpln, QSA_PL, scale, dpart);
    else if (!std::strcmp(name, "kv_q8_store"))
        k_guard_q8_store<<<1, 32>>>((uint8_t*) dKV);
    else
        return 4;
    const cudaError_t launch = cudaGetLastError();
    if (launch != cudaSuccess) {
        std::printf("FAIL guard %s: launch failed (%s), not a trap\n", name, cudaGetErrorString(launch));
        return 5;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync == cudaSuccess) {
        std::printf("FAIL guard %s: kernel ran without a trap\n", name);
        return 2;
    }
    // __trap() reports an illegal instruction (CUDA 13) or an unspecified launch failure (CUDA 12 on Pascal); an illegal
    // address or a misaligned access is a different error and must not count as the guard
    if (sync != cudaErrorIllegalInstruction && sync != cudaErrorLaunchFailure) {
        std::printf("FAIL guard %s: unexpected error (%s), not the Q4E_CHECK trap\n", name, cudaGetErrorString(sync));
        return 6;
    }
    std::printf("guard %s: trapped as expected (%s)\n", name, cudaGetErrorString(sync));
    return 0;
}

static void test_guards() {
    const char* names[] = {"k_w_attn3<true>", "k_w_attn3p<false>", "k_pf_qsa<true>", "k_pf_qsap<true>", "kv_q8_store"};
    for (const char* name : names) {
        const pid_t pid = fork();
        if (pid < 0) {
            std::printf("FAIL guard %s: fork\n", name);
            ++g_fails;
            continue;
        }
        if (pid == 0) {
            setenv("Q4E_TEST_GUARD", name, 1);
            execl("/proc/self/exe", "test_kv_int8", (char*) nullptr);
            _exit(127);
        }
        int st = 0;
        if (waitpid(pid, &st, 0) < 0) {
            std::printf("FAIL guard %s: waitpid\n", name);
            ++g_fails;
            continue;
        }
        const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        if (!ok) {
            std::printf("FAIL guard %s: child %s %d\n", name, WIFEXITED(st) ? "exit" : "signal",
                        WIFEXITED(st) ? WEXITSTATUS(st) : (WIFSIGNALED(st) ? WTERMSIG(st) : -1));
            ++g_fails;
        }
    }
}

static bool test_device_all() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("test_kv_int8: no CUDA device (set Q4E_TEST_NO_GPU=1 to run only the host checks)\n");
        cudaGetLastError();
        return false;
    }
    int* dprobe = dalloc<int>(4);
    int probe[4] = {};
    t_probe<<<1, 1>>>(dprobe);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    CUCHECK(cudaMemcpy(probe, dprobe, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(probe[0] == 1);
    CHECK(probe[1] == 272);
    CHECK(probe[2] == 17);

    // ------------------------------- int8 store and loads
    const int rows = 5;
    const size_t rbytes = kv_row_bytes_h();
    CHECK(rbytes == 272);
    std::vector<float> kf((size_t) rows * 256), vf((size_t) rows * 256);
    // row 0: outliers exceeding the int8 range after scaling: clamps to +-127
    for (int i = 0; i < 256; ++i) {
        kf[i] = (i & 1) ? 1000.f : -1000.f;
        vf[i] = (i & 1) ? -500.f : 500.f;
    }
    kf[7] = 0.f, kf[70] = 123.5f;
    // row 1: all zeros (both rows): scale bits 0, q 0
    // row 2: tiny nonzero values (amax 1e-6, below the old underflow threshold 3.8e-6)
    for (int i = 0; i < 256; ++i) {
        const float pat = (float) ((i % 7) - 3) * (1e-6f / 3.f);
        kf[2 * 256 + i] = pat;
        vf[2 * 256 + i] = -pat * 0.5f;
    }
    // row 3: independent blocks: block 0 tiny, block 3 zero, block 4 single nonzero, block 7 ~1.0; rest small values
    for (int i = 0; i < 256; ++i) {
        const int b = i >> 5;
        float x = 0.01f * (float) ((i & 15) - 8);
        if (b == 0) x = (i == 5) ? 2e-6f : -1e-6f * (float) (i % 3);
        if (b == 3) x = 0.f;
        if (b == 4) x = (i == 130) ? -0.25f : 0.f;
        if (b == 7) x = (float) ((i % 11) - 5) * 0.2f;
        kf[3 * 256 + i] = x;
        vf[3 * 256 + i] = (b == 2) ? 0.f : -x * 0.75f;
    }
    // row 4: signed full-ish codes: values that quantize near +-127 with a scale of 1/2
    for (int i = 0; i < 256; ++i) {
        kf[4 * 256 + i] = (float) ((i % 255) - 127) * 0.5f;
        vf[4 * 256 + i] = (float) ((127 - (i % 255))) * 0.25f;
    }

    uint8_t *dK = dalloc<uint8_t>(rows * rbytes + 64), *dV = dalloc<uint8_t>(rows * rbytes + 64);
    uint8_t *dKh = dalloc<uint8_t>(rows * rbytes + 64), *dVh = dalloc<uint8_t>(rows * rbytes + 64);
    CUCHECK(cudaMemset(dK + rows * rbytes, 0xAB, 64));   // guard after the rows
    CUCHECK(cudaMemset(dV + rows * rbytes, 0xAB, 64));
    float *dkf = dalloc<float>((size_t) rows * 256), *dvf = dalloc<float>((size_t) rows * 256);
    CUCHECK(cudaMemcpy(dkf, kf.data(), kf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dvf, vf.data(), vf.size() * sizeof(float), cudaMemcpyHostToDevice));
    t_store_rows<<<rows, 256>>>(dK, dV, dKh, dVh, dkf, dvf, rows);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hK(rows * rbytes), hV(rows * rbytes), hKh(rows * rbytes), hVh(rows * rbytes);
    uint8_t guard[64];
    CUCHECK(cudaMemcpy(hK.data(), dK, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hV.data(), dV, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hKh.data(), dKh, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hVh.data(), dVh, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(guard, dK + rows * rbytes, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);
    CUCHECK(cudaMemcpy(guard, dV + rows * rbytes, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);

    // null host rows: the same bytes, no crash
    uint8_t *dKn = dalloc<uint8_t>(rbytes), *dVn = dalloc<uint8_t>(rbytes);
    t_store_rows<<<1, 256>>>(dKn, dVn, nullptr, nullptr, dkf, dvf, 1);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hKn(rbytes), hVn(rbytes);
    CUCHECK(cudaMemcpy(hKn.data(), dKn, rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hVn.data(), dVn, rbytes, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hKn.data(), hK.data(), rbytes) == 0);
    CHECK(std::memcmp(hVn.data(), hV.data(), rbytes) == 0);

    // valid block shapes: 32, 64 and 128 threads a block (kv_q8_store's blockDim precondition is exercised, not just 256)
    for (int bw : {32, 64, 128}) {
        const int gy = 256 / bw;
        CUCHECK(cudaMemset(dK, 0x5A, rows * rbytes));
        CUCHECK(cudaMemset(dV, 0x5A, rows * rbytes));
        t_store_rows_bw<<<dim3(rows, gy), bw>>>(dK, dV, dkf, dvf, rows);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hKb(rows * rbytes), hVb(rows * rbytes);
        CUCHECK(cudaMemcpy(hKb.data(), dK, rows * rbytes, cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hVb.data(), dV, rows * rbytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hKb.data(), hK.data(), rows * rbytes) == 0);
        CHECK(std::memcmp(hVb.data(), hV.data(), rows * rbytes) == 0);
    }
    // restore the 256-thread store output with host rows for the checks below
    t_store_rows<<<rows, 256>>>(dK, dV, dKh, dVh, dkf, dvf, rows);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());

    // reference check of every row / block / value against the host quantization
    for (int r = 0; r < rows; ++r) {
        uint8_t* krow = hK.data() + (size_t) r * rbytes;
        uint8_t* vrow = hV.data() + (size_t) r * rbytes;
        // host rows kh/vh hold the same bytes
        CHECK(std::memcmp(krow, hKh.data() + (size_t) r * rbytes, rbytes) == 0);
        CHECK(std::memcmp(vrow, hVh.data() + (size_t) r * rbytes, rbytes) == 0);
        for (int b = 0; b < 8; ++b) {
            float ak = 0.f, av = 0.f;
            for (int l = 0; l < 32; ++l) {
                const int i = 32 * b + l;
                ak = std::fmax(ak, std::fabs(kf[(size_t) r * 256 + i]));
                av = std::fmax(av, std::fabs(vf[(size_t) r * 256 + i]));
            }
            const uint16_t sbk = ref_scale_bits(ak), sbv = ref_scale_bits(av);
            CHECK(rd16(krow + 256 + 2 * b) == sbk);
            CHECK(rd16(vrow + 256 + 2 * b) == sbv);
            if (ak == 0.f)
                CHECK(sbk == 0);
            else if (ak < 3.78e-6f)
                CHECK(sbk == 1);   // the near-zero floor
            const float sk = half_from_bits(sbk), sv = half_from_bits(sbv);
            for (int l = 0; l < 32; ++l) {
                const int i = 32 * b + l;
                const int8_t qk = (int8_t) krow[i], qv = (int8_t) vrow[i];
                CHECK(qk >= -127 && qk <= 127);
                CHECK(qv >= -127 && qv <= 127);
                CHECK((int) qk == ref_quant(kf[(size_t) r * 256 + i], sk));
                CHECK((int) qv == ref_quant(vf[(size_t) r * 256 + i], sv));
                if (r == 1) {
                    CHECK(qk == 0 && qv == 0);
                }
                if (r == 0) {
                    // clamped outliers: +-1000 -> +-127, -500 / +500 on V -> +-127
                    if (i == 0) { CHECK(qk == -127); CHECK(qv == 127); }
                    if (i == 1) { CHECK(qk == 127); CHECK(qv == -127); }
                }
            }
        }
    }
    // row 2 (tiny block) is nonzero after the scale floor, with scale bits 1 in every block
    for (int b = 0; b < 8; ++b) {
        CHECK(rd16(hK.data() + 2 * rbytes + 256 + 2 * b) == 1);
        bool any = false;
        for (int l = 0; l < 32; ++l)
            if ((int8_t) hK[2 * rbytes + 32 * b + l] != 0) any = true;
        CHECK(any);
    }
    // row 3 zero block has scale 0 and all-zero q; single-nonzero block has one nonzero q
    {
        const uint8_t* row = hK.data() + 3 * rbytes;
        CHECK(rd16(row + 256 + 2 * 3) == 0);
        for (int l = 0; l < 32; ++l) CHECK(row[96 + l] == 0);
        CHECK(rd16(row + 256 + 2 * 4) != 0);
        int nz = 0;
        for (int l = 0; l < 32; ++l) nz += row[128 + l] != 0;
        CHECK(nz == 1);
    }

    // device loads: kv_ld4p<true> == <false>, kv_up == kv_ld4 == kv_ld1 == q * scale (exact f32 products)
    float* dout4 = dalloc<float>(8 * 256);   // up to 6 rows in the copy checks
    float* dout1 = dalloc<float>(8 * 256);
    int* dmis = dalloc<int>(1);
    t_loads<<<rows, 64>>>(dK, rows, dout4, dout1, dmis);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    int mis = 0;
    CUCHECK(cudaMemcpy(&mis, dmis, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(mis == 0);
    std::vector<float> out4(8 * 256), out1(8 * 256);
    CUCHECK(cudaMemcpy(out4.data(), dout4, out4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(out1.data(), dout1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* krow = hK.data() + (size_t) r * rbytes;
        for (int i = 0; i < 256; ++i) {
            const float s = half_from_bits(rd16(krow + 256 + 2 * (i >> 5)));
            const float want = (float) (int8_t) krow[i] * s;
            CHECK(out4[(size_t) r * 256 + i] == want);
            CHECK(out1[(size_t) r * 256 + i] == want);
        }
    }
    // also compare device loads against V rows
    t_loads<<<rows, 64>>>(dV, rows, dout4, dout1, dmis);
    CUCHECK(cudaDeviceSynchronize());
    CUCHECK(cudaMemcpy(out4.data(), dout4, out4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(out1.data(), dout1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* vrow = hV.data() + (size_t) r * rbytes;
        for (int i = 0; i < 256; ++i) {
            const float s = half_from_bits(rd16(vrow + 256 + 2 * (i >> 5)));
            const float want = (float) (int8_t) vrow[i] * s;
            CHECK(out4[(size_t) r * 256 + i] == want);
            CHECK(out1[(size_t) r * 256 + i] == want);
        }
    }

    // ------------------------------- row boundaries and non-multiple-of-4 contiguous copies
    // copy npos positions (npos = 1, 2, 3, 5, 6: not multiples of 4) from a source offset to a destination offset,
    // the way slot copies move rows: npos * kv_row_bytes_h bytes
    uint8_t *dSrc = dalloc<uint8_t>(7 * rbytes), *dDst = dalloc<uint8_t>(9 * rbytes + 64);
    std::vector<uint8_t> hSrc(7 * rbytes);
    for (int r = 0; r < 7; ++r) std::memcpy(hSrc.data() + (size_t) r * rbytes, hK.data() + (size_t) (r % rows) * rbytes, rbytes);
    CUCHECK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size(), cudaMemcpyHostToDevice));
    for (int npos : {1, 2, 3, 5, 6}) {
        const int s0 = 1, d0 = 2;   // source rows s0.., destination rows d0..
        CUCHECK(cudaMemset(dDst, 0xCD, 9 * rbytes + 64));
        CUCHECK(cudaMemcpy(dDst + (size_t) d0 * rbytes, dSrc + (size_t) s0 * rbytes, (size_t) npos * rbytes, cudaMemcpyDeviceToDevice));
        std::vector<uint8_t> hDst(9 * rbytes + 64);
        CUCHECK(cudaMemcpy(hDst.data(), dDst, hDst.size(), cudaMemcpyDeviceToHost));
        for (int r = 0; r < 9; ++r) {
            const uint8_t* row = hDst.data() + (size_t) r * rbytes;
            const bool inside = r >= d0 && r < d0 + npos;
            if (inside)
                CHECK(std::memcmp(row, hSrc.data() + (size_t) (s0 + r - d0) * rbytes, rbytes) == 0);
            else
                for (size_t j = 0; j < rbytes; ++j) CHECK(row[j] == 0xCD);
        }
        for (int j = 0; j < 64; ++j) CHECK(hDst[9 * rbytes + j] == 0xCD);
        // device loads from the copied positions decode to the source rows' values
        t_loads<<<npos, 64>>>(dDst + (size_t) d0 * rbytes, npos, dout4, dout1, dmis);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(out4.data(), dout4, (size_t) npos * 256 * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < npos; ++r) {
            const uint8_t* row = hSrc.data() + (size_t) (s0 + r) * rbytes;
            for (int i = 0; i < 256; ++i) {
                const float s = half_from_bits(rd16(row + 256 + 2 * (i >> 5)));
                CHECK(out4[(size_t) r * 256 + i] == (float) (int8_t) row[i] * s);
            }
        }
    }
    // host->device contiguous copy of 3 rows (host staging to card, as stage_rows does)
    uint8_t* dStage = dalloc<uint8_t>(4 * rbytes);
    CUCHECK(cudaMemcpy(dStage + rbytes, hSrc.data() + 2 * rbytes, 3 * rbytes, cudaMemcpyHostToDevice));
    std::vector<uint8_t> hStage(4 * rbytes);
    CUCHECK(cudaMemcpy(hStage.data(), dStage, hStage.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hStage.data() + rbytes, hSrc.data() + 2 * rbytes, 3 * rbytes) == 0);

    // ------------------------------- kernel-level copy of the int8 K/V tier (k_kv_ident / k_kv_copy)
    test_kv_device_copy();

    // ------------------------------- special values, claim/fill/gather, prep and attention consumers, guard traps
    test_store_special();
    test_kv_claim_fill_gather();
    test_kv_fill_chain();
    test_kv_mt();
    test_prep();
    test_attn();
    test_two_tier();
    test_pf_segments();
    test_pf_segments_two_tier();
    test_ms();
    test_guards();   // child processes with a fresh CUDA context

    cudaFree(dK), cudaFree(dV), cudaFree(dKh), cudaFree(dVh), cudaFree(dKn), cudaFree(dVn), cudaFree(dkf), cudaFree(dvf);
    cudaFree(dout4), cudaFree(dout1), cudaFree(dmis), cudaFree(dSrc), cudaFree(dDst), cudaFree(dStage);
    cudaFree(dprobe);
    return true;
}

int main() {
    const char* gm = std::getenv("Q4E_TEST_GUARD");
    if (gm) return run_guard_mode(gm);
    test_scale_host();
    test_host_layout_compile_time();
    const char* no_gpu = std::getenv("Q4E_TEST_NO_GPU");
    const bool host_only = no_gpu && std::atoi(no_gpu) != 0;
    if (!host_only && !test_device_all()) {
        // a missing device is a skip with a distinct status, never a silent pass (host failures still fail)
        if (g_fails) {
            std::printf("test_kv_int8: %d host check(s) FAILED\n", g_fails);
            return 1;
        }
        return 77;
    }
    if (g_fails) {
        std::printf("test_kv_int8: %d check(s) FAILED\n", g_fails);
        return 1;
    }
    std::printf(host_only ? "test_kv_int8: host checks passed (device checks skipped: Q4E_TEST_NO_GPU)\n"
                          : "test_kv_int8: all checks passed\n");
    return 0;
}
