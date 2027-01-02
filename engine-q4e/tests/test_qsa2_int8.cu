// test_qsa2_int8.cu: k_pf_qsa2 with the int8 K/V build (Q4E_KV_INT8=1, Q4E_PF_QSA2=1) against k_pf_qsa<false> and
// k_pf_qsap<false> on int8 K/V rows (272 bytes: 256 int8 + 8 f16 scales); every part must be the same bits.
//
// Plain nvcc executable (no pytest); the device checks use GPU 0. Build from the repo root with
// CUDA 12.x and g++-13:
//
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN -DQ4E_KV_INT8=1 \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_qsa2_int8.cu -o /tmp/test_qsa2_int8
//   /tmp/test_qsa2_int8
// P100 (sm_60): the same line with -arch=sm_60 and without -DQ4E_TITAN (QSA_SEG 65536 / 1024-thread k_seg_list).
// Without a CUDA device (or with Q4E_TEST_NO_GPU=1) it exits 77 (skip). -DQ4E_CHK adds the bounds asserts but spills
// k_pf_qsa2 (255 registers, 248 local bytes), so the occupancy check is only made without it.
//
// Covers: one tier (the card's rows), G 1-4, with G 2 timed after a GPU warm-up; two tiers through KvTier (half the blocks
// in random card slots, the rest "host" rows in device memory as in mb_qsa2.cu, with the host rows of the cached blocks
// poisoned); whole staged segments and gathered segments (smap from k_pf_cover / k_seg_list / k_seg_gather, the K / V args
// poisoned); the RD_MISS path k_pf_qsa2<true> (card-slot blocks and missing ones gathered from the segment's host rows,
// the table built by k_pf_cover4 / k_pf_miss as in the engine, unused staging rows poisoned; the engine's Q4E_G3 wiring is
// not built here); and pf_qsa's env dispatch (Q4E_PF_QSA2=1), both its 9-argument one-tier call and its 14-argument
// staged / gathered form, against k_pf_qsa2. It also checks occupancy: k_pf_qsa2 0 local bytes and at least 4 blocks an
// SM; k_pf_qsa<false> / k_pf_qsap<false> on sm_61 must have pf::QSA_MB == 2 (else fail: missing -DQ4E_TITAN or
// -DQ4E_ARCH=61), and at least QSA_MB blocks an SM with at most 8 local bytes when QSA_MB is 2 (0 otherwise). The
// layout is compile-time (Q4E_KV_INT8=1); the test sets Q4E_PF_QSA2=1 itself before the first qsa2_on() call.
#if !defined(Q4E_KV_INT8) || Q4E_KV_INT8 != 1
#error "test_qsa2_int8.cu must be compiled with -DQ4E_KV_INT8=1 (the int8 build)"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "../src/q4e_pf.cuh"
#include "../src/q4e_pf2.cuh"   // k_pf_cover4, k_pf_miss: the RD_MISS table builders

using namespace q4e;
using pf::QSA_SEG;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void make_lists(int T, int r0, std::mt19937& rng, std::vector<int>& pl, std::vector<int>& pln) {
    pl.assign((size_t) T * QSA_PL, 0);
    pln.assign(T, 0);
    std::set<int> sel;
    const int nv0 = (r0 + 1) / 4;
    for (int i = 0; i < 8; ++i) sel.insert(i);
    while ((int) sel.size() < 8 + 16 * 16) {   // 16 runs of 16 blocks
        const int b0 = 8 + (int) (rng() % (unsigned) (nv0 - 24));
        for (int i = 0; i < 16 && (int) sel.size() < 8 + 16 * 16; ++i) sel.insert(b0 + i);
    }
    for (int i = 1; i <= 32; ++i) sel.insert(nv0 - i);   // the newest
    while ((int) sel.size() < QSA_TOP) sel.insert((int) (rng() % (unsigned) nv0));
    for (int t = 0; t < T; ++t) {
        const int r = r0 + t, nv = (r + 1) / 4;
        if (t > 0) {
            if (!sel.count(nv - 1)) {   // the newest complete block in, one older one out
                sel.insert(nv - 1);
                for (;;) {
                    auto it = sel.begin();
                    std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                    if (*it != nv - 1) {
                        sel.erase(it);
                        break;
                    }
                }
            }
            for (int c = rng() % 6; c > 0; --c) {   // a few others swapped
                const int nb = (int) (rng() % (unsigned) nv);
                if (sel.count(nb)) continue;
                auto it = sel.begin();
                std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                sel.erase(it);
                sel.insert(nb);
            }
        }
        if ((int) sel.size() != QSA_TOP || *sel.rbegin() >= nv) {
            std::fprintf(stderr, "make_lists failed\n");
            std::exit(1);
        }
        int* o = pl.data() + (size_t) t * QSA_PL;
        int c = 0;
        for (int x : sel)
            for (int m = 0; m < 4; ++m) o[c++] = 4 * x + m;
        const int ntail = (r + 1) & 3;
        for (int m = 0; m < ntail; ++m) o[c++] = r - ntail + 1 + m;
        pln[t] = c;
    }
}

struct Data {
    int T = 0, NPOS = 0;
    __half *K = nullptr, *V = nullptr;
    float* q = nullptr;
    int *pl = nullptr, *pln = nullptr;
};

static void fill_i8(std::vector<uint8_t>& h, int NPOS, std::mt19937& rng, bool key) {
    h.assign((size_t) NPOS * 272, 0);
    for (int p = 0; p < NPOS; ++p) {
        uint8_t* row = h.data() + (size_t) p * 272;
        const float f = (key && rng() % 10 == 0) ? 2.5f : 1.f;   // some keys stand out
        for (int b = 0; b < 8; ++b) {
            const float sc = f * (0.01f + 0.004f * (float) (rng() % 17));
            __half hs = __float2half_rn(sc);
            std::memcpy(row + 256 + 2 * b, &hs, 2);
            for (int i = 0; i < 32; ++i) row[32 * b + i] = (uint8_t) (int8_t) ((int) (rng() % 201) - 100);
        }
    }
}

static Data make_data(int T, int r0, std::mt19937& rng) {
    Data d;
    d.T = T;
    d.NPOS = r0 + T + 4;
    std::vector<uint8_t> hk, hv;
    fill_i8(hk, d.NPOS, rng, true);
    fill_i8(hv, d.NPOS, rng, false);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq((size_t) T * 4608);
    for (auto& x : hq) x = 0.5f * nd(rng);
    std::vector<int> hpl, hpln;
    make_lists(T, r0, rng, hpl, hpln);
    CK(cudaMalloc((void**) &d.K, hk.size()));
    CK(cudaMalloc((void**) &d.V, hv.size()));
    CK(cudaMalloc(&d.q, hq.size() * 4));
    CK(cudaMalloc(&d.pl, hpl.size() * 4));
    CK(cudaMalloc(&d.pln, T * 4));
    CK(cudaMemcpy(d.K, hk.data(), hk.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.V, hv.data(), hv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pl, hpl.data(), hpl.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pln, hpln.data(), T * 4, cudaMemcpyHostToDevice));
    return d;
}

static void free_data(Data& d) {
    CK(cudaFree(d.K));
    CK(cudaFree(d.V));
    CK(cudaFree(d.q));
    CK(cudaFree(d.pl));
    CK(cudaFree(d.pln));
}

// poisons rows' 256 data bytes (^= 0x55, every int8 value changes; the scales are untouched) in place: every row when bt is
// null, else only the rows of blocks with bt[b] >= 0 (the host copy of a block held in a card slot must never be read)
__global__ void k_poison(uint8_t* __restrict__ K, uint8_t* __restrict__ V, const int* __restrict__ bt, int nrows) {
    const size_t n = (size_t) nrows * 256;
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < n; j += (size_t) gridDim.x * blockDim.x) {
        const size_t r = j >> 8;
        if (bt && bt[r >> 2] < 0) continue;
        const size_t i = j & 255;
        K[r * 272 + i] ^= 0x55;
        V[r * 272 + i] ^= 0x55;
    }
}
// device copies of nrows rows with the poison above on the first npoison rows (tested against bt: null poisons all)
static void poisoned_copy(const __half* K, const __half* V, int nrows, int npoison, const int* dbt, __half** pK, __half** pV,
                          cudaStream_t st) {
    CK(cudaMalloc((void**) pK, (size_t) nrows * 272));
    CK(cudaMalloc((void**) pV, (size_t) nrows * 272));
    CK(cudaMemcpyAsync(*pK, K, (size_t) nrows * 272, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(*pV, V, (size_t) nrows * 272, cudaMemcpyDeviceToDevice, st));
    k_poison<<<256, 256, 0, st>>>((uint8_t*) *pK, (uint8_t*) *pV, dbt, npoison);
    CK(cudaGetLastError());
}

enum Kern { QSA, QSAP, QSA2 };

// one launch of kernel k (the engine's grid and block; int8 rows: VH=false)
template <class... A>
static void launch(Kern k, dim3 grid, cudaStream_t st, A... a) {
    if (k == QSA) pf::k_pf_qsa<false><<<grid, 256, 0, st>>>(a...);
    else if (k == QSAP) pf::k_pf_qsap<false><<<grid, 256, 0, st>>>(a...);
    else pf::k_pf_qsa2<false><<<grid, 64, 0, st>>>(a...);
    CK(cudaGetLastError());
}

static size_t ndiff(const std::vector<float>& x, const std::vector<float>& y, const char* what) {
    size_t c = 0, first = (size_t) -1;
    for (size_t i = 0; i < x.size(); ++i)
        if (std::memcmp(&x[i], &y[i], 4)) {
            if (first == (size_t) -1) first = i;
            ++c;
        }
    if (c) {
        const size_t blk = first / (8 * 258), e = first % (8 * 258);
        std::printf("    %s: first difference at part block %zu head %zu entry %zu: %.9g against %.9g\n", what, blk, e / 258, e % 258,
                    x[first], y[first]);
    }
    return c;
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, R = argc > 2 ? std::atoi(argv[2]) : 20, R0 = 36000;
    if (T < 1 || R < 1) {
        std::printf("usage: %s [T >= 1] [R >= 1]\n", argv[0]);
        return 2;
    }
    // this test is the int8 QSA2 test and drives pf_qsa's dispatch too; set the env before any static cache reads it
    setenv("Q4E_PF_QSA2", "1", 1);
    const char* no_gpu = std::getenv("Q4E_TEST_NO_GPU");
    int ndev = 0;
    if ((no_gpu && std::atoi(no_gpu) != 0) || cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf(no_gpu && std::atoi(no_gpu) != 0 ? "test_qsa2_int8: device checks skipped (Q4E_TEST_NO_GPU)\n"
                                                     : "test_qsa2_int8: no CUDA device (set Q4E_TEST_NO_GPU=1 to skip)\n");
        cudaGetLastError();
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s (sm_%d%d, %d SMs), INT8 K/V, T = %d tokens at positions %d.., QSA_SEG %d, QSA_MB %d\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount, T, R0, QSA_SEG, pf::QSA_MB);
    size_t bad = 0;
    {
        auto report = [&](const char* name, auto kern, int threads, int want, size_t max_local) {
            cudaFuncAttributes fa;
            int nb = 0;
            CK(cudaFuncGetAttributes(&fa, kern));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, threads, 0));
            std::printf("%s: %d registers, %zu bytes shared, %zu local, %d blocks an SM\n", name, fa.numRegs,
                        fa.sharedSizeBytes, fa.localSizeBytes, nb);
#ifndef Q4E_CHK
            if (fa.localSizeBytes > max_local || nb < want) {
                std::printf("  FAIL: %s: %zu local bytes (at most %zu), %d blocks an SM (at least %d)\n", name,
                            fa.localSizeBytes, max_local, nb, want);
                ++bad;
            }
#else
            (void) want, (void) max_local;
#endif
        };
        const int mb = pf::QSA_MB;
        const int want_mb = (prop.major == 6 && prop.minor == 1) ? 2 : mb;   // sm_61 expects the 2-block bound
        if (mb != want_mb) {
            std::printf("  FAIL: QSA_MB %d on sm_%d%d (expected %d: pass -DQ4E_TITAN or -DQ4E_ARCH=61 for sm_61)\n", mb,
                        prop.major, prop.minor, want_mb);
            ++bad;
        }
        report("k_pf_qsa2", pf::k_pf_qsa2<false>, 64, 4, 0);
        report("k_pf_qsap<false>", pf::k_pf_qsap<false>, 256, want_mb, want_mb == 2 ? 8 : 0);
        report("k_pf_qsa<false>", pf::k_pf_qsa<false>, 256, want_mb, want_mb == 2 ? 8 : 0);
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(7);
    const float scale = 1.f / 16.f;
    const int GMAX = 4;
    float* part;
    CK(cudaMalloc(&part, (size_t) T * GMAX * 8 * 258 * 4));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    auto get = [&](int G, int Tn, auto run) {
        CK(cudaMemsetAsync(part, 0x7f, (size_t) Tn * G * 8 * 258 * 4, st));
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> h((size_t) Tn * G * 8 * 258);
        CK(cudaMemcpy(h.data(), part, h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto timeit = [&](int Tn, auto run) {
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        for (int r = 0; r < R; ++r) {
            CK(cudaEventRecord(ea, st));
            run();
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            ts.push_back(1e3f * ms / Tn);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    auto report = [&](const char* tag, const std::vector<float>* h, const float* tt, bool timed) {
        const size_t qa = ndiff(h[QSA2], h[QSA], "k_pf_qsa2 against k_pf_qsa<false>");
        const size_t qp = ndiff(h[QSA2], h[QSAP], "k_pf_qsa2 against k_pf_qsap<false>");
        const size_t pa = ndiff(h[QSAP], h[QSA], "k_pf_qsap<false> against k_pf_qsa<false>");
        bad += pa + qa + qp;
        if (timed)
            std::printf("  %s  qsa<false> %7.2f us/tok  qsap<false> %7.2f us/tok  qsa2 %7.2f us/tok (%5.1f %% of qsap)  diffs %zu/%zu/%zu\n",
                        tag, tt[QSA], tt[QSAP], tt[QSA2], 100.f * tt[QSA2] / tt[QSAP], pa, qp, qa);
        else
            std::printf("  %s  diffs qsap-qsa %zu, qsa2-qsap %zu, qsa2-qsa %zu\n", tag, pa, qp, qa);
    };

    Data d = make_data(T, R0, rng);
    {   // warm the cards first: event times on a GPU waking from idle (139 MHz ramp) are 2-7x high
        float prev = 0.f;
        int stable = 0;
        for (int it = 0; it < 100 && stable < 2; ++it) {
            CK(cudaEventRecord(ea, st));
            for (int r = 0; r < 10; ++r) launch(QSA2, dim3(2, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part);
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            if (it > 0 && std::fabs(ms - prev) <= 0.02f * prev) ++stable;
            else stable = 0;
            prev = ms;
        }
    }
    std::printf("1. one tier (int8 rows), depth %d\n", R0);
    for (int G : {2, 1, 3, 4}) {
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
            h[k] = get(G, T, run);
            if (G == 2) tt[k] = timeit(T, run);
        }
        char tag[32];
        std::snprintf(tag, sizeof tag, "G %d", G);
        report(tag, h, tt, G == 2);
    }

    std::printf("1b. pf_qsa dispatch (Q4E_PF_QSA2=1)\n");
    {
        const int G = 2;
        if (!pf::qsa2_on() || !kv_int8()) {
            std::printf("  FAIL: qsa2_on()=%d kv_int8()=%d\n", (int) pf::qsa2_on(), (int) kv_int8());
            ++bad;
        }
        auto run_d = [&] { pf::pf_qsa(dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part, KvTier{}); };
        const std::vector<float> hd = get(G, T, run_d);
        auto run_2 = [&] { launch(QSA2, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
        const std::vector<float> h2 = get(G, T, run_2);
        const size_t dd = ndiff(hd, h2, "pf_qsa dispatch against k_pf_qsa2");
        bad += dd;
        std::printf("  G 2  dispatch against k_pf_qsa2: %zu differing floats\n", dd);
    }

    std::printf("2. two tiers through kt (int8; half the blocks in random card slots, host rows of the cached blocks poisoned)\n");
    {
        const int nb = d.NPOS / 4, cb = nb / 2;
        std::vector<int> perm(nb), bt(nb, -1);
        for (int i = 0; i < nb; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        __half *Kc, *Vc;
        int* dbt;
        CK(cudaMalloc((void**) &Kc, (size_t) cb * 4 * 272));
        CK(cudaMalloc((void**) &Vc, (size_t) cb * 4 * 272));
        CK(cudaMalloc(&dbt, nb * 4));
        for (int sl = 0; sl < cb; ++sl) {
            const int b = perm[sl];
            bt[b] = sl;
            CK(cudaMemcpy((uint8_t*) Kc + (size_t) sl * 4 * 272, (const uint8_t*) d.K + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy((uint8_t*) Vc + (size_t) sl * 4 * 272, (const uint8_t*) d.V + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
        }
        CK(cudaMemcpy(dbt, bt.data(), nb * 4, cudaMemcpyHostToDevice));
        // the host rows of the cached blocks are poisoned: a kernel reading them instead of the card slot differs
        __half *Kp, *Vp;
        poisoned_copy(d.K, d.V, d.NPOS, 4 * nb, dbt, &Kp, &Vp, st);
        KvTier kt;
        kt.Kh = Kp, kt.Vh = Vp, kt.bt = dbt, kt.cb = cb;
        const int G = 2;
        std::vector<float> one;
        {
            auto run = [&] { launch(QSA, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
            one = get(G, T, run);
        }
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, Kc, Vc, d.pl, d.pln, QSA_PL, scale, part, kt); };
            h[k] = get(G, T, run);
            tt[k] = timeit(T, run);
        }
        const size_t n1 = ndiff(h[QSA], one, "k_pf_qsa<false> two tiers against one launch");
        bad += n1;
        std::printf("  (two tiers against one launch over the card's rows: %zu differing floats)\n", n1);
        report("G 2", h, tt, true);
        CK(cudaFree(Kc));
        CK(cudaFree(Vc));
        CK(cudaFree(dbt));
        CK(cudaFree(Kp));
        CK(cudaFree(Vp));
    }
    free_data(d);

    std::printf("3. staged segments, depth %d (whole and gathered smap; the K / V args are poisoned)\n", QSA_SEG + 4500);
    {
        const int T3 = std::min(T, 256), R3 = QSA_SEG + 4500;
        Data e = make_data(T3, R3, rng);
        const int nseg = (e.NPOS + QSA_SEG - 1) / QSA_SEG, G = 2;
        __half *Ks, *Vs, *Kp, *Vp;
        CK(cudaMalloc((void**) &Ks, (size_t) QSA_SEG * 272));
        CK(cudaMalloc((void**) &Vs, (size_t) QSA_SEG * 272));
        poisoned_copy(e.K, e.V, e.NPOS, e.NPOS, nullptr, &Kp, &Vp, st);
        unsigned* need;
        int *map, *list, *cnt;
        CK(cudaMalloc(&need, (size_t) nseg * (QSA_SEG / 128) * 4));
        CK(cudaMalloc(&map, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&list, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&cnt, 4));
        CK(cudaMemset(need, 0, (size_t) nseg * (QSA_SEG / 128) * 4));
        pf::k_pf_cover<<<T3, 256>>>(e.pl, e.pln, QSA_PL, need);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<float> one;
        {
            auto run = [&] { launch(QSA, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part); };
            one = get(G, T3, run);
        }
        for (int ga = 0; ga < 2; ++ga) {
            std::vector<float> h[3];
            for (Kern k : {QSA, QSAP, QSA2}) {
                auto run = [&] {
                    for (int s = 0; s < nseg; ++s) {
                        const int r0 = s * QSA_SEG, r1 = std::min(e.NPOS, (s + 1) * QSA_SEG);
                        if (ga) {
                            pf::k_seg_list<<<1, QSA_SEG / 64, 0, st>>>(need, s, map, list, cnt);
                            pf::k_seg_gather<<<64, 256, 0, st>>>(e.K, e.V, list, cnt, Ks, Vs);
                        } else {
                            CK(cudaMemcpyAsync(Ks, (const uint8_t*) e.K + (size_t) r0 * 272, (size_t) (r1 - r0) * 272,
                                               cudaMemcpyDeviceToDevice, st));
                            CK(cudaMemcpyAsync(Vs, (const uint8_t*) e.V + (size_t) r0 * 272, (size_t) (r1 - r0) * 272,
                                               cudaMemcpyDeviceToDevice, st));
                        }
                        if (k == QSA2) {   // the 14-argument staged / gathered pf_qsa path the engine uses
                            pf::pf_qsa(dim3(G, T3), st, e.q, Kp, Vp, e.pl, e.pln, QSA_PL, scale, part, KvTier{}, s, s + 1, Ks, Vs,
                                       ga ? map : nullptr);
                            CK(cudaGetLastError());
                        } else
                            launch(k, dim3(G, T3), st, e.q, Kp, Vp, e.pl, e.pln, QSA_PL, scale, part, KvTier{}, s, s + 1, Ks, Vs,
                                   ga ? map : nullptr);
                    }
                };
                h[k] = get(G, T3, run);
            }
            const size_t n1 = ndiff(h[QSA], one, ga ? "k_pf_qsa<false> gathered against one launch" : "k_pf_qsa<false> staged against one launch");
            bad += n1;
            std::printf("  (%s: k_pf_qsa<false> against one launch over the card's rows: %zu differing floats)\n",
                        ga ? "gathered" : "whole segments", n1);
            report(ga ? "gathered (smap), G 2" : "whole segments, G 2", h, nullptr, false);
        }
        CK(cudaFree(Ks));
        CK(cudaFree(Vs));
        CK(cudaFree(Kp));
        CK(cudaFree(Vp));
        CK(cudaFree(need));
        CK(cudaFree(map));
        CK(cudaFree(list));
        CK(cudaFree(cnt));
        free_data(e);
    }

    std::printf("4. RD_MISS k_pf_qsa2<true> with k_pf_cover4 / k_pf_miss, depth %d (card slots + missing blocks gathered)\n", QSA_SEG + 4500);
    {
        const int T4 = std::min(T, 256), R4 = QSA_SEG + 4500, G = 2;
        Data e = make_data(T4, R4, rng);
        const int nseg = (e.NPOS + QSA_SEG - 1) / QSA_SEG, SB = QSA_SEG / 4;
        const int nbtot = (e.NPOS + 3) / 4, nb = e.NPOS / 4, cb = nb / 2;
        std::vector<int> perm(nb), bt(nbtot, -1);
        for (int i = 0; i < nb; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        __half *Kc, *Vc;
        CK(cudaMalloc((void**) &Kc, (size_t) cb * 4 * 272));
        CK(cudaMalloc((void**) &Vc, (size_t) cb * 4 * 272));
        for (int sl = 0; sl < cb; ++sl) {
            const int b = perm[sl];
            bt[b] = sl;
            CK(cudaMemcpy((uint8_t*) Kc + (size_t) sl * 4 * 272, (const uint8_t*) e.K + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy((uint8_t*) Vc + (size_t) sl * 4 * 272, (const uint8_t*) e.V + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
        }
        int* dbt;
        CK(cudaMalloc(&dbt, (size_t) nbtot * 4));
        CK(cudaMemcpy(dbt, bt.data(), (size_t) nbtot * 4, cudaMemcpyHostToDevice));
        __half *Ks, *Vs;
        CK(cudaMalloc((void**) &Ks, (size_t) QSA_SEG * 272));
        CK(cudaMalloc((void**) &Vs, (size_t) QSA_SEG * 272));
        unsigned* need;
        int *drt, *dlist, *dcnt;
        CK(cudaMalloc(&need, (size_t) nseg * (SB / 32) * 4));
        CK(cudaMalloc(&drt, (size_t) nbtot * 4));
        CK(cudaMalloc(&dlist, (size_t) SB * 4));
        CK(cudaMalloc(&dcnt, 4));
        CK(cudaMemset(need, 0, (size_t) nseg * (SB / 32) * 4));
        pf::k_pf_cover4<<<T4, 256>>>(e.pl, e.pln, QSA_PL, need);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<float> one;
        {
            auto run = [&] { launch(QSA, dim3(G, T4), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part); };
            one = get(G, T4, run);
        }
        std::vector<float> hrt;
        {
            auto run = [&] {
                for (int s = 0; s < nseg; ++s) {
                    // the engine's table for segment s (k_pf_miss): slot for a block the card holds, else -1 - its place in the list
                    const int blocks = std::min(SB, nbtot - s * SB);
                    pf::k_pf_miss<<<1, 1024, 0, st>>>(need + s * (SB / 32), blocks, dbt + s * SB, drt + s * SB, dlist, dcnt);
                    // unused staging rows are poison (0x55: scale 85.3, int8 85), so a wrong staging row read differs
                    CK(cudaMemsetAsync(Ks, 0x55, (size_t) QSA_SEG * 272, st));
                    CK(cudaMemsetAsync(Vs, 0x55, (size_t) QSA_SEG * 272, st));
                    const size_t off_hs = (size_t) s * QSA_SEG * kv_row_hs();
                    pf::k_seg_gather<<<64, 256, 0, st>>>(e.K + off_hs, e.V + off_hs, dlist, dcnt, Ks, Vs);
                    CK(cudaGetLastError());
                    KvTier rk;
                    rk.Kh = Ks, rk.Vh = Vs, rk.bt = drt;
                    pf::k_pf_qsa2<true><<<dim3(G, T4), 64, 0, st>>>(e.q, Kc, Vc, e.pl, e.pln, QSA_PL, scale, part, rk, s, s + 1);
                    CK(cudaGetLastError());
                }
            };
            hrt = get(G, T4, run);
        }
        const size_t nrt = ndiff(hrt, one, "k_pf_qsa2<true> (RD_MISS) against one launch");
        bad += nrt;
        std::printf("  RT table, G 2: %zu differing floats (%d tokens, %d segments, %d blocks cached)\n", nrt, T4, nseg, cb);
        CK(cudaFree(Kc));
        CK(cudaFree(Vc));
        CK(cudaFree(Ks));
        CK(cudaFree(Vs));
        CK(cudaFree(need));
        CK(cudaFree(drt));
        CK(cudaFree(dlist));
        CK(cudaFree(dcnt));
        CK(cudaFree(dbt));
        free_data(e);
    }

    CK(cudaEventDestroy(ea));
    CK(cudaEventDestroy(eb));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(part));
    if (bad) std::printf("FAILED: %zu differing floats\n", bad);
    else std::printf("all parts the same bits\n");
    return bad ? 1 : 0;
}
