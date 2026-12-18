#include "kernel_benchmark.cuh"

#include <cfloat>
#include <cstdint>
#include "routing_under_test.cuh"

namespace {

std::vector<float> input(int count, int shape, float scale) {
    std::vector<float> out(count);
    uint32_t random = 0x3f20bc73;
    for (int i = 0; i < count; ++i) {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        if (shape == 1) out[i] = ((i / 32 + (i % 32) / 3) % 9 - 4) * scale;
        if (shape == 2) out[i] = (int(random % 4001u) - 2000) * scale / 500.0f;
    }
    return out;
}

std::string label(const char* kernel, int rows, int shape) {
    constexpr const char* inputs[]{"ties", "clusters", "distributed"};
    return std::string(kernel) + "/" + std::to_string(rows) + "-rows/" + inputs[shape];
}

struct Output {
    DeviceBuffer<int> ids;
    DeviceBuffer<float> weights;

    explicit Output(int count) : ids(count), weights(count) {
        cuda_check(cudaMemset(ids.data(), 0xff, ids.bytes()));
        cuda_check(cudaMemset(weights.data(), 0xff, weights.bytes()));
    }

    void compare(const std::string& name, const Output& actual) const {
        require_equal(name, ids, actual.ids);
        require_equal(name, weights, actual.weights);
        for (int id : ids.read()) {
            if (id < 0) {
                std::fprintf(stderr, "%s: router did not write every expert ID\n", name.c_str());
                std::exit(2);
            }
        }
    }
};

template <class Baseline, class Candidate>
void route_case(CudaTimings& timer, const std::string& name, int repeats, int launches,
                const Output& original, const Output& updated, Baseline before, Candidate after) {
    cuda_check(cudaDeviceSynchronize());
    compare_case(timer, name, repeats, launches, before, after);
    original.compare(name, updated);
}

template <class Baseline, class Candidate>
void route_shared_output(CudaTimings& timer, const std::string& name, int repeats, int launches,
                         int count, Baseline before, Candidate after) {
    Output original(count), updated(count);
    before(nullptr, original);
    after(nullptr, updated);
    cuda_check(cudaDeviceSynchronize());
    original.compare(name, updated);
    compare_case(timer, name, repeats, launches,
        [&](cudaStream_t stream) { before(stream, original); },
        [&](cudaStream_t stream) { after(stream, original); });
}

#if ROUTER == 1
void run(CudaTimings& timer, int rows, int shape, int repeats, int launches) {
    constexpr int experts = baseline::NE, picks = baseline::TOPK, width = baseline::N;
    static_assert(experts == candidate::NE && picks == candidate::TOPK && width == candidate::N);
    static_assert(sizeof(baseline::EJob) == sizeof(candidate::EJob));
    DeviceBuffer<float> logits(input(rows * experts, shape, 8.0f)), bias(input(experts, shape, 0.03125f));
    const float* b = shape == 1 ? nullptr : bias.data();
    Output before(rows * picks), after(rows * picks);
    auto name = label("bitonic", rows, shape);
    route_case(timer, name, repeats, launches, before, after,
        [&](cudaStream_t s) {
            baseline::k_route<<<rows, experts, 0, s>>>(logits.data(), b, 8, before.ids.data(), before.weights.data());
        },
        [&](cudaStream_t s) {
            candidate::k_route<<<rows, experts, 0, s>>>(logits.data(), b, 8, after.ids.data(), after.weights.data());
        });

    Output jobs_before(rows * picks), jobs_after(rows * picks);
    DeviceBuffer<baseline::EJob> original_jobs(rows * picks);
    DeviceBuffer<candidate::EJob> updated_jobs(rows * picks);
    auto compare_jobs = [&](const std::string& test) {
        const auto expected = original_jobs.read();
        const auto actual = updated_jobs.read();
        if (std::memcmp(expected.data(), actual.data(), original_jobs.bytes())) {
            std::fprintf(stderr, "%s: expert jobs differ\n", test.c_str());
            std::exit(2);
        }
    };
    name = label("bitonic-jobs", rows, shape);
    route_case(timer, name, repeats, launches, jobs_before, jobs_after,
        [&](cudaStream_t s) {
            baseline::k_route_jobs<<<rows, experts, 0, s>>>(logits.data(), b, 8, jobs_before.ids.data(),
                jobs_before.weights.data(), original_jobs.data());
        },
        [&](cudaStream_t s) {
            candidate::k_route_jobs<<<rows, experts, 0, s>>>(logits.data(), b, 8, jobs_after.ids.data(),
                jobs_after.weights.data(), updated_jobs.data());
        });
    compare_jobs(name);

    DeviceBuffer<float> matrix(input(experts * width, shape, 0.0625f)), hidden(input(rows * width, shape, 0.125f));
    DeviceBuffer<float> original_logits(rows * experts), updated_logits(rows * experts);
    Output fused_before(rows * picks), fused_after(rows * picks);
    name = label("fused-router", rows, shape);
    route_case(timer, name, repeats, launches, fused_before, fused_after,
        [&](cudaStream_t s) {
            baseline::k_route2<<<experts, 256, 0, s>>>(matrix.data(), hidden.data(), original_logits.data(), rows,
                b, 8, fused_before.ids.data(), fused_before.weights.data(), original_jobs.data());
        },
        [&](cudaStream_t s) {
            candidate::k_route2<<<experts, 256, 0, s>>>(matrix.data(), hidden.data(), updated_logits.data(), rows,
                b, 8, fused_after.ids.data(), fused_after.weights.data(), updated_jobs.data());
        });
    compare_jobs(name);
    require_equal(name, original_logits, updated_logits);
}
#elif ROUTER == 2
void run(CudaTimings& timer, int rows, int shape, int repeats, int launches) {
    constexpr int experts = baseline::kInkExperts, picks = baseline::kInkTopK;
    static_assert(experts == candidate::kInkExperts && picks == candidate::kInkTopK);
    DeviceBuffer<float> logits(input(rows * experts, shape, 16.0f)), bias(input(experts, shape, 0.0625f));
    Output before(rows * picks), after(rows * picks);
    route_case(timer, label("warp-inkling", rows, shape), repeats, launches, before, after,
        [&](cudaStream_t s) {
            baseline::k_ink_router_select_topk8<<<rows, 32, 0, s>>>(
                logits.data(), bias.data(), before.ids.data(), before.weights.data(), 8, rows);
        },
        [&](cudaStream_t s) {
            candidate::k_ink_router_select_topk8<<<rows, 32, 0, s>>>(
                logits.data(), bias.data(), after.ids.data(), after.weights.data(), 8, rows);
        });
}
#elif ROUTER == 3
void run(CudaTimings& timer, int rows, int shape, int repeats, int launches) {
    auto scores = input(rows * 512, shape, 20.0f);
    if (shape == 2)
        for (size_t i = 0; i < scores.size(); i += 7) scores[i] = -INFINITY;
    DeviceBuffer<float> logits(scores), smaller(input(rows * 256, shape, 20.0f));
    const dim3 block(32, 8);
    const int blocks = (rows + 7) / 8;
    // The public single-row entry point launches one block per call.
    route_shared_output(timer, label("512-single", rows, shape), repeats, launches, rows * 10,
        [&](cudaStream_t s, const Output& output) {
            for (int row = 0; row < rows; ++row)
                baseline::route<<<1, block, 0, s>>>(
                    logits.data() + row * 512, output.ids.data() + row * 10, output.weights.data() + row * 10);
        },
        [&](cudaStream_t s, const Output& output) {
            for (int row = 0; row < rows; ++row)
                candidate::route<<<1, block, 0, s>>>(
                    logits.data() + row * 512, output.ids.data() + row * 10, output.weights.data() + row * 10);
        });
    route_shared_output(timer, label("512-multi", rows, shape), repeats, launches, rows * 10,
        [&](cudaStream_t s, const Output& output) {
            baseline::route_multi<<<blocks, block, 0, s>>>(logits.data(), output.ids.data(), output.weights.data(), rows);
        },
        [&](cudaStream_t s, const Output& output) {
            candidate::route_multi<<<blocks, block, 0, s>>>(logits.data(), output.ids.data(), output.weights.data(), rows);
        });
    route_shared_output(timer, label("256-multi", rows, shape), repeats, launches, rows * 8,
        [&](cudaStream_t s, const Output& output) {
            baseline::route_topk<256, 8><<<blocks, block, 0, s>>>(
                smaller.data(), output.ids.data(), output.weights.data(), rows);
        },
        [&](cudaStream_t s, const Output& output) {
            candidate::route_topk<256, 8><<<blocks, block, 0, s>>>(
                smaller.data(), output.ids.data(), output.weights.data(), rows);
        });
}
#else
template <bool IsBaseline>
__global__ void flash_select(const float* logits, int* result) {
    constexpr int capacity = baseline::RRF_CAP, experts = baseline::NEXP, picks = 10;
    static_assert(capacity == candidate::RRF_CAP && experts == candidate::NEXP);
    __shared__ float candidate_scores[capacity];
    __shared__ int candidate_ids[capacity], selected[picks];
    const int lane = threadIdx.x;
    float scores[experts / 32];
    for (int i = 0; i < experts / 32; ++i) scores[i] = logits[blockIdx.x * experts + i * 32 + lane];
    const bool selected_fast = IsBaseline
        ? baseline::rr_topk_fast(scores, 0, picks, lane, candidate_scores, candidate_ids, selected)
        : candidate::rr_topk_fast(scores, 0, picks, lane, candidate_scores, candidate_ids, selected);
    if (lane < picks) result[blockIdx.x * picks + lane] = selected_fast ? selected[lane] : -1;
}

template <bool IsBaseline>
__global__ void flash_fallback(const float* logits, const int* slots, float prior, int* ids, float* weights) {
    constexpr int experts = baseline::NEXP, picks = baseline::TOPK;
    static_assert(experts == candidate::NEXP && picks == candidate::TOPK);
    __shared__ int jobs[picks];
    const int lane = threadIdx.x;
    float scores[experts / 32];
    for (int i = 0; i < experts / 32; ++i) scores[i] = logits[blockIdx.x * experts + i * 32 + lane];
    auto* selected = ids + blockIdx.x * picks;
    auto* mass = weights + blockIdx.x * picks;
    if constexpr (IsBaseline) baseline::rr_fallback_pick(scores, prior, slots, lane, selected, jobs, mass);
    else candidate::rr_fallback_pick(scores, prior, slots, lane, selected, jobs, mass);
}

void run(CudaTimings& timer, int rows, int shape, int repeats, int launches) {
    constexpr int picks = baseline::TOPK;
    DeviceBuffer<float> logits(input(rows * baseline::NEXP, shape, 12.0f));
    DeviceBuffer<int> before(rows * picks), after(rows * picks);
    cuda_check(cudaMemset(before.data(), 0x7f, before.bytes()));
    cuda_check(cudaMemset(after.data(), 0x7f, after.bytes()));
    cuda_check(cudaDeviceSynchronize());
    const auto name = label("flash-fast-picker", rows, shape);
    compare_case(timer, name, repeats, launches,
        [&](cudaStream_t s) { flash_select<true><<<rows, 32, 0, s>>>(logits.data(), before.data()); },
        [&](cudaStream_t s) { flash_select<false><<<rows, 32, 0, s>>>(logits.data(), after.data()); });
    require_equal(name, before, after);
    for (int id : after.read())
        if (id < -1 || id >= baseline::NEXP) std::exit(2);

    std::vector<int> resident(baseline::NEXP, -1);
    for (int id = 0; id < baseline::NEXP; id += 3) resident[id] = id / 3;
    DeviceBuffer<int> slots(resident);
    for (float prior : {0.0f, 0.25f}) {
        const auto fallback_name = label(prior > 0 ? "flash-fallback-prior" : "flash-fallback", rows, shape);
        route_shared_output(timer, fallback_name, repeats, launches, rows * picks,
            [&](cudaStream_t stream, const Output& output) {
                flash_fallback<true><<<rows, 32, 0, stream>>>(
                    logits.data(), slots.data(), prior, output.ids.data(), output.weights.data());
            },
            [&](cudaStream_t stream, const Output& output) {
                flash_fallback<false><<<rows, 32, 0, stream>>>(
                    logits.data(), slots.data(), prior, output.ids.data(), output.weights.data());
            });
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const int repeats = std::atoi(argv[1]), launches = std::atoi(argv[2]);
    if (repeats <= 0 || launches <= 0) return 1;
    cudaDeviceProp gpu;
    cuda_check(cudaGetDeviceProperties(&gpu, 0));
    if (100 * gpu.major + 10 * gpu.minor != BENCHMARK_ARCH) return 1;
    CudaTimings timer;
#if ROUTER == 2
    for (int rows : {1, 4, 33, 128})
#elif ROUTER == 3
    for (int rows : {1, 8, 17, 71})
#else
    for (int rows : {1, 4, 16})
#endif
        for (int shape : {0, 1, 2})
            run(timer, rows, shape, repeats, launches);
}
