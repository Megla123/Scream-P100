#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "kernel_benchmark.cuh"

namespace {

constexpr int indexer_heads = 4;
constexpr int indexer_dim = 128;
constexpr int tile = 32;
constexpr int threads = tile * indexer_heads;
constexpr int step_fields = 4;
constexpr int step_block_count = 2;
constexpr unsigned shared_memory(int queries) {
    return (tile * (indexer_dim + 4) + queries * indexer_heads * (indexer_dim + tile)) * sizeof(float);
}

void driver_check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* description = nullptr;
        cuGetErrorString(status, &description);
        throw std::runtime_error(description ? description : "CUDA driver call failed");
    }
}

class Scorer {
public:
    Scorer(const char* binary, const char* symbol, int queries) : shared_bytes_(shared_memory(queries)) {
        driver_check(cuModuleLoad(&module_, binary));
        driver_check(cuModuleGetFunction(&kernel_, module_, symbol));
        driver_check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy_, kernel_, threads, shared_bytes_));
    }

    Scorer(const Scorer&) = delete;
    ~Scorer() { cuModuleUnload(module_); }

    int occupancy() const { return occupancy_; }

    void launch(cudaStream_t stream, float* keys, float* query, int32_t* steps, int64_t capacity,
                float* output, int multiprocessors) const {
        void* parameters[] = {&keys, &query, &steps, &capacity, &output};
        int64_t grid = std::min<int64_t>((capacity + tile - 1) / tile, multiprocessors * occupancy_);
        driver_check(cuLaunchKernel(kernel_, grid, 1, 1, threads, 1, 1, shared_bytes_, stream, parameters, nullptr));
    }

private:
    CUmodule module_;
    CUfunction kernel_;
    int occupancy_;
    unsigned shared_bytes_;
};

void run_case(int capacity, int queries, const DeviceBuffer<float>& keys, const DeviceBuffer<float>& query, const Scorer& baseline,
              const Scorer& candidate, int multiprocessors, CudaTimings& clock, int repeats, int launches) {
    std::vector<int32_t> steps(queries * step_fields);
    for (int i = 0; i < queries; ++i) steps[i * step_fields + step_block_count] = capacity - i;
    const DeviceBuffer<int32_t> device_steps(steps);
    const size_t output_count = static_cast<size_t>(queries) * capacity;
    const std::vector<float> sentinel(output_count, -1.0f);
    const DeviceBuffer<float> first(sentinel), second(sentinel);
    const auto original = [&](cudaStream_t stream, float* output) {
        baseline.launch(stream, keys.data(), query.data(), device_steps.data(), capacity, output, multiprocessors);
    };
    const auto updated = [&](cudaStream_t stream, float* output) {
        candidate.launch(stream, keys.data(), query.data(), device_steps.data(), capacity, output, multiprocessors);
    };

    original(nullptr, first.data());
    updated(nullptr, second.data());
    cuda_check(cudaDeviceSynchronize());
    const std::string name = "decode-long/q" + std::to_string(queries) + "/blocks-" + std::to_string(capacity);
    require_equal(name, first, second);
    const auto values = first.read();
    for (int i = 0; i < queries; ++i) {
        const auto start = values.begin() + i * capacity;
        const auto tail = start + steps[i * step_fields + step_block_count];
        if (!std::all_of(start, tail, [](float value) { return value >= 0; }) ||
            !std::all_of(tail, start + capacity, [](float value) { return value == -1; }))
            throw std::runtime_error("Incorrect written-region boundary for " + name);
    }

    compare_case(clock, name, repeats, launches,
        [&](cudaStream_t stream) { original(stream, first.data()); },
        [&](cudaStream_t stream) { updated(stream, first.data()); });
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "Usage: %s ORIGINAL_CUBIN ORIGINAL_SYMBOL CANDIDATE_CUBIN CANDIDATE_SYMBOL REPEATS LAUNCHES QUERIES\n", argv[0]);
        return 1;
    }
    try {
        const int repeats = std::stoi(argv[5]);
        const int launches = std::stoi(argv[6]);
        const int queries = std::stoi(argv[7]);
        if (queries != 5 && queries != 8) throw std::invalid_argument("Expected five or eight queries");
        cuda_check(cudaSetDevice(0));
        cuda_check(cudaFree(nullptr));
        int multiprocessors;
        cuda_check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0));
        const Scorer baseline(argv[1], argv[2], queries), candidate(argv[3], argv[4], queries);
        std::fprintf(stderr, "SMs=%d original_ctas_per_sm=%d candidate_ctas_per_sm=%d shared_bytes=%u\n",
                     multiprocessors, baseline.occupancy(), candidate.occupancy(), shared_memory(queries));
        const std::vector<int> capacities{31, 32, 33, 2048, 8192, 32768, 75000, 131072};
        std::mt19937 rng(0x7809a);
        const auto fill = [&](float& value) {
            value = static_cast<float>(static_cast<int>(rng() & 65535u) - 32768) / 4096.0f;
        };
        std::vector<float> host_keys(static_cast<size_t>(capacities.back()) * indexer_dim);
        std::vector<float> host_queries(queries * indexer_heads * indexer_dim);
        std::for_each(host_keys.begin(), host_keys.end(), fill);
        std::for_each(host_queries.begin(), host_queries.end(), fill);
        const DeviceBuffer<float> keys(host_keys), query(host_queries);
        CudaTimings clock;
        for (int capacity : capacities) {
            run_case(capacity, queries, keys, query, baseline, candidate, multiprocessors, clock, repeats, launches);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
