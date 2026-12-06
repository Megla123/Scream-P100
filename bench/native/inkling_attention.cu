#include "kernel_benchmark.cuh"

#include <cstdint>
#include "attention_under_test.cuh"

namespace {

class Input {
public:
    float value() { return (int(bits() % 4097) - 2048) * 0.0078125f; }
    float mass(int split) {
        // Keep at least one active split in each head, even in the one-split case.
        return split == 0 || bits() % 5 != 0 ? (1 + bits() % 128) * 0.015625f : 0.0f;
    }

private:
    uint32_t bits() {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return state_;
    }
    uint32_t state_ = 0xe32b1f12u;
};

std::string case_name(int rows, int splits, const char* mode, int enabled) {
    return std::to_string(rows) + "-rows/" + std::to_string(splits) + "-splits/" + mode +
           "=" + std::to_string(enabled);
}

void run(CudaTimings& clock, int rows, int splits, int repeats, int launches) {
    Input input;
#if MEGLA_ATTENTION
    constexpr int heads = baseline::NH_C, width = baseline::HD;
    static_assert(candidate::NH_C == heads && candidate::HD == width);
    const size_t count = size_t(rows) * heads * width;
    std::vector<float> partials(size_t(rows) * heads * splits * (width + 2)), gates(count);
    for (size_t offset = 0; offset < partials.size(); offset += width + 2) {
        partials[offset] = input.value();
        partials[offset + 1] = input.mass((offset / (width + 2)) % splits);
        for (int d = 0; d < width; ++d) partials[offset + 2 + d] = input.value();
    }
    for (float& value : gates) value = input.value();
    DeviceBuffer<float> p(partials), g(gates), original(count), updated(count);
    const dim3 grid(heads, rows);
    for (int rotate : {0, 1}) {
        compare_with_shared_output(clock, case_name(rows, splits, "rotate", rotate), repeats, launches, original, updated,
            [&](cudaStream_t stream, float* out) {
                baseline::k_attn_comb<<<grid, width, 0, stream>>>(p.data(), splits, g.data(), out, rotate);
            },
            [&](cudaStream_t stream, float* out) {
                candidate::k_attn_comb<<<grid, width, 0, stream>>>(p.data(), splits, g.data(), out, rotate);
            });
    }
#else
    constexpr int heads = baseline::kInkHeads, width = baseline::kInkHeadDim;
    static_assert(candidate::kInkHeads == heads && candidate::kInkHeadDim == width);
    const size_t count = size_t(rows) * heads * width;
    const size_t parts = size_t(rows) * heads * splits;
    std::vector<float> maxima(parts), masses(parts), values(parts * width), gates(count);
    for (size_t i = 0; i < parts; ++i) {
        maxima[i] = input.value();
        masses[i] = input.mass(i % splits);
    }
    for (float& value : values) value = input.value();
    for (float& value : gates) value = input.value();
    DeviceBuffer<float> m(maxima), l(masses), v(values), g(gates), original(count), updated(count);
    const dim3 grid(heads, rows);
    for (int gate : {0, 1}) {
        const float* gate_ptr = gate ? g.data() : nullptr;
        compare_with_shared_output(clock, case_name(rows, splits, "gate", gate), repeats, launches, original, updated,
            [&](cudaStream_t stream, float* out) {
                baseline::k_ink_flash_gqa_merge<<<grid, width, 0, stream>>>(
                    m.data(), l.data(), v.data(), gate_ptr, out, rows, splits);
            },
            [&](cudaStream_t stream, float* out) {
                candidate::k_ink_flash_gqa_merge<<<grid, width, 0, stream>>>(
                    m.data(), l.data(), v.data(), gate_ptr, out, rows, splits);
            });
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const int repeats = std::atoi(argv[1]), launches = std::atoi(argv[2]);
    if (repeats <= 0 || launches <= 0) return 1;
    cudaDeviceProp gpu;
    cuda_check(cudaGetDeviceProperties(&gpu, 0));
    if (100 * gpu.major + 10 * gpu.minor != BENCHMARK_ARCH) {
        std::fprintf(stderr, "Expected sm_%d, got %s (sm_%d%d)\n", BENCHMARK_ARCH / 10, gpu.name, gpu.major, gpu.minor);
        return 1;
    }
    CudaTimings clock;
#if MEGLA_ATTENTION
    for (int rows : {1, 4, 16})
        for (int splits : {1, 8, 17, 32, 67, 1025})
            run(clock, rows, splits, repeats, launches);
#else
    for (int rows : {1, 4, 8})
        for (int splits : {8, 16, 19, 32})
            run(clock, rows, splits, repeats, launches);
#endif
}
