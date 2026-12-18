#include "kernel_benchmark.cuh"

#include <cstdint>
#include "gdn_under_test.cuh"

namespace {

std::vector<float> input(size_t count, uint32_t seed) {
    std::vector<float> values(count);
    for (float& value : values) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        value = (int(seed % 4097) - 2048) * 0x1p-15f;
    }
    return values;
}

std::string shape(int keys, int values) {
    return std::to_string(keys) + "-key-heads/" + std::to_string(values) + "-value-heads";
}

#if GDN_SPLIT
void run(CudaTimings& timer, int keys, int values, int rows, int repeats, int launches) {
    constexpr int width = baseline::HS;
    static_assert(width == candidate::HS);
    const int channels = (2 * keys + values) * width;
    DeviceBuffer<float> conv(input(rows * channels, 53)), gates(std::vector<float>(rows * values, -0.1f)),
        beta(std::vector<float>(rows * values, 0.41f));
    const auto initial = input(values * width * width, 37);
    DeviceBuffer<float> a(initial), b(initial), original(rows * values * width), updated(rows * values * width);
    const std::string name = std::to_string(rows) + "-rows/" + shape(keys, values);
    compare_stateful(timer, name, repeats, launches, original, updated, a, b, initial,
        [&](cudaStream_t s) {
            baseline::k_gdn_step<<<values, width * 4, 0, s>>>(
                a.data(), conv.data(), gates.data(), beta.data(), original.data(), keys, values, channels, rows);
        },
        [&](cudaStream_t s) {
            candidate::k_gdn_step<<<values, width * 4, 0, s>>>(
                b.data(), conv.data(), gates.data(), beta.data(), updated.data(), keys, values, channels, rows);
        });
}
#else
template <bool Silu>
void run(CudaTimings& timer, int keys, int values, int repeats, int launches) {
    constexpr int width = baseline::S, groups = baseline::RG;
    static_assert(width == candidate::S && groups == candidate::RG);
    const int count = values * width;
    const dim3 block(width, groups);
    DeviceBuffer<float> q(input(keys * width, 17)), k(input(keys * width, 19)), v(input(count, 23)),
        gates(std::vector<float>(values, -0.1f)), beta(std::vector<float>(values, 0.41f)),
        z(input(count, 53)), gamma(std::vector<float>(width, 1.0f));
    const auto initial = input(values * width * width, 37);
    DeviceBuffer<float> a(initial), b(initial), original(count), updated(count);
    const std::string name = std::string(Silu ? "silu/" : "sigmoid/") + shape(keys, values);
    compare_stateful(timer, name, repeats, launches, original, updated, a, b, initial,
        [&](cudaStream_t s) {
            baseline::gdn_step_norm_kernel<Silu><<<values, block, 0, s>>>(
                a.data(), q.data(), k.data(), v.data(), gates.data(), beta.data(), z.data(), gamma.data(),
                1e-6f, original.data(), keys, values);
        },
        [&](cudaStream_t s) {
            candidate::gdn_step_norm_kernel<Silu><<<values, block, 0, s>>>(
                b.data(), q.data(), k.data(), v.data(), gates.data(), beta.data(), z.data(), gamma.data(),
                1e-6f, updated.data(), keys, values);
        });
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
    for (int values : {4, 24, 48}) {
        const int keys = values == 4 ? 2 : values == 24 ? 8 : 16;
#if GDN_SPLIT
        for (int rows : {1, 4, 16})
            run(timer, keys, values, rows, repeats, launches);
#else
        run<false>(timer, keys, values, repeats, launches);
        run<true>(timer, keys, values, repeats, launches);
#endif
    }
}
