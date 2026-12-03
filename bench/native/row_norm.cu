#include "kernel_benchmark.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include "rms_under_test.cuh"

namespace {

std::vector<float> input(size_t count, unsigned seed) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        values[i] = (int(seed % 4097) - 2048) / 1024.0f;
    }
    return values;
}

std::string shape(int rows, int width) {
    return std::to_string(rows) + "-rows/" + std::to_string(width) + "-width";
}

#if NORM == 1
void run_megla(CudaTimings& timer, int rows, int width, int repeats, int launches, bool contiguous) {
    const int stride = width + (contiguous ? 0 : 7);
    const auto values = input(rows * stride, 17);
    DeviceBuffer<float> x(values), w(input(width, 51));
    DeviceBuffer<float> original(rows * width), updated(rows * width);
    for (bool weighted : {false, true}) {
        const float* weight = weighted ? w.data() : nullptr;
        const std::string name = std::string(contiguous ? "contiguous/" : "") +
                                 (weighted ? "weighted/" : "unweighted/") + shape(rows, width);
        compare_with_shared_output(timer, name, repeats, launches, original, updated,
            [&](cudaStream_t s, float* out) {
                baseline::k_rms<<<rows, 256, 0, s>>>(x.data(), stride, weight, out, width, width, 1e-6f);
            },
            [&](cudaStream_t s, float* out) {
                candidate::k_rms<<<rows, 256, 0, s>>>(x.data(), stride, weight, out, width, width, 1e-6f);
            });
        if (contiguous) {
            DeviceBuffer<float> in_place_before(values), in_place_after(values);
            baseline::k_rms<<<rows, 256>>>(in_place_before.data(), width, weight, in_place_before.data(), width, width, 1e-6f);
            candidate::k_rms<<<rows, 256>>>(in_place_after.data(), width, weight, in_place_after.data(), width, width, 1e-6f);
            cuda_check(cudaDeviceSynchronize());
            require_equal(name + "/in-place", original, in_place_before);
            require_equal(name + "/in-place", original, in_place_after);
        }
    }
}

void run(CudaTimings& timer, int rows, int width, int repeats, int launches) {
    static_assert(baseline::N == candidate::N);
    run_megla(timer, rows, width, repeats, launches, false);
    if (width == baseline::N) run_megla(timer, rows, width, repeats, launches, true);
}
#elif NORM == 2
void run(CudaTimings& timer, int rows, int width, int repeats, int launches) {
    constexpr int streams = 4;
    DeviceBuffer<float> x(input(rows * width * streams, 17)), w(input(width * streams, 51));
    DeviceBuffer<float> original(rows * width), updated(rows * width);
    compare_with_shared_output(timer, "row/" + shape(rows, width), repeats, launches, original, updated,
        [&](cudaStream_t s, float* out) {
            baseline::k_rms_norm_rows<<<rows, 1024, 0, s>>>(x.data(), w.data(), out, width, 1e-6f);
        },
        [&](cudaStream_t s, float* out) {
            candidate::k_rms_norm_rows<<<rows, 1024, 0, s>>>(x.data(), w.data(), out, width, 1e-6f);
        });
    DeviceBuffer<float> streams_before(rows * width * streams), streams_after(rows * width * streams);
    compare_with_shared_output(timer, "streams/" + shape(rows, width), repeats, launches, streams_before, streams_after,
        [&](cudaStream_t s, float* out) {
            baseline::k_rms_norm_streams<<<rows * streams, 1024, 0, s>>>(
                x.data(), w.data(), out, streams, width, 1e-6f);
        },
        [&](cudaStream_t s, float* out) {
            candidate::k_rms_norm_streams<<<rows * streams, 1024, 0, s>>>(
                x.data(), w.data(), out, streams, width, 1e-6f);
        });
}
#elif NORM == 3
void run(CudaTimings& timer, int rows, int width, int repeats, int launches) {
    DeviceBuffer<float> x(input(rows * width, 17)), w(input(width, 51));
    DeviceBuffer<float> original(rows * width), updated(rows * width);
    DeviceBuffer<__nv_bfloat16> before_bf16(rows * width), after_bf16(rows * width);
    for (bool weighted : {false, true}) {
        const float* weight = weighted ? w.data() : nullptr;
        for (int mode : {1, 2, 3}) {
            const std::string name = (weighted ? "weighted/" : "unweighted/") + shape(rows, width) +
                                     "/" + (mode == 1 ? "f32" : mode == 2 ? "bf16" : "both");
            cuda_check(cudaMemset(original.data(), 0xff, original.bytes()));
            cuda_check(cudaMemset(updated.data(), 0xff, updated.bytes()));
            cuda_check(cudaMemset(before_bf16.data(), 0xff, before_bf16.bytes()));
            cuda_check(cudaMemset(after_bf16.data(), 0xff, after_bf16.bytes()));
            auto before = [&](cudaStream_t s, float* f32, __nv_bfloat16* bf16) {
                baseline::k_ink_rms_norm<<<rows, 256, 0, s>>>(
                    x.data(), weight, mode & 1 ? f32 : nullptr, mode & 2 ? bf16 : nullptr, rows, width);
            };
            auto after = [&](cudaStream_t s, float* f32, __nv_bfloat16* bf16) {
                candidate::k_ink_rms_norm<<<rows, 256, 0, s>>>(
                    x.data(), weight, mode & 1 ? f32 : nullptr, mode & 2 ? bf16 : nullptr, rows, width);
            };
            before(nullptr, original.data(), before_bf16.data());
            after(nullptr, updated.data(), after_bf16.data());
            cuda_check(cudaDeviceSynchronize());
            if (mode & 1) require_equal(name, original, updated);
            if (mode & 2) {
                require_equal(name, before_bf16, after_bf16);
                for (auto bits : after_bf16.read()) {
                    if (!std::isfinite(__bfloat162float(bits))) {
                        std::fprintf(stderr, "%s: normalization left a nonfinite BF16 value\n", name.c_str());
                        std::exit(2);
                    }
                }
            }
            compare_case(timer, name, repeats, launches,
                [&](cudaStream_t s) { before(s, original.data(), before_bf16.data()); },
                [&](cudaStream_t s) { after(s, original.data(), before_bf16.data()); });
        }
    }
}
#else
template <int BlockSize>
void run_native(CudaTimings& timer, int rows, int width, int repeats, int launches) {
    constexpr int heads = 4;
    DeviceBuffer<float> x(input(rows * width * heads, 17)), w(input(width * heads, 51));
    DeviceBuffer<float> original(rows * width * heads), updated(rows * width * heads);
    const dim3 grid(heads, rows);
    compare_case(timer, std::to_string(BlockSize) + "-threads/" + shape(rows, width),
        repeats, launches, original, updated,
        [&](cudaStream_t s) {
            baseline::weighted_rms_norm<BlockSize><<<grid, BlockSize, 0, s>>>(
                x.data(), w.data(), original.data(), width, 1e-6f);
        },
        [&](cudaStream_t s) {
            candidate::weighted_rms_norm<BlockSize><<<grid, BlockSize, 0, s>>>(
                x.data(), w.data(), updated.data(), width, 1e-6f);
        });
}

void run(CudaTimings& timer, int rows, int width, int repeats, int launches) {
    run_native<256>(timer, rows, width, repeats, launches);
    run_native<1024>(timer, rows, width, repeats, launches);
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
    for (int rows : {1, 7, 64})
        for (int width : {128, 1028, 2304, 2560})
            run(timer, rows, width, repeats, launches);
}
