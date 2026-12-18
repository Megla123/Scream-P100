#include "kernel_benchmark.cuh"

#include <cstdint>
#include <random>
#include "dflash_under_test.cuh"

namespace {

std::vector<float> input(size_t count, unsigned seed) {
    std::mt19937 random(seed);
    std::vector<float> result(count);
    for (float& value : result) value = (int(random() % 65537) - 32768) * 0x1p-15f;
    return result;
}

#if MEGLA_DFLASH
void convolution(CudaTimings& timer, int rows, int repeats, int launches) {
    constexpr int width = baseline::N;
    static_assert(candidate::N == width && candidate::D2DYN == baseline::D2DYN);
    DeviceBuffer<float> x(input(rows * width, 13)), dyn(input(rows * baseline::D2DYN, 19)), base(input(4 * width, 37));
    DeviceBuffer<float> original(rows * width), updated(rows * width);
    const dim3 grid((width + 255) / 256, rows);
    for (int side : {0, 1}) {
        const auto name = std::string("conv/") + std::to_string(rows) + "-rows/side=" + std::to_string(side);
        const float* filters = base.data() + side * 2 * width;
        compare_case(timer, name, repeats, launches, original, updated,
            [&](cudaStream_t s) { baseline::k_d2_conv<<<grid, 256, 0, s>>>(x.data(), dyn.data(), filters, side, original.data()); },
            [&](cudaStream_t s) { candidate::k_d2_conv<<<grid, 256, 0, s>>>(x.data(), dyn.data(), filters, side, updated.data()); });
    }
}

void attention(CudaTimings& timer, int rows, int repeats, int launches) {
    constexpr int heads = baseline::D2H, width = baseline::HD;
    static_assert(candidate::D2H == heads && candidate::HD == width);
    const dim3 grid(heads, rows);
    const size_t count = size_t(rows) * heads * width;
    DeviceBuffer<float> original(count), updated(count);
    for (int parts : {1, 17, 66}) {
        auto data = input(size_t(rows) * heads * parts * (width + 2), 51);
        for (size_t i = 0; i < data.size() / (width + 2); ++i) {
            float* split = data.data() + i * (width + 2);
            const bool skip = i % parts != 0 && i % 5 == 0;
            split[0] = skip ? -INFINITY : split[0] * 12;
            split[1] = skip ? 0.0f : std::abs(split[1]) + 0.125f;
        }
        DeviceBuffer<float> partials(data);
        const auto name = std::string("attention/") + std::to_string(rows) + "-rows/" + std::to_string(parts) + "-splits";
        compare_with_shared_output(timer, name, repeats, launches, original, updated,
            [&](cudaStream_t s, float* out) { baseline::k_d2_comb<<<grid, width, 0, s>>>(partials.data(), parts, out); },
            [&](cudaStream_t s, float* out) { candidate::k_d2_comb<<<grid, width, 0, s>>>(partials.data(), parts, out); });
    }
}
#else
void quantized_convolution(CudaTimings& timer, int rows, int width, int group, int stride,
                           const float* x, const float* dyn, const float* base, int repeats, int launches) {
    const int count = rows * width;
    DeviceBuffer<float> original_scale(count / 32), updated_scale(count / 32);
    DeviceBuffer<int8_t> original_codes(count), updated_codes(count);
    const std::string shape = std::to_string(rows) + "-rows/" + std::to_string(width) + "-width";
    const dim3 grid((width + 255) / 256, rows);
    compare_case(timer, "conv-quant/" + shape, repeats, launches, original_scale, updated_scale,
        [&](cudaStream_t stream) {
            baseline::conv_quant_kernel<<<grid, 256, 0, stream>>>(
                x, dyn, stride, base, width, group, original_codes.data(), original_scale.data());
        },
        [&](cudaStream_t stream) {
            candidate::conv_quant_kernel<<<grid, 256, 0, stream>>>(
                x, dyn, stride, base, width, group, updated_codes.data(), updated_scale.data());
        });
    require_equal("conv-quant/" + shape, original_codes, updated_codes);

    const auto residual = input(count, 17);
    DeviceBuffer<float> original_h(residual), updated_h(residual), gamma(input(width, 23));
    DeviceBuffer<float> original_norm(count), updated_norm(count);
    constexpr float eps = 1.0e-6f;
    compare_case(timer, "conv-rms-quant/" + shape, repeats, launches, original_norm, updated_norm,
        [&](cudaStream_t stream) {
            baseline::conv_rms_quant_kernel<<<rows, 1024, 0, stream>>>(
                x, dyn, stride, base, original_h.data(), gamma.data(), original_norm.data(), width, group,
                eps, original_codes.data(), original_scale.data());
        },
        [&](cudaStream_t stream) {
            candidate::conv_rms_quant_kernel<<<rows, 1024, 0, stream>>>(
                x, dyn, stride, base, updated_h.data(), gamma.data(), updated_norm.data(), width, group,
                eps, updated_codes.data(), updated_scale.data());
        });
    require_equal("conv-rms-quant/residual/" + shape, original_h, updated_h);
    require_equal("conv-rms-quant/codes/" + shape, original_codes, updated_codes);
    require_equal("conv-rms-quant/scales/" + shape, original_scale, updated_scale);
}

void convolution(CudaTimings& timer, int rows, int repeats, int launches) {
    for (int width : {1024, 2304, 2560}) {
        const int group = width == 1024 ? 8 : 16, stride = 4 * width / group, blocks = (rows * width + 255) / 256;
        DeviceBuffer<float> x(input(rows * width, 13)), dyn(input(rows * stride, 19)), base(input(4 * width, 37));
        DeviceBuffer<float> residual(input(rows * width, 17)), original(rows * width), updated(rows * width);
        for (int add : {0, 1}) {
            const float* h = add ? residual.data() : nullptr;
            const float* weights = dyn.data() + 2 * width / group;
            const float* filters = base.data() + 2 * width;
            const auto name = std::string("conv/") + std::to_string(rows) + "-rows/" + std::to_string(width) +
                              "-width/residual=" + std::to_string(add);
            compare_case(timer, name, repeats, launches, original, updated,
                [&](cudaStream_t s) {
                    baseline::conv_kernel<<<blocks, 256, 0, s>>>(
                        x.data(), weights, stride, filters, h, original.data(), rows, width, group);
                },
                [&](cudaStream_t s) {
                    candidate::conv_kernel<<<blocks, 256, 0, s>>>(
                        x.data(), weights, stride, filters, h, updated.data(), rows, width, group);
                });
        }
        quantized_convolution(timer, rows, width, group, stride, x.data(), dyn.data() + 2 * width / group,
                              base.data() + 2 * width, repeats, launches);
    }
}

void attention(CudaTimings& timer, int repeats, int launches) {
    constexpr int across = baseline::kDf2Kv * 32, width = baseline::HD;
    constexpr int cells = across * width, chunks = baseline::kDf2MaxChunks;
    static_assert(candidate::kDf2Kv == baseline::kDf2Kv && candidate::HD == width &&
                  candidate::kDf2MaxChunks == chunks);
    for (bool empty : {false, true}) {
        auto data = input(size_t(chunks) * across * (width + 2), 51);
        for (size_t i = 0; i < data.size() / (width + 2); ++i) {
            float* split = data.data() + i * (width + 2);
            const bool skip = empty || i % across % 7 == 0 || (i >= across && i % 5 == 0);
            split[0] = skip ? -INFINITY : split[0] * 10;
            split[1] = skip ? 0.0f : std::abs(split[1]) + 0.125f;
        }
        DeviceBuffer<float> partials(data), original(cells / 32), updated(cells / 32);
        DeviceBuffer<int8_t> before_q(cells), after_q(cells);
        const auto name = std::string("attention/empty=") + std::to_string(empty);
        compare_case(timer, name, repeats, launches, original, updated,
            [&](cudaStream_t s) {
                baseline::attn_merge_kernel<<<across, width, 0, s>>>(partials.data(), before_q.data(), original.data());
            },
            [&](cudaStream_t s) {
                candidate::attn_merge_kernel<<<across, width, 0, s>>>(partials.data(), after_q.data(), updated.data());
            });
        require_equal(name, before_q, after_q);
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
    for (int rows : {1, 3, 8}) {
        convolution(timer, rows, repeats, launches);
#if MEGLA_DFLASH
        attention(timer, rows, repeats, launches);
#endif
    }
#if !MEGLA_DFLASH
    attention(timer, repeats, launches);
#endif
}
