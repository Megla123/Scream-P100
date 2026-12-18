#include "kernel_benchmark.cuh"

#include <cfloat>
#include <cstdint>
#include "flash_attention_under_test.cuh"

namespace {

float sample(size_t slot) {
    return (int((uint64_t(slot) * 2654435761u >> 16) & 2047) - 1024) / 64.0f;
}

#if SPLIT_ATTENTION
void run(CudaTimings& timer, int rows, int heads, int repeats, int launches) {
    constexpr int width = baseline::HD, splits = baseline::ATT_SPLITS;
    static_assert(width == candidate::HD && splits == candidate::ATT_SPLITS);
    const size_t count = size_t(rows) * heads * width, parts = size_t(rows) * heads * splits;
    std::vector<baseline::AttPart> original_parts(parts);
    std::vector<candidate::AttPart> updated_parts(parts);
    std::vector<float> accum(parts * width), gates(count * 2);
    for (size_t part = 0; part < parts; ++part) {
        const bool masked = part % splits && part % 5 == 0;
        const float maximum = masked ? -INFINITY : sample(part);
        const float mass = masked ? 0.0f : 1.0f + 0.125f * (part % 8);
        original_parts[part] = {maximum, mass};
        updated_parts[part] = {maximum, mass};
    }
    for (size_t i = 0; i < accum.size(); ++i) accum[i] = sample(i);
    for (size_t i = 0; i < gates.size(); ++i) gates[i] = sample(i + 123);
    DeviceBuffer<baseline::AttPart> p(original_parts);
    DeviceBuffer<candidate::AttPart> q(updated_parts);
    DeviceBuffer<float> a(accum), g(gates), original(count), updated(count);
    const dim3 grid(heads, rows);
    const std::string shape = std::to_string(rows) + "-rows/" + std::to_string(heads) + "-heads";
    compare_with_shared_output(timer, "global/" + shape, repeats, launches, original, updated,
        [&](cudaStream_t stream, float* out) {
            baseline::k_attn_combine<<<grid, width, 0, stream>>>(g.data(), a.data(), p.data(), out, heads);
        },
        [&](cudaStream_t stream, float* out) {
            candidate::k_attn_combine<<<grid, width, 0, stream>>>(g.data(), a.data(), q.data(), out, heads);
        });
    if (heads == baseline::NQH) {
        DeviceBuffer<float> before(rows * heads * (width + 2)), after(rows * heads * (width + 2));
        compare_with_shared_output(timer, "local/" + shape, repeats, launches, before, after,
            [&](cudaStream_t stream, float* out) {
                baseline::k_attn_local<<<grid, width, 0, stream>>>(a.data(), p.data(), out);
            },
            [&](cudaStream_t stream, float* out) {
                candidate::k_attn_local<<<grid, width, 0, stream>>>(a.data(), q.data(), out);
            });
    }
}
#else
void run(CudaTimings& timer, int rows, int chunks, int repeats, int launches) {
    constexpr int group = baseline::G, heads = 2 * group, width = baseline::HD;
    static_assert(group == candidate::G && width == candidate::HD);
    const int stride = heads * chunks * width + 31;
    std::vector<float> maxima(rows * stride), masses(rows * stride), accum(rows * stride);
    std::vector<int32_t> steps(rows * baseline::kStepCount);
    for (int row = 0; row < rows; ++row) {
        const int active = rows == 1 ? chunks : chunks * row / (rows - 1);
        steps[row * baseline::kStepCount + baseline::kStepWidth] = active * baseline::CHUNK;
        for (int head = 0; head < heads; ++head) {
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int slot = (head / group * chunks + chunk) * group + head % group;
                const bool masked = chunk >= active || slot % 5 == 0;
                maxima[row * stride + slot] = masked ? -FLT_MAX : sample(slot);
                masses[row * stride + slot] = masked ? 0.0f : 1.0f + 0.125f * (slot % 8);
                for (int i = 0; i < width; ++i)
                    accum[row * stride + slot * width + i] = sample(slot * width + i);
            }
        }
    }
    DeviceBuffer<float> m(maxima), l(masses), a(accum), original(rows * heads * width), updated(rows * heads * width);
    DeviceBuffer<int32_t> step(steps);
    const dim3 grid(heads, rows);
    const std::string shape = std::to_string(rows) + "-rows/" + std::to_string(chunks) + "-chunks";
    compare_with_shared_output(timer, "compact/" + shape, repeats, launches, original, updated,
        [&](cudaStream_t stream, float* out) {
            baseline::attn_merge_kernel<<<grid, width, 0, stream>>>(a.data(), m.data(), l.data(), chunks, out, stride);
        },
        [&](cudaStream_t stream, float* out) {
            candidate::attn_merge_kernel<<<grid, width, 0, stream>>>(a.data(), m.data(), l.data(), chunks, out, stride);
        });
    compare_with_shared_output(timer, "batched-loads/" + shape, repeats, launches, original, updated,
        [&](cudaStream_t stream, float* out) {
            baseline::attn_merge_v2_kernel<baseline::kMergeU><<<grid, width, 0, stream>>>(
                a.data(), m.data(), l.data(), chunks, step.data(), out, stride);
        },
        [&](cudaStream_t stream, float* out) {
            candidate::attn_merge_v2_kernel<candidate::kMergeU><<<grid, width, 0, stream>>>(
                a.data(), m.data(), l.data(), chunks, step.data(), out, stride);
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
#if SPLIT_ATTENTION
    for (int rows : {1, 4, 16})
        for (int heads : {baseline::NQH / 2, baseline::NQH})
            run(timer, rows, heads, repeats, launches);
#else
    for (int rows : {1, 6})
        for (int chunks : {1, 9, 16, 17, 33, 257})
            run(timer, rows, chunks, repeats, launches);
#endif
}
