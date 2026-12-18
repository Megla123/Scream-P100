#include "kernel_benchmark.cuh"

#include "shortconv_under_test.cuh"

namespace {

std::vector<float> input(size_t count, unsigned seed) {
    std::vector<float> values(count);
    for (float& value : values) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        value = (int(seed % 4097) - 2048) * 0x1p-11f;
    }
    return values;
}

#if MEGLA_ROLLBACK
void run_megla_rollback(CudaTimings& timer, int slots, int kept, int repeats, int launches) {
    using namespace baseline;
    const auto saved = input(slots * SLOTST, 17);
    const auto accepted = input(slots * HISTS, 27);
    auto expected = saved;
    for (int slot = 0; slot < slots; ++slot) {
        int state_offset = slot * SLOTST;
        int history_offset = slot * HISTS;
        for (int channels : {KVC, KVC, N, N}) {
            for (int tap = 0; tap < 3; ++tap) {
                const int row = kept + tap;
                for (int channel = 0; channel < channels; ++channel) {
                    expected[state_offset + tap * channels + channel] = row < 3
                        ? saved[state_offset + row * channels + channel]
                        : accepted[history_offset + (row - 3) * channels + channel];
                }
            }
            state_offset += 3 * channels;
            history_offset += MAXT * channels;
        }
    }

    DeviceBuffer<float> original_state(saved), unified_state(saved);
    DeviceBuffer<float> saved_state(saved), history(accepted), expected_state(expected);
    const int blocks = (slots * SLOTST + 255) / 256;
    const auto original = [&](cudaStream_t stream) {
        baseline::k_conv_roll<<<blocks, 256, 0, stream>>>(
            original_state.data(), saved_state.data(), history.data(), kept);
    };
    const auto unified = [&](cudaStream_t stream) {
        candidate::k_conv_roll<<<blocks, 256, 0, stream>>>(
            unified_state.data(), saved_state.data(), history.data(), kept);
    };
    const auto name = std::to_string(slots) + "-slots/" + std::to_string(kept) + "-kept";
    original(nullptr);
    unified(nullptr);
    cuda_check(cudaDeviceSynchronize());
    require_equal("original/" + name, expected_state, original_state);
    require_equal("unified/" + name, expected_state, unified_state);
    compare_case(timer, name, repeats, launches, original, unified);
}
#elif FLASH_COMMIT
void run_flash_commit(CudaTimings& timer, int layers, int kept, int repeats, int launches) {
    // Qwen Flash-Next has 16 key heads, 48 value heads and three history taps.
    constexpr int state_width = 128, key_heads = 16, value_heads = 48, window = 6;
    constexpr int channels = (2 * key_heads + value_heads) * state_width;
    constexpr int history_size = 3 * channels;
    constexpr long long history_stride = state_width * value_heads * state_width + history_size;
    constexpr long long qkv_stride = window * channels;
    const auto qkv = input(layers * qkv_stride, 27);
    const auto history = input((layers - 1) * history_stride + history_size, 17);
    auto expected = history;
    for (int layer = 0; layer < layers; ++layer)
        for (int channel = 0; channel < channels; ++channel)
            for (int tap = 0; tap < 3; ++tap) {
                const auto at = layer * history_stride + 3 * channel;
                const int row = kept + tap;
                expected[at + tap] = row < 3 ? history[at + row]
                                              : qkv[layer * qkv_stride + (row - 3) * channels + channel];
            }
    DeviceBuffer<float> state(history), inputs(qkv), expected_state(expected);
    DeviceBuffer<int32_t> count(std::vector<int32_t>{kept});
    const dim3 grid((channels + 255) / 256, layers);
    const auto original = [&](cudaStream_t stream) {
        if (layers == 1)
            baseline::gdn_conv_commit_kernel<<<grid.x, 256, 0, stream>>>(state.data(), inputs.data(), channels, count.data());
        else
            baseline::gdn_conv_commit_layers_kernel<<<grid, 256, 0, stream>>>(
                state.data(), history_stride, inputs.data(), qkv_stride, channels, count.data());
    };
    const auto unified = [&](cudaStream_t stream) {
        if (layers == 1)
            candidate::gdn_conv_commit_kernel<<<grid.x, 256, 0, stream>>>(state.data(), inputs.data(), channels, count.data());
        else
            candidate::gdn_conv_commit_layers_kernel<<<grid, 256, 0, stream>>>(
                state.data(), history_stride, inputs.data(), qkv_stride, channels, count.data());
    };
    const std::string name = std::to_string(layers) + "-layers/" + std::to_string(kept) + "-kept";
    original(nullptr);
    cuda_check(cudaDeviceSynchronize());
    require_equal("original/" + name, expected_state, state);
    cuda_check(cudaMemcpy(state.data(), history.data(), state.bytes(), cudaMemcpyHostToDevice));
    unified(nullptr);
    cuda_check(cudaDeviceSynchronize());
    require_equal("unified/" + name, expected_state, state);
    // Both timed arms use the same in-place history allocation.
    compare_case(timer, name, repeats, launches, original, unified);
}
#else
void run(CudaTimings& timer, int rows, int channels, int repeats, int launches) {
    constexpr int head_width = 128;
    const int count = rows * channels, heads = channels / head_width;
    const int channel_blocks = (channels + 255) / 256;
    DeviceBuffer<float> x(input(count, 27)), filters(input(4 * channels, 35)), projected(input(rows * heads * 4, 73));
    DeviceBuffer<float> original(count), updated(count);
    const auto h = input(3 * channels, 17);
    const std::string shape = std::to_string(rows) + "-rows/" + std::to_string(channels) + "-channels";
    for (bool dynamic : {false, true}) {
        const float* taps = dynamic ? projected.data() : nullptr;
        const std::string suffix = shape + (dynamic ? "/dynamic" : "/static");
        DeviceBuffer<float> a(h), b(h);
#if MEGLA_SHORTCONV
        const float scale = dynamic ? (1.0f / 3.0f) : 0.44721359549995793f;
        const int decode_blocks = (channels + 127) / 128;
        compare_stateful(timer, "serial/" + suffix, repeats, launches, original, updated, a, b, h,
            [&](cudaStream_t s) {
                baseline::k_conv<<<decode_blocks, 128, 0, s>>>(
                    x.data(), channels, a.data(), filters.data(), taps, head_width, scale, original.data(), rows);
            },
            [&](cudaStream_t s) {
                candidate::k_conv<<<decode_blocks, 128, 0, s>>>(
                    x.data(), channels, b.data(), filters.data(), taps, head_width, scale, updated.data(), rows);
            });

        const int prompt_blocks = (count + 255) / 256;
        DeviceBuffer<float> p(h), q(h);
        compare_stateful(timer, "row-parallel/" + suffix, repeats, launches, original, updated, p, q, h,
            [&](cudaStream_t s) {
                baseline::k_conv_par<<<prompt_blocks, 256, 0, s>>>(
                    x.data(), channels, p.data(), filters.data(), taps, head_width, scale, original.data(), rows);
                baseline::k_conv_state<<<channel_blocks, 256, 0, s>>>(x.data(), channels, p.data(), rows);
            },
            [&](cudaStream_t s) {
                candidate::k_conv_par<<<prompt_blocks, 256, 0, s>>>(
                    x.data(), channels, q.data(), filters.data(), taps, head_width, scale, updated.data(), rows);
                candidate::k_conv_state<<<channel_blocks, 256, 0, s>>>(x.data(), channels, q.data(), rows);
            });
#else
        compare_stateful(timer, "serial/" + suffix, repeats, launches, original, updated, a, b, h,
            [&](cudaStream_t s) {
                baseline::k_ink_sconv4_seq<<<channel_blocks, 256, 0, s>>>(
                    x.data(), filters.data(), taps, a.data(), original.data(), rows, channels, heads, true, false);
            },
            [&](cudaStream_t s) {
                candidate::k_ink_sconv4_seq<<<channel_blocks, 256, 0, s>>>(
                    x.data(), filters.data(), taps, b.data(), updated.data(), rows, channels, heads, true, false);
            });

        const dim3 grid(channel_blocks, (rows + 15) / 16);
        DeviceBuffer<float> p(h), q(h);
        compare_stateful(timer, "row-parallel/" + suffix, repeats, launches, original, updated, p, q, h,
            [&](cudaStream_t s) {
                baseline::k_ink_sconv4_seq_par<<<grid, 256, 0, s>>>(
                    x.data(), filters.data(), taps, p.data(), original.data(), rows, channels, heads, false);
                if (rows > 16)
                    baseline::k_ink_sconv4_save_hist<<<channel_blocks, 256, 0, s>>>(x.data(), p.data(), rows, channels);
            },
            [&](cudaStream_t s) {
                candidate::k_ink_sconv4_seq_par<<<grid, 256, 0, s>>>(
                    x.data(), filters.data(), taps, q.data(), updated.data(), rows, channels, heads, false);
                if (rows > 16)
                    candidate::k_ink_sconv4_save_hist<<<channel_blocks, 256, 0, s>>>(x.data(), q.data(), rows, channels);
            });
#endif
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
#if MEGLA_ROLLBACK
    for (int slots : {24, 36, 48})
        for (int kept : {1, 2, 3, 5, 15}) run_megla_rollback(timer, slots, kept, repeats, launches);
#elif FLASH_COMMIT
    for (int layers : {1, 18, 36})
        for (int kept : {0, 1, 2, 3, 6}) run_flash_commit(timer, layers, kept, repeats, launches);
#else
    for (int rows : {1, 3, 17, 137})
        for (int channels : {128, 384, 2304})
            run(timer, rows, channels, repeats, launches);
#endif
}
