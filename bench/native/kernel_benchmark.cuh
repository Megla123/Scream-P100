#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

inline void cuda_check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        cuda_check(cudaMalloc(&data_, count * sizeof(T)));
    }

    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        cuda_check(cudaMemcpy(data_, host.data(), bytes(), cudaMemcpyHostToDevice));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data_); }

    T* data() const { return data_; }
    size_t bytes() const { return count_ * sizeof(T); }

    std::vector<T> read() const {
        std::vector<T> result(count_);
        cuda_check(cudaMemcpy(result.data(), data_, bytes(), cudaMemcpyDeviceToHost));
        return result;
    }

private:
    T* data_;
    size_t count_;
};

class CudaTimings {
public:
    CudaTimings() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        cuda_check(cudaEventCreate(&begin_));
        cuda_check(cudaEventCreate(&end_));
    }

    CudaTimings(const CudaTimings&) = delete;

    ~CudaTimings() {
        cudaEventDestroy(end_);
        cudaEventDestroy(begin_);
        cudaStreamDestroy(stream_);
    }

    template <class Launch>
    cudaGraphExec_t capture(Launch launch, int launches) {
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < launches; ++i) launch(stream_);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamEndCapture(stream_, &graph));
        cuda_check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
        cuda_check(cudaGraphDestroy(graph));
        cuda_check(cudaGraphUpload(executable, stream_));
        cuda_check(cudaStreamSynchronize(stream_));
        return executable;
    }

    double measure(cudaGraphExec_t graph, int launches) const {
        cuda_check(cudaEventRecord(begin_, stream_));
        cuda_check(cudaGraphLaunch(graph, stream_));
        cuda_check(cudaEventRecord(end_, stream_));
        cuda_check(cudaEventSynchronize(end_));
        float elapsed_ms;
        cuda_check(cudaEventElapsedTime(&elapsed_ms, begin_, end_));
        return 1000.0 * elapsed_ms / launches;
    }

private:
    cudaStream_t stream_;
    cudaEvent_t begin_;
    cudaEvent_t end_;
};

template <class T>
void require_equal(const std::string& name, const DeviceBuffer<T>& baseline, const DeviceBuffer<T>& candidate) {
    const auto expected = baseline.read();
    const auto actual = candidate.read();
    if (expected.size() != actual.size()) {
        std::fprintf(stderr, "%s: output length differs (%zu baseline, %zu candidate)\n",
                     name.c_str(), expected.size(), actual.size());
        std::exit(2);
    }
    if (std::memcmp(expected.data(), actual.data(), baseline.bytes())) {
        const auto* a = reinterpret_cast<const unsigned char*>(expected.data());
        const auto* b = reinterpret_cast<const unsigned char*>(actual.data());
        size_t byte = 0;
        while (a[byte] == b[byte]) ++byte;
        std::fprintf(stderr, "%s: bit mismatch at element %zu, byte %zu (baseline 0x%02x, candidate 0x%02x)\n",
                     name.c_str(), byte / sizeof(T), byte % sizeof(T), static_cast<unsigned>(a[byte]),
                     static_cast<unsigned>(b[byte]));
        std::exit(2);
    }
    if constexpr (std::is_floating_point_v<T>) {
        for (T value : actual) {
            if (!std::isfinite(value)) {
                std::fprintf(stderr, "%s: native output contains a nonfinite value\n", name.c_str());
                std::exit(2);
            }
        }
    }
}

template <class Before, class After>
void compare_case(CudaTimings& clock, const std::string& name, int repeats, int launches,
                  Before launch_baseline, After launch_candidate) {
    const auto original = clock.capture(launch_baseline, launches);
    const auto updated = clock.capture(launch_candidate, launches);
    for (int i = 0; i < 3; ++i) {
        clock.measure(original, launches);
        clock.measure(updated, launches);
    }
    for (int i = 0; i < repeats; ++i) {
        double baseline_us, candidate_us;
        if (i % 2 == 0) {
            baseline_us = clock.measure(original, launches);
            candidate_us = clock.measure(updated, launches);
        } else {
            candidate_us = clock.measure(updated, launches);
            baseline_us = clock.measure(original, launches);
        }
        std::printf("%s,%d,%.6f,%.6f\n", name.c_str(), i, baseline_us, candidate_us);
    }
    cuda_check(cudaGraphExecDestroy(original));
    cuda_check(cudaGraphExecDestroy(updated));
}

template <class Before, class After>
void compare_case(CudaTimings& clock, const std::string& name, int repeats, int launches,
                  const DeviceBuffer<float>& baseline, const DeviceBuffer<float>& candidate,
                  Before launch_baseline, After launch_candidate) {
    // Nonfinite sentinel catches unwritten output even when both versions omit it.
    cuda_check(cudaMemset(baseline.data(), 0xff, baseline.bytes()));
    cuda_check(cudaMemset(candidate.data(), 0xff, candidate.bytes()));
    cuda_check(cudaDeviceSynchronize());
    compare_case(clock, name, repeats, launches, launch_baseline, launch_candidate);
    require_equal(name, baseline, candidate);
}

template <class Before, class After>
void compare_stateful(CudaTimings& clock, const std::string& name, int repeats, int launches,
                      const DeviceBuffer<float>& baseline, const DeviceBuffer<float>& candidate,
                      const DeviceBuffer<float>& baseline_state, const DeviceBuffer<float>& candidate_state,
                      const std::vector<float>& initial, Before launch_baseline, After launch_candidate) {
    // Warmups can overwrite all history and hide a first-step error.
    cuda_check(cudaMemset(baseline.data(), 0xff, baseline.bytes()));
    cuda_check(cudaMemset(candidate.data(), 0xff, candidate.bytes()));
    launch_baseline(nullptr);
    launch_candidate(nullptr);
    cuda_check(cudaDeviceSynchronize());
    require_equal("initial-output/" + name, baseline, candidate);
    require_equal("initial-state/" + name, baseline_state, candidate_state);
    cuda_check(cudaMemcpy(baseline_state.data(), initial.data(), baseline_state.bytes(), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(candidate_state.data(), initial.data(), candidate_state.bytes(), cudaMemcpyHostToDevice));
    compare_case(clock, name, repeats, launches, baseline, candidate, launch_baseline, launch_candidate);
    require_equal("warmed-state/" + name, baseline_state, candidate_state);
}

template <class Before, class After>
void compare_with_shared_output(CudaTimings& clock, const std::string& name, int repeats, int launches,
                                const DeviceBuffer<float>& original, const DeviceBuffer<float>& updated,
                                Before baseline, After candidate) {
    cuda_check(cudaMemset(original.data(), 0xff, original.bytes()));
    cuda_check(cudaMemset(updated.data(), 0xff, updated.bytes()));
    baseline(nullptr, original.data());
    candidate(nullptr, updated.data());
    cuda_check(cudaDeviceSynchronize());
    require_equal(name, original, updated);
    // Different output pages can change timings even with identical device code.
    compare_case(clock, name, repeats, launches,
        [&](cudaStream_t stream) { baseline(stream, original.data()); },
        [&](cudaStream_t stream) { candidate(stream, original.data()); });
}
