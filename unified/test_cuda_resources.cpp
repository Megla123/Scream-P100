#include "../engine/core/cuda_resources.hpp"

#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

static bool is_device_memory(const void* pointer) {
    cudaPointerAttributes properties{};
    const auto status = cudaPointerGetAttributes(&properties, pointer);
    if (status == cudaErrorInvalidValue) {
        cudaGetLastError();
        return false;
    }
    check(status);
    return properties.type == cudaMemoryTypeDevice;
}

int main() try {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && devices == 0))
        return 77;
    check(status);

    void* freed = nullptr;
    void* replacement = nullptr;
    void* retained = nullptr;
    std::vector<int> order;
    order.reserve(5);
    {
        scream::CudaResources second;
        check(cudaSetDevice(devices > 1 ? 1 : 0));
        check(cudaMalloc(&retained, 64));
        second.device_buffer(retained);
        second.own([&] { order.push_back(5); });
        {
            scream::CudaResources first;
            check(cudaSetDevice(0));
            check(first.allocate_device(&freed, 64));
            void* pinned = nullptr;
            check(first.allocate_pinned(&pinned, 64, cudaHostAllocPortable));
            cudaStream_t stream;
            check(first.create_stream(&stream, cudaStreamNonBlocking));
            cudaEvent_t event;
            check(first.create_event(&event, cudaEventDisableTiming));
            check(cudaMemsetAsync(freed, 0, 64, stream));
            check(cudaEventRecord(event, stream));
            check(cudaEventSynchronize(event));
            first.own([&] { order.push_back(1); });
            std::thread registration([&] {
                first.own([&] { order.push_back(2); });
                first.own([&] {
                    order.push_back(3);
                    throw std::runtime_error("release failure");
                });
            });
            registration.join();
            check(cudaSetDevice(devices > 1 ? 1 : 0));
            first.clear();
            if (scream::current_cuda_device() != (devices > 1 ? 1 : 0)) return 1;
            if (is_device_memory(freed) || !is_device_memory(retained)) return 1;
            check(cudaSetDevice(0));
            check(cudaMalloc(&replacement, 128));
            first.device_buffer(replacement);
            first.own([&] { order.push_back(4); });
        }
        if (is_device_memory(replacement) || !is_device_memory(retained)) return 1;
    }
    if (order != std::vector<int>{3, 2, 1, 4, 5} || is_device_memory(retained))
        return 1;
    std::puts("Independent CUDA lifetimes and reverse-order cleanup passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
