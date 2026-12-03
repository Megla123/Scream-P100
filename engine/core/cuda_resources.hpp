#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <mutex>
#include <vector>

namespace scream {

inline int current_cuda_device() {
    int device = -1;
    cudaGetDevice(&device);
    return device;
}

// The model quiesces its work before releasing the CUDA objects it owns.
// Multiple card loaders may register objects with the same owner.
class CudaResources {
public:
    ~CudaResources() { clear(); }

    template <typename Release>
    void own(Release release) {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            releases_.emplace_back(release);
        } catch (...) {
            release();
            throw;
        }
    }

    void device_buffer(void* pointer, int device = current_cuda_device()) {
        own_on_device(device, [pointer] { cudaFree(pointer); });
    }

    void pinned_buffer(void* pointer) {
        own([pointer] { cudaFreeHost(pointer); });
    }

    void stream(cudaStream_t handle, int device = current_cuda_device()) {
        own_on_device(device, [handle] { cudaStreamDestroy(handle); });
    }

    void event(cudaEvent_t handle, int device = current_cuda_device()) {
        own_on_device(device, [handle] { cudaEventDestroy(handle); });
    }

    void graph(cudaGraphExec_t handle, int device = current_cuda_device()) {
        own_on_device(device, [handle] { cudaGraphExecDestroy(handle); });
    }

    template <typename T>
    cudaError_t allocate_device(T** pointer, std::size_t bytes) {
        const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(pointer), bytes);
        if (status == cudaSuccess) device_buffer(*pointer);
        return status;
    }

    template <typename T>
    cudaError_t allocate_pinned(T** pointer, std::size_t bytes, unsigned flags) {
        const cudaError_t status = cudaHostAlloc(reinterpret_cast<void**>(pointer), bytes, flags);
        if (status == cudaSuccess) pinned_buffer(*pointer);
        return status;
    }

    cudaError_t create_stream(cudaStream_t* handle, unsigned flags) {
        const cudaError_t status = cudaStreamCreateWithFlags(handle, flags);
        if (status == cudaSuccess) stream(*handle);
        return status;
    }

    cudaError_t create_event(cudaEvent_t* handle, unsigned flags) {
        const cudaError_t status = cudaEventCreateWithFlags(handle, flags);
        if (status == cudaSuccess) event(*handle);
        return status;
    }

    template <typename Release>
    void own_on_device(int device, Release release) {
        own([device, release] {
            cudaSetDevice(device);
            release();
        });
    }

    void clear() noexcept {
        std::vector<std::function<void()>> releases;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            releases.swap(releases_);
        }
        if (releases.empty()) return;
        const int device = current_cuda_device();
        for (auto it = releases.rbegin(); it != releases.rend(); ++it) {
            try {
                (*it)();
            } catch (...) {
                // Continue releasing the other resources during stack unwinding.
            }
        }
        if (device >= 0) cudaSetDevice(device);
    }

private:
    std::mutex mutex_;
    std::vector<std::function<void()>> releases_;
};

}  // namespace scream
