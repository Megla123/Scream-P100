// Probe for the glibc 2.41 + CUDA 12.8 clash (#110): CUDA's crt/math_functions.h declares
// cospi/sinpi without noexcept, while glibc 2.41's C23 math.h declares them noexcept. A build
// tries this file first with its default flags; only if that fails does it retry with the
// compatibility flags and scripts/glibc_cuda_compat.h (-U_GNU_SOURCE hides the C23 math
// declarations, so the header puts back the GNU pthread-clock and CPU-affinity declarations
// the sources use). The body covers both sides: the CUDA/math headers and std::thread and
// std::condition_variable/std::shared_mutex (pthread clocks), plus the CPU-affinity declarations
// and the GNU open flags the engine sources use.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <math.h>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <pthread.h>
#include <sched.h>
__global__ void cuda_probe_kernel(float* p) { p[0] = 1.f; }
int main() {
    std::atomic<int> a{0};
    (void)a.load();
    std::thread t([]{});
    t.join();
    std::timed_mutex tm;
    std::recursive_timed_mutex rtm;
    (void)tm.try_lock_for(std::chrono::milliseconds(1));
    (void)rtm.try_lock_for(std::chrono::milliseconds(1));
    std::mutex m;
    std::condition_variable cv;
    std::unique_lock<std::mutex> l(m);
    cv.wait_for(l, std::chrono::milliseconds(1));
    cv.wait_until(l, std::chrono::steady_clock::now());
#if __cplusplus >= 201703L
    std::shared_mutex sm;
    sm.lock();
    sm.unlock();
#elif __cplusplus >= 201402L
    std::shared_timed_mutex sm;   // C++14 callers (a CUDAFLAGS -std override) still compile the probe
    sm.lock();
    sm.unlock();
#endif
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(0, &s);
    (void)CPU_ISSET(0, &s);
    (void)CPU_COUNT(&s);
    (void)CPU_SETSIZE;
    (void)pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    (void)pthread_getaffinity_np(pthread_self(), sizeof s, &s);
    (void)sched_setaffinity(0, sizeof s, &s);
    (void)sched_getaffinity(0, sizeof s, &s);
    (void)O_DIRECT;
#ifdef O_NOATIME   // the other GNU open flags are newer than O_DIRECT on old glibc; test only what exists
    (void)O_NOATIME;
#endif
#ifdef O_PATH
    (void)O_PATH;
#endif
#ifdef O_TMPFILE
    (void)O_TMPFILE;
#endif
    return 0;
}
