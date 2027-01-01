// mb_gnode.cu (1 Jan 2027): what a launch that has nothing to do costs inside a CUDA graph, and whether cudaGraphNodeSetEnabled(.., 0) takes it away
//   mb_gnode CARD
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -o mb_gnode mb_gnode.cu
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
__global__ void k_work(float* p, int n) { float x = p[threadIdx.x]; for (int i = 0; i < n; ++i) x = x * 1.000001f + 1e-7f; p[threadIdx.x + 64 * blockIdx.x] = x; }
__global__ void k_idle(const int* go, float* p) { if (go[0] > 1000) p[blockIdx.x] = 1.f; }
static double run(cudaGraphExec_t g, cudaStream_t st) {
    std::vector<double> v;
    for (int i = 0; i < 400; ++i) {
        const auto a = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(g, st));
        CK(cudaStreamSynchronize(st));
        v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
int main(int argc, char** argv) {
    CK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float* p; int* go;
    CK(cudaMalloc(&p, 64 * 64 * 4)); CK(cudaMemset(p, 0, 64 * 64 * 4)); CK(cudaMalloc(&go, 64)); CK(cudaMemset(go, 0, 64));
    for (const int blocks : {1, 56}) {
        auto build = [&](bool idle, cudaGraph_t* keep) {
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < 100; ++i) {
                k_work<<<56, 64, 0, st>>>(p, 200);
                if (idle) k_idle<<<blocks, 128, 0, st>>>(go, p);
            }
            cudaGraph_t g; cudaGraphExec_t x;
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&x, g, nullptr, nullptr, 0));
            *keep = g;
            return x;
        };
        cudaGraph_t g0, g1;
        cudaGraphExec_t a = build(false, &g0), b = build(true, &g1);
        run(a, st), run(b, st);
        const double ta = run(a, st), tb = run(b, st);
        size_t n = 0;
        CK(cudaGraphGetNodes(g1, nullptr, &n));
        std::vector<cudaGraphNode_t> v(n);
        CK(cudaGraphGetNodes(g1, v.data(), &n));
        int off = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (auto& x : v) {
            cudaKernelNodeParams k;
            CK(cudaGraphKernelNodeGetParams(x, &k));
            if (k.func == (void*) k_idle) { CK(cudaGraphNodeSetEnabled(b, x, 0)); ++off; }
        }
        const double ts = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const double first = run(b, st), tc = run(b, st);
        std::printf("idle launch of %2d blocks: 100 kernels %.1f us; with 100 idle ones between %.1f (%.2f us each); those disabled %.1f / %.1f (%.2f us each; %d switched in %.0f us)\n",
                    blocks, ta, tb, (tb - ta) / 100, first, tc, (tc - ta) / 100, off, ts);
    }
    return 0;
}
