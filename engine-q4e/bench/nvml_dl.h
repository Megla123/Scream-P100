// nvml_dl.h (1 Jan 2027): the clock and the watts of a card through libnvidia-ml.so.1, opened at run time (the CUDA toolkit in WSL has no nvml.h)
#pragma once
#include <dlfcn.h>
struct NvmlDl {
    void* dev = nullptr;
    int (*clk)(void*, int, unsigned*) = nullptr;
    int (*pow)(void*, unsigned*) = nullptr;
    bool open(const char* bus) {
        void* l = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!l) return false;
        auto init = (int (*)()) dlsym(l, "nvmlInit_v2");
        auto get = (int (*)(const char*, void**)) dlsym(l, "nvmlDeviceGetHandleByPciBusId_v2");
        clk = (int (*)(void*, int, unsigned*)) dlsym(l, "nvmlDeviceGetClockInfo");
        pow = (int (*)(void*, unsigned*)) dlsym(l, "nvmlDeviceGetPowerUsage");
        return init && get && clk && pow && init() == 0 && get(bus, &dev) == 0;
    }
    double mhz() const {   // NVML_CLOCK_SM = 1
        unsigned c = 0;
        if (dev) clk(dev, 1, &c);
        return c;
    }
    double watts() const {
        unsigned w = 0;
        if (dev) pow(dev, &w);
        return w * 1e-3;
    }
};
