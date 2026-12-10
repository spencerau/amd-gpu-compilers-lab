#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#include "hip_check.hpp"
#include "device_info.hpp"

// Run fn() `warmup` times untimed, then return the median of `iters` timed runs, in ms.
// Exits if a launch in fn() failed: a kernel that never ran would time as near zero.
template <typename F>
float bench_ms(F fn, int warmup = 5, int iters = 50) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; i++) {
        HIP_CHECK(hipEventRecord(start));
        fn();
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&times[i], start, stop));
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    std::nth_element(times.begin(), times.begin() + iters / 2, times.end());
    return times[iters / 2];
}

// Print time, GB/s and its % of the device's peak bandwidth, and TFLOP/s if
// flops is given.
inline void report(const char* name, float ms, double bytes, double flops = 0) {
    static const double peak = peakBandwidthGBs();  // looked up once, on first call
    double gbs = bytes / (ms * 1e6);
    printf("%-24s %8.3f ms  %8.1f GB/s (%3.0f%% of peak)", name, ms, gbs, 100.0 * gbs / peak);
    if (flops > 0) printf("  %8.2f TFLOP/s", flops / (ms * 1e9));
    printf("\n");
}
