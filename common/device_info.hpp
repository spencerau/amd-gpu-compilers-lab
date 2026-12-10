#pragma once
// What GPU is this program running on? Name, VRAM, and peak memory bandwidth
// of the current device (the one HIP_VISIBLE_DEVICES / run.sh selected).

#include <hip/hip_runtime.h>
#include <cstdio>
#include "hip_check.hpp"

// Theoretical peak DRAM bandwidth of the current device, in GB/s (1e9 bytes/s).
//   peak = memory clock * transfers per clock * bus width in bytes
// HIP reports the memory clock in kHz and the bus width in bits. GDDR6 (all
// three RDNA cards here) moves 16 transfers per reported clock, which matches
// AMD's specs: R9700 ~644, 7900 XTX ~960, 6900 XT ~512 GB/s. HBM cards
// (Instinct MI-series) would need 2 here instead of 16.
inline double peakBandwidthGBs() {
    int dev, clock_khz, bus_bits;
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeMemoryClockRate, dev));
    HIP_CHECK(hipDeviceGetAttribute(&bus_bits, hipDeviceAttributeMemoryBusWidth, dev));
    const double transfers_per_clock = 16.0;  // GDDR6
    return clock_khz * 1e3 * transfers_per_clock * (bus_bits / 8.0) / 1e9;
}

// Print a header describing the current device, e.g.
//   AMD Radeon AI PRO R9700 (gfx1201)
//     32 CUs, wave32, 31.9 GiB VRAM (31.8 GiB free), peak bandwidth 644 GB/s
inline void printDeviceInfo() {
    int dev;
    HIP_CHECK(hipGetDevice(&dev));
    hipDeviceProp_t p;
    HIP_CHECK(hipGetDeviceProperties(&p, dev));
    size_t free_b, total_b;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    const double gib = 1024.0 * 1024.0 * 1024.0;
    printf("%s (%s)\n", p.name, p.gcnArchName);
    printf("  %d CUs, wave%d, %.1f GiB VRAM (%.1f GiB free), peak bandwidth %.0f GB/s\n",
           p.multiProcessorCount, p.warpSize, total_b / gib, free_b / gib,
           peakBandwidthGBs());
}
