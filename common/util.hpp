#pragma once
// Small helpers shared by kernels and launchers.

#include <hip/hip_runtime.h>

// a / b rounded up, for positive a and b: how many chunks of size b cover a.
// Integer math only: no float rounding, and no int/int truncation trap
// (std::ceil(a / b) on ints rounds down before ceil ever sees it).
// __host__ __device__ so launchers and kernels can both call it.
//   ceilDiv(1000003, 256) == 3907     ceilDiv(1024, 256) == 4
constexpr __host__ __device__ int ceilDiv(int a, int b) {
    return (a + b - 1) / b;
}
