#pragma once

#include <hip/hip_runtime.h>
#include "common/util.hpp"


inline bool checkSizeKernel(int size) {
    if (size < 0) {
        fprintf(stderr, "process: invalid n = %d\n", size); 
        return true;
    }
    if (size == 0) {
        printf("process: n = 0, nothing to do\n");
        return true;
    }
    else return false;
}

// keep X as read only
static __global__ 
void saxpyKernel(float a, const float* X, float* Y, int n) {
    // unique identifier for the specific thread & block combo
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        Y[i] = a * X[i] + Y[i];
    }
}
inline void launchSAXPY(float a, const float* X, float* Y, int n) {
    if (checkSizeKernel(n)) return;
    dim3 blockSize(256);
    dim3 gridSize = ceilDiv(n, blockSize.x);
    saxpyKernel<<<gridSize, blockSize>>>(a, X, Y, n);
}

