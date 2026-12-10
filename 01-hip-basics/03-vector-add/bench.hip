#include "common/all.hpp"
#include "kernel.hpp"

#include <vector>


void vecAddCPU(float* A, float* B, float* C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

void run(int n) {
    printf("\nn = %d\n", n);
    // host arrays: n floats each, all starting at 0
    std::vector<float> A(n), B(n), C_ref(n), C_gpu(n);

    // fill_random(ptr, count, lo, hi, seed): seed is last, so lo and hi must be given too
    fill_random(A.data(), n, -1.0f, 1.0f, 1);
    fill_random(B.data(), n, -1.0f, 1.0f, 2);

    vecAddCPU(A.data(), B.data(), C_ref.data(), n);

    int size = n * sizeof(float);
    float *A_d, *B_d, *C_naive_d, *C_float4_d;

    HIP_CHECK(hipMalloc(&A_d, size));
    HIP_CHECK(hipMalloc(&B_d, size));
    HIP_CHECK(hipMalloc(&C_naive_d, size));
    HIP_CHECK(hipMalloc(&C_float4_d, size));

    HIP_CHECK(hipMemcpy(A_d, A.data(), size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(B_d, B.data(), size, hipMemcpyHostToDevice));

    float ms_naive = bench_ms([&] { launchNaiveVecAdd(A_d, B_d, C_naive_d, n); });
    HIP_CHECK(hipGetLastError());

    float ms_float4 = bench_ms([&] { launchFloat4VecAdd(A_d, B_d, C_float4_d, n); });
    HIP_CHECK(hipGetLastError());

    double bytes = 3.0 * n * sizeof(float);
    
    // naive vector add
    HIP_CHECK(hipMemcpy(C_gpu.data(), C_naive_d, size, hipMemcpyDeviceToHost));
    check_close("naive", C_ref.data(), C_gpu.data(), n);
    report("naive", ms_naive, bytes);
    // printf("\n");

    // vector load/store vector add
    HIP_CHECK(hipMemcpy(C_gpu.data(), C_float4_d, size, hipMemcpyDeviceToHost));
    check_close("float4", C_ref.data(), C_gpu.data(), n);
    report("float4", ms_float4, bytes);
    // printf("\n");

    // Free device vectors
    HIP_CHECK(hipFree(A_d));
    HIP_CHECK(hipFree(B_d));
    HIP_CHECK(hipFree(C_naive_d));
    HIP_CHECK(hipFree(C_float4_d));
}

int main() {
    printDeviceInfo();
    run(1000003);    // odd size: exercises the float4 tail
    run(1 << 26);    // big size: for timing - 2^26 = 67,108,864
}