#include "common/all.hpp"
#include "kernel.hpp"

#include <vector>
#include <array>


void saxpyCPU(float a, const float* X, float* Y, int n) {
    for (int i = 0; i < n; i++) {
        Y[i] = a * X[i] + Y[i];
    }
}

bool checkSize(int size) {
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

void run(float a, int n) {

    if (checkSize(n)) return;

    std::vector<float> X(n), Y_CPU(n), Y_GPU(n);
    // fill_random(ptr, count, lo, hi, seed): seed is last, so lo and hi must be given too
    fill_random(X.data(), n, -1.0f, 1.0f, 1);
    fill_random(Y_CPU.data(), n, -1.0f, 1.0f, 2);
    fill_random(Y_GPU.data(), n, -1.0f, 1.0f, 2);

    saxpyCPU(a, X.data(), Y_CPU.data(), n);

    size_t size = n * sizeof(float);
    float *X_d, *Y_d;

    HIP_CHECK(hipMalloc(&X_d, size));
    HIP_CHECK(hipMalloc(&Y_d, size));

    HIP_CHECK(hipMemcpy(X_d, X.data(), size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(Y_d, Y_GPU.data(), size, hipMemcpyHostToDevice));

    // correctness launch to verify against CPU result
    launchSAXPY(a, X_d, Y_d, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(Y_GPU.data(), Y_d, size, hipMemcpyDeviceToHost));
    check_close("SAXPY", Y_CPU.data(), Y_GPU.data(), n);

    // timing launch; Y_d is going to have iffy data due to subsequent launches
    float ms_saxpy = bench_ms([&] { launchSAXPY(a, X_d, Y_d, n); });
    double bytes = 3.0 * n * sizeof(float);
    report("SAXPY", ms_saxpy, bytes);

    HIP_CHECK(hipFree(X_d));
    HIP_CHECK(hipFree(Y_d));
}

int main() {
    printDeviceInfo();
    std::array<float, 6> a_values = {-3, -2.5, 0, 1, 1.5, 3};
    // 1 << 26 seems to crash on the 7900 XTX possibly due to power delivery issues
    std::array<size_t, 4> size_values = {1, 100, 256, 1 << 26};
    for (float a : a_values) {
        for (size_t size: size_values) {
            printf("Running a = %f with size = %zu\n", a, size);
            run(a, size);
        }
    }
}