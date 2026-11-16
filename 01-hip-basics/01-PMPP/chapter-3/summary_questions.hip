// Code Questions at the end of Chapter 3.5 - Summary, ported to HIP 

#include <__clang_hip_runtime_wrapper.h>
#include <iostream>
#include <vector>
#include <cmath>
#include "../../../common/hip_check.hpp"


enum class MulMode { Row, Col };


// kernel that has each thread produce one output matrix row
__global__
void MatrixMulRowKernel(float* M, float* N, float* P, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < width) {
        for (int col = 0; col < width; ++col) {
            float Pvalue = 0;
            for (int k = 0; k < width; ++k) {
                Pvalue += M[row*width + k] * N[k*width + col];
            }
            P[row*width + col] = Pvalue;
        }
    }
}

// kernel that has each thread produce one output matrix col
__global__
void MatrixMulColKernel(float* M, float* N, float* P, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < width) {
        for (int row = 0; row < width; ++row) {
            float Pvalue = 0;
            for (int k = 0; k < width; ++k) {
                Pvalue += M[row*width + k] * N[k*width + col];
            }
            P[row*width + col] = Pvalue;
        }
    }
}

// matrix vector multiplication kernel - one thread calcs an output vector (a) element
__global__
void MatrixVectorMulKernel(float* a, float* B, float* c, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < N) {
        float Pvalue = 0;
        for (int k = 0; k < N; ++k) {
            Pvalue += B[row*N + k] * c[k];
        }
        a[row] = Pvalue;
    }
}

// host stub for the matrix-vector multiply
void matVecMul(float* a_h, float* B_h, float* c_h, int N) {
    size_t matSize = N * N * sizeof(float);
    size_t vecSize = N * sizeof(float);
    float *a_d, *B_d, *c_d;

    HIP_CHECK(hipMalloc(&a_d, vecSize));
    HIP_CHECK(hipMalloc(&B_d, matSize));
    HIP_CHECK(hipMalloc(&c_d, vecSize));

    HIP_CHECK(hipMemcpy(B_d, B_h, matSize, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(c_d, c_h, vecSize, hipMemcpyHostToDevice));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    MatrixVectorMulKernel<<<blocks, threads>>>(a_d, B_d, c_d, N);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(a_h, a_d, vecSize, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(a_d));
    HIP_CHECK(hipFree(B_d));
    HIP_CHECK(hipFree(c_d));
}

void matMul(float* M_h, float* N_h, float* P_h, int width, MulMode mode) {
    size_t size = width * width * sizeof(float);
    float *M_d, *N_d, *P_d;

    HIP_CHECK(hipMalloc(&M_d, size));
    HIP_CHECK(hipMalloc(&N_d, size));
    HIP_CHECK(hipMalloc(&P_d, size));

    HIP_CHECK(hipMemcpy(M_d, M_h, size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(N_d, N_h, size, hipMemcpyHostToDevice));

    dim3 dimGrid(ceil(width/16.0), ceil(width/16.0));
    dim3 dimBlock(16, 16);

    switch (mode) {
        case MulMode::Row:
            MatrixMulRowKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
            break;
        case MulMode::Col:
            MatrixMulColKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
            break;
    }
    // MatrixMulKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(P_h, P_d, size, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(M_d));
    HIP_CHECK(hipFree(N_d));
    HIP_CHECK(hipFree(P_d));
}

// ---------------------------------------------------------------------------
// Test for the matrix-vector multiply.
// Expects you to write the host stub with this signature (from the question):
void matVecMul(float* a_h, float* B_h, float* c_h, int N);

// Compares GPU result against a CPU reference. Returns true on pass.
bool testMatVecMul(int N) {
    std::vector<float> B(N * N), c(N), a(N), expected(N);

    // Small, non-uniform integer values: every row and every c[j] differs,
    // so swapped/wrong indexing shows up, and float sums stay exact.
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            B[i*N + j] = (float)((i + 2*j) % 7);
        }
        c[i] = (float)((i % 5) - 2);
    }

    // Sentinel so elements the kernel never writes are obvious.
    for (int i = 0; i < N; ++i) a[i] = -12345.0f;

    // CPU reference
    for (int i = 0; i < N; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) sum += B[i*N + j] * c[j];
        expected[i] = sum;
    }

    matVecMul(a.data(), B.data(), c.data(), N);

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        if (std::fabs(a[i] - expected[i]) > 1e-3f) {
            if (errors < 10) {
                printf("  mismatch a[%d]: got %f, expected %f\n", i, a[i], expected[i]);
            }
            ++errors;
        }
    }

    printf("matVecMul N=%-5d %s", N, errors ? "FAIL" : "PASS");
    if (errors) printf(" (%d / %d wrong)", errors, N);
    printf("\n");
    return errors == 0;
}

// Runs several sizes, including ones that aren't a multiple of the block size.
void runMatVecTests() {
    int sizes[] = {1, 3, 7, 16, 100, 257, 1000};
    int failed = 0;
    for (int N : sizes) failed += !testMatVecMul(N);
    printf("%s\n", failed ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
}
// ---------------------------------------------------------------------------

int main() {
    runMatVecTests();
}

// int main() {
//     int width;
//     std::cout << "Enter Matrix Width (size) ";
//     std::cin >> width;

//     float* M = (float*)malloc(width * width * sizeof(float));
//     float* N = (float*)malloc(width * width * sizeof(float));
//     float* P = (float*)malloc(width * width * sizeof(float));

//     // fill in values for A and B
//     for (int i = 0; i < width*width; ++i) {
//         M[i] = 1.0f;
//         N[i] = 2.0f;
//     }

//     matMul(M, N, P, width, MulMode::Col);

//     for (int i = 0; i < width*width; ++i) {
//         printf("P[%d] = %f\n", i, P[i]);
//     }

//     free(M);
//     free(N);
//     free(P);
// }