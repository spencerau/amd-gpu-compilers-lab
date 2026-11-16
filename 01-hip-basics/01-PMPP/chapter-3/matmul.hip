// Matrix Multiplication Kernel Code ported to HIP 

#include <iostream>
#include "../../../common/hip_check.hpp"


__global__
void MatrixMulKernel(float* M, float* N, float* P, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if ((row < width) && (col < width)) {
        float Pvalue = 0;
        for (int k = 0; k < width; ++k) {
            Pvalue += M[row*width + k] * N[k*width + col];
        }
        P[row*width + col] = Pvalue;
    }
}
void matMul(float* M_h, float* N_h, float* P_h, int width) {
    size_t size = width * width * sizeof(float);
    float *M_d, *N_d, *P_d;

    HIP_CHECK(hipMalloc(&M_d, size));
    HIP_CHECK(hipMalloc(&N_d, size));
    HIP_CHECK(hipMalloc(&P_d, size));

    HIP_CHECK(hipMemcpy(M_d, M_h, size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(N_d, N_h, size, hipMemcpyHostToDevice));

    dim3 dimGrid(ceil(width/16.0), ceil(width/16.0));
    dim3 dimBlock(16, 16);

    MatrixMulKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(P_h, P_d, size, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(M_d));
    HIP_CHECK(hipFree(N_d));
    HIP_CHECK(hipFree(P_d));
}

int main() {
    int width;
    std::cout << "Enter Matrix Width (size) ";
    std::cin >> width;

    float* M = (float*)malloc(width * width * sizeof(float));
    float* N = (float*)malloc(width * width * sizeof(float));
    float* P = (float*)malloc(width * width * sizeof(float));

    // fill in values for A and B
    for (int i = 0; i < width*width; ++i) {
        M[i] = 1.0f;
        N[i] = 2.0f;
    }

    matMul(M, N, P, width);

    for (int i = 0; i < width*width; ++i) {
        printf("P[%d] = %f\n", i, P[i]);
    }

    free(M);
    free(N);
    free(P);
}