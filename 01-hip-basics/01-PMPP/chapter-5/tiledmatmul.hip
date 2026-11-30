#include <__clang_hip_runtime_wrapper.h>
#include <iostream>
#include "../../../common/hip_check.hpp"


#define TILE_WIDTH 32

__global__
void matrixMulKernel(float *M, float* N, float* P, int Width) {

    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // identify row and col of the P (output) element to work on
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    // loop over the M and N tiles required to compute P element
    float Pvalue = 0;
    for (int ph = 0; ph < ceil(Width/(float)TILE_WIDTH); ++ph) {
        // collaborative loading of M and N tiles in shared memory
        // added boundary checks for read/load access
        if ((Row < Width) && (ph*TILE_WIDTH + tx) < Width)
            Mds[ty][tx] = M[Row*Width + ph*TILE_WIDTH + tx];
        else Mds[ty][tx] = 0.0f;

        if ((ph*TILE_WIDTH + ty) < Width && Col < Width)
            Nds[ty][tx] = N[(ph*TILE_WIDTH + ty) * Width + Col];
        else Nds[ty][tx] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            Pvalue += Mds[ty][k] * Nds[k][tx];
        }
        __syncthreads();
    }
    // boundary check for write access
    if ((Row < Width) && (Col < Width))
        P[Row*Width + Col] = Pvalue;
}


__global__
void rectMatrixMulKernel(float* M, float* N, float* P, 
                        unsigned int j, unsigned int k, unsigned int l) {

    // M is j x k
    // N is k x l
    // P is j x l

    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // identify row and col of the P (output) element to work on
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    // loop over the M and N tiles required to compute P element
    float Pvalue = 0;
    // ph = phase, # of phases depends on k or the inner dim
    for (int ph = 0; ph < ceil(k/(float)TILE_WIDTH); ++ph) {
        // collaborative loading of M and N tiles in shared memory
        // added boundary checks for read/load access
        if ((Row < j) && (ph*TILE_WIDTH + tx) < k)
            Mds[ty][tx] = M[Row*k + ph*TILE_WIDTH + tx];
        else Mds[ty][tx] = 0.0f;

        if ((ph*TILE_WIDTH + ty) < k && Col < l)
            Nds[ty][tx] = N[(ph*TILE_WIDTH + ty) * l + Col];
        else Nds[ty][tx] = 0.0f;

        __syncthreads();

        for (int x = 0; x < TILE_WIDTH; ++x) {
            Pvalue += Mds[ty][x] * Nds[x][tx];
        }
        __syncthreads();
    }
    // boundary check for write access
    if ((Row < j) && (Col < l))
        P[Row*l + Col] = Pvalue;
}

// launched like:
// size_t size = ...;
// tiledMatMulDynSmem <<< dimGrid, dimBlock, size >>>
//      (Md, Nd, Pd, Width, size/2, size/2);
__global__
void tiledMatMulDynSmem(float *M, float* N, float* P, int Width,
                        unsigned Mds_sz, unsigned Nds_sz) {

    extern __shared__ char Mds_Nds[];

    float *Mds = (float *)Mds_Nds;
    float *Nds = (float *)(Mds_Nds + Mds_sz);

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // identify row and col of the P (output) element to work on
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    // loop over the M and N tiles required to compute P element
    float Pvalue = 0;
    for (int ph = 0; ph < ceil(Width/(float)TILE_WIDTH); ++ph) {
        // collaborative loading of M and N tiles in shared memory
        // added boundary checks for read/load access
        if ((Row < Width) && (ph*TILE_WIDTH + tx) < Width)
            Mds[ty*TILE_WIDTH + tx] = M[Row*Width + ph*TILE_WIDTH + tx];
        else Mds[ty*TILE_WIDTH + tx] = 0.0f;

        if ((ph*TILE_WIDTH + ty) < Width && Col < Width)
            Nds[ty*TILE_WIDTH + tx] = N[(ph*TILE_WIDTH + ty) * Width + Col];
        else Nds[ty*TILE_WIDTH + tx] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            Pvalue += Mds[ty*TILE_WIDTH + k] * Nds[k*TILE_WIDTH + tx];
        }
        __syncthreads();
    }
    // boundary check for write access
    if ((Row < Width) && (Col < Width))
        P[Row*Width + Col] = Pvalue;
}

