#include <iostream>
#include "../../../common/hip_check.hpp"


#define TILE_WIDTH 32

__global__
void matmul_corner_kernel(float *M, float* N, float* P, int Width) {

    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // identify row and col of the P (output) element to work on
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    // loop over the M and N tiles required to compute P element
    float Pvalue = 0;
    for (int phase = 0; phase < ceil(Width/(float)TILE_WIDTH); ++phase) {
        // collaborative loading of M and N tiles in shared memory
        // added boundary checks for read/load access
        if ((Row < Width) && (phase*TILE_WIDTH + tx) < Width)
            // M[row][col] -> M[width*row + col]
            Mds[ty][tx] = M[Row*Width + phase*TILE_WIDTH + tx];
        else Mds[ty][tx] = 0.0f;

        // boundary check has this form
        // if (r < Width && c < Width) load element (r, c)
        // else                        write 0

        // N[row][col] -> N[width*col + row]
        // ORIGINAL TILED MATMUL:
            // row of N = phase*TILE_WIDTH + ty
            // col of N = bx*TILE_WIDTH + tx
        // corner turning swaps ONLY tx and ty
        // so corner turning gives:
            // corner-turned row of N = phase*TILE_WIDTH + tx
            // corner-turned col of N = bx*TILE_WIDTH + ty
            // N[(bx*TILE_WIDTH + ty) * Width + (phase*TILE_WIDTH + tx)]
        // also need to change Nds load to Nds[tx][ty]

        if ((phase*TILE_WIDTH + tx) < Width && (bx*TILE_WIDTH + ty) < Width)
            Nds[tx][ty] = N[(bx*TILE_WIDTH + ty) * Width + (phase*TILE_WIDTH + tx)];
        else Nds[tx][ty] = 0.0f;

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

