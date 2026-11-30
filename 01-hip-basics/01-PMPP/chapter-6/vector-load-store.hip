#include <iostream>
#include "../../../common/hip_check.hpp"

// need to add boundary checks as exercise

__global__
void vecadd_kernel(float* x, float* y, float* z, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    // ptr to x and y arrays are cast as float4 datatype before being dereferenced
    // to load a chunk of 4 floating point values
    // when a ptr to float4 is deref, compiler converts access to a vector load or store
    // that accesses the entire 16 B object
    float4 x4 = ((float4 *)x)[i];
    float4 y4 = ((float4 *)y)[i];
    float4 z4;

    z4.x = x4.x + y4.x;
    z4.y = x4.y + y4.y;
    z4.z = x4.z + y4.z;
    z4.w = x4.w + y4.w;
    ((float4 *)z)[i] = z4;
}