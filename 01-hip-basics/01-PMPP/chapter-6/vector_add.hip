// PMPP Ch 6 Question 4
// Vector Addition Kernel with vector loads/stores and handles boundary conditions

#include <iostream>
#include "../../../common/hip_check.hpp"


__global__
void vecadd_kernel(float* x, float* y, float* z, int N) {

    // ptr to x and y arrays are cast as float4 datatype before being dereferenced
    // to load a chunk of 4 floating point values
    // when a ptr to float4 is deref, compiler converts access to a vector load or store
    // that accesses the entire 16 B object

    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // need to check 3 groups/possibilities

    // if (group 1 condition) {
    // // float4 load, add, store (your existing lines 29–37)
    // }
    // else if (group 3 condition) {
    //     // nothing to do
    // }
    // else {
    //     // group 2: scalar loop over the 4 indices, skipping any >= N
    // }

    // base is the index of the first float this thread handles
    int base = i * 4;

    // group 1: all 4 indices are in range, just need to check last one
    if (base + 3 < N) {
        float4 x4 = ((float4 *)x)[i];
        float4 y4 = ((float4 *)y)[i];
        float4 z4;

        z4.x = x4.x + y4.x;
        z4.y = x4.y + y4.y;
        z4.z = x4.z + y4.z;
        z4.w = x4.w + y4.w;
        ((float4 *)z)[i] = z4;

    // group 3: nothing in range
    } else if (base >= N) {
        // do nothing

    // group 2: some indices are in range; need to use regular scalar loads
    // vectorized "main body" and a scalar tail/remainder
    } else {
        for (int k = 2; k >= 0; k--) {
            if (base + k < N) {
                int index = base + k;
                z[index]= x[index] + y[index];
            }
        }
    }
}