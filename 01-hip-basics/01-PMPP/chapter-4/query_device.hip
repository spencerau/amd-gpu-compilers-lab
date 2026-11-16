#include "../../../common/hip_check.hpp"
#include <iostream>

int main() {
    int devCount;
    HIP_CHECK(hipGetDeviceCount(&devCount));

    std::cout << "Device Count: " << devCount << '\n';

    hipDeviceProp_t devProp;

    for (int i = 0; i < devCount; i++) {
        HIP_CHECK(hipGetDeviceProperties(&devProp, i));
        // TODO: print the properties you care about

        printf("Max Threads per Block: %d\n", devProp.maxThreadsPerBlock);

        // printf("Maximum Cluster Size: %d\n", devProp.)

        printf("Total number of SM's: %d\n", devProp.multiProcessorCount);

        printf("Clock Rate: %d\n", devProp.clockRate);

        printf("Max Threads for x dim: %d\n", devProp.maxThreadsDim[0]);
        printf("Max Threads for y dim: %d\n", devProp.maxThreadsDim[1]);
        printf("Max Threads for z dim: %d\n", devProp.maxThreadsDim[2]);

        printf("Max num blocks for x dim: %d\n", devProp.maxGridSize[0]);
        printf("Max num blocks for y dim: %d\n", devProp.maxGridSize[1]);
        printf("Max num blocks for z dim: %d\n", devProp.maxGridSize[2]);

        printf("Num of registers per Block: %d\n", devProp.regsPerBlock);
        printf("Num of registers per SM: %d\n", devProp.regsPerMultiprocessor);

        printf("Size of warps: %d\n", devProp.warpSize);
    }


    return 0;
}