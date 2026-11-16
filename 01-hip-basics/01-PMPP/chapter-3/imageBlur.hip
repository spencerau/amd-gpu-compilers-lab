// Image Blur Kernel Code ported to HIP 

#include <__clang_hip_runtime_wrapper.h>
#include <iostream>
#include "../../../common/hip_check.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../../../common/third_party/stb_image.h"
#include "../../../common/third_party/stb_image_write.h"


#define CHANNELS 1
#define BLUR_SIZE 3     // 7x7 patches


__global__
void blurKernel(unsigned char* in, unsigned char* out, int w, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < w && row < h) {
        int pixVal = 0;
        int pixels = 0;

        // get average of the surrounding BLUR_SIZE x BLUR_SIZE box
        for (int blurRow =- BLUR_SIZE; blurRow < BLUR_SIZE+1; ++blurRow) {
            for (int blurCol =- BLUR_SIZE; blurCol < BLUR_SIZE+1; ++blurCol) {
                int curRow = row + blurRow;
                int curCol = col + blurCol;

                // verify we have valid image pixel
                if (curRow >= 0 && curRow < h && curCol >= 0 && curCol < w) {
                    pixVal += in[curRow*w + curCol];
                    ++pixels; // keep track of number of pixels in avg
                }
            }
        }
        // write our new pixel value out
        out[row*w + col] = (unsigned char)((float)pixVal/pixels);
    }
}

void imageBlur(unsigned char* Pout_h, unsigned char* Pin_h, int width, int height) {
    // int size = n * sizeof(float);
    unsigned char *Pin_d, *Pout_d;

    int size = width * height;

    HIP_CHECK(hipMalloc(&Pin_d, CHANNELS*size));
    HIP_CHECK(hipMalloc(&Pout_d, size));

    HIP_CHECK(hipMemcpy(Pin_d, Pin_h, CHANNELS*size, hipMemcpyHostToDevice));

    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0));
    dim3 dimBlock(16, 16);

    blurKernel<<<dimGrid, dimBlock>>>(Pin_d, Pout_d, width, height);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(Pout_h, Pout_d, size, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(Pin_d));
    HIP_CHECK(hipFree(Pout_d));
}

int main() {
    // int width = 8;
    // int height = 4;
    // int total = width*height;

    // unsigned char* Pin_h = (unsigned char*)malloc(CHANNELS*total*sizeof(unsigned char));
    // unsigned char* Pout_h = (unsigned char*)malloc(total*sizeof(unsigned char));

    // repeating solid colors so every gray value is easy to check
    // const unsigned char colors[5][CHANNELS] = {
    //     {255,   0,   0},  // red   -> 53
    //     {  0, 255,   0},  // green -> 181
    //     {  0,   0, 255},  // blue  -> 17
    //     {255, 255, 255},  // white -> 252
    //     {  0,   0,   0},  // black -> 0
    // };
    // for (int i = 0; i < total; ++i) {
    //     for (int c = 0; c < CHANNELS; ++c) {
    //         Pin_h[i*CHANNELS + c] = colors[i % 5][c];
    //     }
    // }
    
    int width, height, channelsInFile;

    unsigned char* Pin_h = stbi_load("assets/cat_grayscaled.png", &width, &height, &channelsInFile, CHANNELS);
    if (Pin_h == NULL) {
        printf("couldn't load image: %s\n", stbi_failure_reason());
        return 1;
    }
    printf("loaded %d x %d image\n", width, height);

    int total = width * height;

    unsigned char* Pout_h = (unsigned char*)malloc(CHANNELS*total*sizeof(unsigned char));

    imageBlur(Pout_h, Pin_h, width, height);

    stbi_write_png("assets/cat_blurred.png", width, height, 1, Pout_h, width);

    free(Pout_h);
    free(Pin_h);
}