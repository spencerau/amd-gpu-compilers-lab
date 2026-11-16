// Grayscale Conversion Kernel Code ported to HIP 

#include <iostream>
#include "../../../common/hip_check.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../../../common/third_party/stb_image.h"
#include "../../../common/third_party/stb_image_write.h"


#define CHANNELS 3

// the input image is encoded as unsigned chars [0, 255]
// each pixel is 3 consecutive chars for the 3 channels (RGB)
__global__
void grayscaleKernel(unsigned char* Pout, 
                                unsigned char* Pin,
                                int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col < width && row < height) {
        // get 1D offset for the grayscale image
        int grayOffset = row*width + col;
        // one can think of the RGB image having CHANNEL times more col
        // than the gray scale image
        int rgbOffset = grayOffset * CHANNELS; // 1D row major idx

        unsigned char r = Pin[rgbOffset    ]; // red value,   0 byte offset
        unsigned char g = Pin[rgbOffset + 1]; // green value, 1 byte offset
        unsigned char b = Pin[rgbOffset + 2]; // blue value,  2 byte offset

        // perform rescaling and store it
        // multiply by floating point constants
        Pout[grayOffset] = (unsigned char) (0.21f*r + 0.71f*g + 0.07f*b);
    }
}

void colorToGrayscale(unsigned char* Pout_h, unsigned char* Pin_h, int width, int height) {
    // int size = n * sizeof(float);
    unsigned char *Pin_d, *Pout_d;

    int size = width * height;

    HIP_CHECK(hipMalloc(&Pin_d, CHANNELS*size));
    HIP_CHECK(hipMalloc(&Pout_d, size));

    HIP_CHECK(hipMemcpy(Pin_d, Pin_h, CHANNELS*size, hipMemcpyHostToDevice));
    // HIP_CHECK(hipMemcpy(Pout_d, Pout_h, size, hipMemcpyHostToDevice));

    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0));
    dim3 dimBlock(16, 16);

    grayscaleKernel<<<dimGrid, dimBlock>>>(Pout_d, Pin_d, width, height);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(Pout_h, Pout_d, size, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(Pin_d));
    HIP_CHECK(hipFree(Pout_d));
}

// print the gray image (if small) and count pixels that don't match the test pattern
int checkGrayscale(const unsigned char* Pout_h, int width, int height) {
    // same order as `colors` in main: red, green, blue, white, black
    const unsigned char expected[5] = {53, 181, 17, 252, 0};
    bool print = width <= 16 && height <= 16;
    int wrong = 0;

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            int i = row*width + col;
            bool ok = Pout_h[i] == expected[i % 5];
            if (!ok) ++wrong;
            if (print) printf("%4d%c", Pout_h[i], ok ? ' ' : '!');
        }
        if (print) printf("\n");
    }
    printf("%d of %d pixels wrong\n", wrong, width*height);
    return wrong;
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

    unsigned char* Pin_h = stbi_load("assets/cat.jpg", &width, &height, &channelsInFile, CHANNELS);
    if (Pin_h == NULL) {
        printf("couldn't load image: %s\n", stbi_failure_reason());
        return 1;
    }
    printf("loaded %d x %d image\n", width, height);

    int total = width * height;

    unsigned char* Pout_h = (unsigned char*)malloc(total*sizeof(unsigned char));

    colorToGrayscale(Pout_h, Pin_h, width, height);

    stbi_write_png("assets/cat_grayscaled.png", width, height, 1, Pout_h, width);

    // int wrong = checkGrayscale(Pout_h, width, height);

    free(Pout_h);
    free(Pin_h);

    // return wrong != 0;

}