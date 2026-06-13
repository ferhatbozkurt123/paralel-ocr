#include "cuda_morphology.h"
#include <device_launch_parameters.h>
#include <algorithm>
#include <iostream>

// CUDA Kernel: Yayma (Dilation) - Komşuluktaki maksimum değeri bulur
__global__ void dilationKernel(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height, 
    int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        unsigned char maxVal = 0;

        // Pencere içinde tara
        for (int dy = -radius; dy <= radius; ++dy) {
            int ny = min(max(y + dy, 0), height - 1);
            for (int dx = -radius; dx <= radius; ++dx) {
                int nx = min(max(x + dx, 0), width - 1);
                unsigned char val = input[ny * width + nx];
                if (val > maxVal) {
                    maxVal = val;
                }
            }
        }
        output[y * width + x] = maxVal;
    }
}

// CUDA Kernel: Aşındırma (Erosion) - Komşuluktaki minimum değeri bulur
__global__ void erosionKernel(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height, 
    int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        unsigned char minVal = 255;

        // Pencere içinde tara
        for (int dy = -radius; dy <= radius; ++dy) {
            int ny = min(max(y + dy, 0), height - 1);
            for (int dx = -radius; dx <= radius; ++dx) {
                int nx = min(max(x + dx, 0), width - 1);
                unsigned char val = input[ny * width + nx];
                if (val < minVal) {
                    minVal = val;
                }
            }
        }
        output[y * width + x] = minVal;
    }
}

void CudaMorphology::dilate(const GpuImage& d_input, GpuImage& d_output, int elementSize) {
    int w = d_input.width;
    int h = d_input.height;
    int radius = elementSize / 2;

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((w + 15) / 16, (h + 15) / 16);

    dilationKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, 
        d_output.d_data, 
        w, 
        h, 
        radius
    );
    cudaDeviceSynchronize();
}

void CudaMorphology::erode(const GpuImage& d_input, GpuImage& d_output, int elementSize) {
    int w = d_input.width;
    int h = d_input.height;
    int radius = elementSize / 2;

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((w + 15) / 16, (h + 15) / 16);

    erosionKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, 
        d_output.d_data, 
        w, 
        h, 
        radius
    );
    cudaDeviceSynchronize();
}
