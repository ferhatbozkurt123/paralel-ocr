#include "cuda_sobel_filter.h"
#include <device_launch_parameters.h>
#include <cmath>
#include <iostream>

// CUDA Kernel: Shared Memory kullanan 2D Sobel Filtresi
__global__ void sobelSharedKernel(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height
) {
    // 16x16 thread bloğu için 1px halo (sınır) eklenmiş 18x18 paylaşımlı bellek
    __shared__ unsigned char smem[18][18];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;

    // 1. Paylaşımlı belleğe (shared memory) verileri yükle
    // Her thread kendi pikselini yükler
    if (x < width && y < height) {
        smem[ty + 1][tx + 1] = input[y * width + x];
    } else {
        smem[ty + 1][tx + 1] = 0;
    }

    // Sol sınır (halo) yükleme
    if (tx == 0) {
        int leftX = max(0, x - 1);
        smem[ty + 1][0] = input[y * width + leftX];
        
        // Sol üst köşe
        if (ty == 0) {
            int upY = max(0, y - 1);
            smem[0][0] = input[upY * width + leftX];
        }
        // Sol alt köşe
        if (ty == blockDim.y - 1 || y == height - 1) {
            int downY = min(height - 1, y + 1);
            smem[blockDim.y + 1][0] = input[downY * width + leftX];
        }
    }

    // Sağ sınır (halo) yükleme
    if (tx == blockDim.x - 1 || x == width - 1) {
        int rightX = min(width - 1, x + 1);
        smem[ty + 1][blockDim.x + 1] = input[y * width + rightX];

        // Sağ üst köşe
        if (ty == 0) {
            int upY = max(0, y - 1);
            smem[0][blockDim.x + 1] = input[upY * width + rightX];
        }
        // Sağ alt köşe
        if (ty == blockDim.y - 1 || y == height - 1) {
            int downY = min(height - 1, y + 1);
            smem[blockDim.y + 1][blockDim.x + 1] = input[downY * width + rightX];
        }
    }

    // Üst sınır (halo) yükleme
    if (ty == 0) {
        int upY = max(0, y - 1);
        smem[0][tx + 1] = input[upY * width + x];
    }

    // Alt sınır (halo) yükleme
    if (ty == blockDim.y - 1 || y == height - 1) {
        int downY = min(height - 1, y + 1);
        smem[blockDim.y + 1][tx + 1] = input[downY * width + x];
    }

    __syncthreads(); // Tüm piksellerin yüklenmesini bekle

    // 2. Sobel Gradyan hesaplama
    if (x < width && y < height) {
        // Yatay gradyan maskesi (Gx)
        // [ -1  0  1 ]
        // [ -2  0  2 ]
        // [ -1  0  1 ]
        int Gx = -smem[ty][tx] - 2 * smem[ty + 1][tx] - smem[ty + 2][tx]
                 + smem[ty][tx + 2] + 2 * smem[ty + 1][tx + 2] + smem[ty + 2][tx + 2];

        // Dikey gradyan maskesi (Gy)
        // [ -1 -2 -1 ]
        // [  0  0  0 ]
        // [  1  2  1 ]
        int Gy = -smem[ty][tx] - 2 * smem[ty][tx + 1] - smem[ty][tx + 2]
                 + smem[ty + 2][tx] + 2 * smem[ty + 2][tx + 1] + smem[ty + 2][tx + 2];

        // Gradyan büyüklüğü hesabı
        float magnitude = sqrtf(static_cast<float>(Gx * Gx + Gy * Gy));

        int idx = y * width + x;
        output[idx] = (magnitude > 255.0f) ? 255 : static_cast<unsigned char>(magnitude);
    }
}

void CudaSobelFilter::applySobelFilter(
    const GpuImage& d_input,
    GpuImage& d_output
) {
    int w = d_input.width;
    int h = d_input.height;

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((w + 15) / 16, (h + 15) / 16);

    sobelSharedKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, 
        d_output.d_data, 
        w, 
        h
    );
    cudaDeviceSynchronize();
}
