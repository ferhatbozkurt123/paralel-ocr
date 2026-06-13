#include "cuda_otsu_binarizer.h"
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>

// 1. CUDA Kernel: Paralel Histogram Hesaplama (Shared Memory + Atomics)
__global__ void histogramSharedKernel(
    const unsigned char* input, 
    unsigned int* histogram, 
    int width, 
    int height
) {
    // Her thread bloğunun kendi lokal histogramı (shared memory'de)
    __shared__ unsigned int privateHist[256];

    // Thread index
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Shared histogramı sıfırla
    int localId = ty * blockDim.x + tx;
    if (localId < 256) {
        privateHist[localId] = 0;
    }
    __syncthreads();

    // Global koordinat hesaplama
    int x = bx * blockDim.x + tx;
    int y = by * blockDim.y + ty;

    if (x < width && y < height) {
        int idx = y * width + x;
        unsigned char val = input[idx];
        
        // Blok içi paylaşımlı bellekte güvenli atomik arttırma
        atomicAdd(&privateHist[val], 1);
    }
    __syncthreads();

    // Blok lokal histogramını global histogram matrisine birleştir
    if (localId < 256) {
        atomicAdd(&histogram[localId], privateHist[localId]);
    }
}

// 2. CUDA Kernel: Global Eşik Uygulama (Binarization)
__global__ void otsuThresholdKernel(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height, 
    int threshold
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = (input[idx] >= threshold) ? 255 : 0;
    }
}

void CudaOtsuBinarizer::computeHistogram(
    const unsigned char* d_input,
    unsigned int* d_histogram,
    int width,
    int height
) {
    // Önce çıktı dizisini GPU'da sıfırlayalım
    cudaMemset(d_histogram, 0, 256 * sizeof(unsigned int));

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((width + 15) / 16, (height + 15) / 16);

    histogramSharedKernel<<<numBlocks, threadsPerBlock>>>(
        d_input, 
        d_histogram, 
        width, 
        height
    );
    cudaDeviceSynchronize();
}

int CudaOtsuBinarizer::applyOtsuBinarization(
    const GpuImage& d_input,
    GpuImage& d_output
) {
    int w = d_input.width;
    int h = d_input.height;
    int totalPixels = w * h;

    // 1. GPU'da histogram dizisi ayır ve hesapla
    unsigned int* d_hist;
    cudaMalloc(&d_hist, 256 * sizeof(unsigned int));
    computeHistogram(d_input.d_data, d_hist, w, h);

    // 2. Histogramı CPU belleğine indir
    std::vector<unsigned int> hostHist(256);
    cudaMemcpy(hostHist.data(), d_hist, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_hist);

    // 3. CPU üzerinde Otsu Eşik Değerini Hesapla (O(256) karmaşıklıkta)
    double sum = 0;
    for (int i = 0; i < 256; ++i) {
        sum += i * hostHist[i];
    }

    double sumB = 0;
    int wB = 0;
    int wF = 0;

    double varMax = 0;
    int threshold = 0;

    for (int t = 0; t < 256; ++t) {
        wB += hostHist[t];               // Arka plan (Background) ağırlığı
        if (wB == 0) continue;

        wF = totalPixels - wB;           // Ön plan (Foreground) ağırlığı
        if (wF == 0) break;

        sumB += static_cast<double>(t * hostHist[t]);

        double mB = sumB / wB;           // Arka plan ortalaması
        double mF = (sum - sumB) / wF;   // Ön plan ortalaması

        // Sınıflar arası varyans hesabı
        double varBetween = static_cast<double>(wB) * static_cast<double>(wF) * (mB - mF) * (mB - mF);

        if (varBetween > varMax) {
            varMax = varBetween;
            threshold = t;
        }
    }

    // 4. Hesaplanan optimum eşik ile binarizasyon kernelini çalıştır
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((w + 15) / 16, (h + 15) / 16);

    otsuThresholdKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, 
        d_output.d_data, 
        w, 
        h, 
        threshold
    );
    cudaDeviceSynchronize();

    return threshold;
}
