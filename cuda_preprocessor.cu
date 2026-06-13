#include "cuda_preprocessor.h"
#include <device_launch_parameters.h>
#include <iostream>

#define BLOCK_SIZE 16

// -------------------------------------------------------------------------
// CUDA KERNELS (Cihaz Üzerinde Çalışan Paralel Çekirdekler)
// -------------------------------------------------------------------------

/**
 * @brief RGB görüntüyü gri tonlamaya çeviren paralel CUDA çekirdeği.
 * Her iş parçacığı (thread) 2B görüntü uzayında tam olarak bir piksele karşılık gelir.
 */
__global__ void grayscaleKernel(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        int rgbIdx = 3 * idx;
        
        unsigned char r = rgb[rgbIdx];
        unsigned char g = rgb[rgbIdx + 1];
        unsigned char b = rgb[rgbIdx + 2];
        
        // Luminance dönüşüm katsayıları
        gray[idx] = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
    }
}

/**
 * @brief Paylaşılan Bellek (Shared Memory) kullanan paralel Median Filtresi.
 * 
 * Sınır piksellerinin pencere dışına taşmasını engellemek için thread bloğu, 
 * komşu blokların piksellerini de kapsayacak şekilde bir "halo" (halkalama/çevreleme) 
 * bölgesini shared memory içerisine yükler.
 * 
 * @param windowSize Filtre matris boyutu (örn: 3x3, 5x5)
 */
__global__ void medianFilterKernel(const unsigned char* input, unsigned char* output, int width, int height, int windowSize) {
    // Dinamik olarak ayrılmış paylaşılan bellek alanı (blok boyutu + halo payı kadar)
    extern __shared__ unsigned char sharedMem[];

    int radius = windowSize / 2;
    int sharedWidth = blockDim.x + 2 * radius;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int gx = blockIdx.x * blockDim.x + tx;
    int gy = blockIdx.y * blockDim.y + ty;

    // 1. AŞAMA: Global Bellekten Paylaşılan Belleğe (Shared Memory Tile) veri yükleme
    // İş parçacıkları ortaklaşa çalışarak kendi alanlarındaki pikselleri ve halo sınırlarını yükler.
    for (int dy = -radius; dy <= radius; dy += blockDim.y) {
        for (int dx = -radius; dx <= radius; dx += blockDim.x) {
            int loadY = gy + dy;
            int loadX = gx + dx;

            // Kenarları sınırlama (clamping)
            loadY = max(0, min(height - 1, loadY));
            loadX = max(0, min(width - 1, loadX));

            int shY = ty + dy + radius;
            int shX = tx + dx + radius;

            sharedMem[shY * sharedWidth + shX] = input[loadY * width + loadX];
        }
    }
    
    // Tüm threadlerin shared memory yüklemesini bitirmesini bekle (Bariyer Senkronizasyonu)
    __syncthreads();

    // 2. AŞAMA: Yerel Median Sıralaması
    if (gx < width && gy < height) {
        unsigned char window[25]; // Maksimum 5x5 pencere boyutu için statik dizi (kayıtçıda saklanır)
        int count = 0;

        for (int wy = -radius; wy <= radius; ++wy) {
            for (int wx = -radius; wx <= radius; ++wx) {
                int shY = ty + wy + radius;
                int shX = tx + wx + radius;
                window[count++] = sharedMem[shY * sharedWidth + shX];
            }
        }

        // Yerel kabarcık sıralaması (Bubble Sort) - Kayıtçıda (Register) yürütülür
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                if (window[i] > window[j]) {
                    unsigned char temp = window[i];
                    window[i] = window[j];
                    window[j] = temp;
                }
            }
        }
        
        // Ortadaki piksel değerini (median) yaz
        output[gy * width + gx] = window[count / 2];
    }
}

/**
 * @brief Paralel Dikey Prefix Sum (Tarama) Çekirdeği.
 * Her sütunun kümülatif toplamını ve kareler toplamını dikey yönde paralel hesaplar.
 */
__global__ void verticalScanKernel(const unsigned char* input, double* sum, double* sqSum, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        double currentSum = 0.0;
        double currentSqSum = 0.0;
        for (int y = 0; y < height; ++y) {
            int idx = y * width + x;
            double val = static_cast<double>(input[idx]);
            currentSum += val;
            currentSqSum += val * val;
            sum[idx] = currentSum;
            sqSum[idx] = currentSqSum;
        }
    }
}

/**
 * @brief Paralel Yatay Prefix Sum (Tarama) Çekirdeği.
 * Dikey olarak taranmış toplamları bu defa satır boyunca yatay yönde toplayarak 2B İntegral Görüntü oluşturur.
 */
__global__ void horizontalScanKernel(double* sum, double* sqSum, int width, int height) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < height) {
        double currentSum = 0.0;
        double currentSqSum = 0.0;
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            currentSum += sum[idx];
            currentSqSum += sqSum[idx];
            sum[idx] = currentSum;
            sqSum[idx] = currentSqSum;
        }
    }
}

/**
 * @brief Sauvola Adaptif Binarizasyon CUDA Çekirdeği.
 * 2B Integral görüntüler sayesinde O(1) sürede arama penceresini sorgular.
 */
__global__ void sauvolaBinarizationKernel(const unsigned char* input, unsigned char* output, 
                                          const double* sum, const double* sqSum, 
                                          int width, int height, int windowSize, float k, float R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int radius = windowSize / 2;

        // Pencere sınır belirleme
        int x1 = max(0, x - radius - 1);
        int y1 = max(0, y - radius - 1);
        int x2 = min(width - 1, x + radius);
        int y2 = min(height - 1, y + radius);

        int count = (x2 - x1) * (y2 - y1);
        if (count <= 0) count = 1;

        // 2B İntegral Tablo üzerinden 4 Hücreli Alan Sorgusu: D - B - C + A
        double s = sum[y2 * width + x2] - sum[y1 * width + x2] - sum[y2 * width + x1] + sum[y1 * width + x1];
        double sq = sqSum[y2 * width + x2] - sqSum[y1 * width + x2] - sqSum[y2 * width + x1] + sqSum[y1 * width + x1];

        double mean = s / count;
        double variance = (sq - (s * s) / count) / count;
        double stddev = sqrt(max(0.0, variance));

        // Sauvola Eşik Hesaplama
        double threshold = mean * (1.0f + k * ((stddev / R) - 1.0f));
        int idx = y * width + x;
        
        output[idx] = (input[idx] >= threshold) ? 255 : 0;
    }
}

/**
 * @brief Niblack Adaptif Binarizasyon CUDA Çekirdeği.
 */
__global__ void niblackBinarizationKernel(const unsigned char* input, unsigned char* output, 
                                          const double* sum, const double* sqSum, 
                                          int width, int height, int windowSize, float k) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int radius = windowSize / 2;

        int x1 = max(0, x - radius - 1);
        int y1 = max(0, y - radius - 1);
        int x2 = min(width - 1, x + radius);
        int y2 = min(height - 1, y + radius);

        int count = (x2 - x1) * (y2 - y1);
        if (count <= 0) count = 1;

        double s = sum[y2 * width + x2] - sum[y1 * width + x2] - sum[y2 * width + x1] + sum[y1 * width + x1];
        double sq = sqSum[y2 * width + x2] - sqSum[y1 * width + x2] - sqSum[y2 * width + x1] + sqSum[y1 * width + x1];

        double mean = s / count;
        double variance = (sq - (s * s) / count) / count;
        double stddev = sqrt(max(0.0, variance));

        // Niblack Eşik Hesaplama
        double threshold = mean + k * stddev;
        int idx = y * width + x;
        
        output[idx] = (input[idx] >= threshold) ? 255 : 0;
    }
}

// -------------------------------------------------------------------------
// HOST WRAPPER FUNCTIONS (C++ Tarafından Çağrılan Host Fonksiyonları)
// -------------------------------------------------------------------------

void CudaPreprocessor::allocateDeviceImage(GpuImage& img, int width, int height) {
    img.width = width;
    img.height = height;
    cudaError_t err = cudaMalloc(&img.d_data, width * height * sizeof(unsigned char));
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: Memory allocation failed. " << cudaGetErrorString(err) << std::endl;
    }
}

void CudaPreprocessor::freeDeviceImage(GpuImage& img) {
    if (img.d_data) {
        cudaFree(img.d_data);
        img.d_data = nullptr;
    }
}

void CudaPreprocessor::toGrayscale(const unsigned char* d_rgb, GpuImage& d_gray) {
    // 2B thread blokları ve grid hesaplama
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((d_gray.width + BLOCK_SIZE - 1) / BLOCK_SIZE, (d_gray.height + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    grayscaleKernel<<<numBlocks, threadsPerBlock>>>(d_rgb, d_gray.d_data, d_gray.width, d_gray.height);
    cudaDeviceSynchronize();
}

void CudaPreprocessor::applyMedianFilter(const GpuImage& d_input, GpuImage& d_output, int windowSize) {
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((d_input.width + BLOCK_SIZE - 1) / BLOCK_SIZE, (d_input.height + BLOCK_SIZE - 1) / BLOCK_SIZE);

    int radius = windowSize / 2;
    // Blok boyutundan daha geniş bir shared memory alanı tanımlanır (halo payı eklenir)
    int sharedMemSize = (BLOCK_SIZE + 2 * radius) * (BLOCK_SIZE + 2 * radius) * sizeof(unsigned char);

    medianFilterKernel<<<numBlocks, threadsPerBlock, sharedMemSize>>>(
        d_input.d_data, d_output.d_data, d_input.width, d_input.height, windowSize
    );
    cudaDeviceSynchronize();
}

void CudaPreprocessor::applySauvolaBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k, float R) {
    int w = d_input.width;
    int h = d_input.height;

    // Integral görüntüleri için GPU bellek alanları tahsis edilir
    double *d_sum, *d_sqSum;
    cudaMalloc(&d_sum, w * h * sizeof(double));
    cudaMalloc(&d_sqSum, w * h * sizeof(double));

    // 1. Dikey Tarama (Vertical Scan) Kernelını Başlat
    dim3 vThreads(256);
    dim3 vBlocks((w + 256 - 1) / 256);
    verticalScanKernel<<<vBlocks, vThreads>>>(d_input.d_data, d_sum, d_sqSum, w, h);
    cudaDeviceSynchronize();

    // 2. Yatay Tarama (Horizontal Scan) Kernelını Başlat
    dim3 hThreads(1, 256);
    dim3 hBlocks(1, (h + 256 - 1) / 256);
    horizontalScanKernel<<<hBlocks, hThreads>>>(d_sum, d_sqSum, w, h);
    cudaDeviceSynchronize();

    // 3. Sauvola Kernelını Başlat
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((w + BLOCK_SIZE - 1) / BLOCK_SIZE, (h + BLOCK_SIZE - 1) / BLOCK_SIZE);

    sauvolaBinarizationKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, d_output.d_data, d_sum, d_sqSum, w, h, windowSize, k, R
    );
    cudaDeviceSynchronize();

    // Geçici Integral Tablolarını serbest bırak
    cudaFree(d_sum);
    cudaFree(d_sqSum);
}

void CudaPreprocessor::applyNiblackBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k) {
    int w = d_input.width;
    int h = d_input.height;

    double *d_sum, *d_sqSum;
    cudaMalloc(&d_sum, w * h * sizeof(double));
    cudaMalloc(&d_sqSum, w * h * sizeof(double));

    dim3 vThreads(256);
    dim3 vBlocks((w + 256 - 1) / 256);
    verticalScanKernel<<<vBlocks, vThreads>>>(d_input.d_data, d_sum, d_sqSum, w, h);
    cudaDeviceSynchronize();

    dim3 hThreads(1, 256);
    dim3 hBlocks(1, (h + 256 - 1) / 256);
    horizontalScanKernel<<<hBlocks, hThreads>>>(d_sum, d_sqSum, w, h);
    cudaDeviceSynchronize();

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((w + BLOCK_SIZE - 1) / BLOCK_SIZE, (h + BLOCK_SIZE - 1) / BLOCK_SIZE);

    niblackBinarizationKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, d_output.d_data, d_sum, d_sqSum, w, h, windowSize, k
    );
    cudaDeviceSynchronize();

    cudaFree(d_sum);
    cudaFree(d_sqSum);
}
