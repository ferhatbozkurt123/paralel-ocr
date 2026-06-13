#ifndef CUDA_PREPROCESSOR_H
#define CUDA_PREPROCESSOR_H

#include <cuda_runtime.h>

/**
 * @struct GpuImage
 * @brief GPU (Cihaz) belleğindeki görüntü alanlarını ve meta verileri yöneten veri yapısı.
 */
struct GpuImage {
    int width;
    int height;
    unsigned char* d_data; // GPU global belleğinde ayrılmış grayscale pikseller
};

/**
 * @class CudaPreprocessor
 * @brief CUDA SIMT mimarisini kullanan paralel görüntü ön işleme sınıfları.
 */
class CudaPreprocessor {
public:
    // Cihaz belleğinde (VRAM) alan tahsis eder.
    static void allocateDeviceImage(GpuImage& img, int width, int height);

    // Cihaz belleğini serbest bırakır.
    static void freeDeviceImage(GpuImage& img);

    // Paralel Grayscale Dönüşümü
    static void toGrayscale(const unsigned char* d_rgb, GpuImage& d_gray);

    // Paylaşılan Bellek (Shared Memory) kullanan paralel Median Filtresi
    static void applyMedianFilter(const GpuImage& d_input, GpuImage& d_output, int windowSize);

    // Paralel 2D Prefix Sum (Scan) tabanlı Sauvola Adaptif Binarizasyon
    static void applySauvolaBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k, float R = 128.0f);

    // Paralel 2D Prefix Sum (Scan) tabanlı Niblack Adaptif Binarizasyon
    static void applyNiblackBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k);
};

#endif // CUDA_PREPROCESSOR_H
