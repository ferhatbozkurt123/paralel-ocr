#ifndef CUDA_SOBEL_FILTER_H
#define CUDA_SOBEL_FILTER_H

#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

/**
 * @class CudaSobelFilter
 * @brief CUDA SIMT mimarisi ve paylaşımlı bellek (shared memory) kullanarak
 * paralel Sobel Kenar Algılama filtresini uygulayan sınıf.
 */
class CudaSobelFilter {
public:
    /**
     * @brief Sobel operatörünü (Gx, Gy) kullanarak kenar yoğunluğunu ve yönünü paralel olarak hesaplar.
     * Paylaşımlı bellekte halo pikselleri (sınır pikselleri) yükleyerek bellek erişimini optimize eder.
     * @param d_input Giriş gri tonlamalı GPU görüntüsü
     * @param d_output Çıktı gradyan büyüklüğü görüntüsü (GPU)
     * @param width Görüntü genişliği
     * @param height Görüntü yüksekliği
     */
    static void applySobelFilter(
        const GpuImage& d_input,
        GpuImage& d_output
    );
};

#endif // CUDA_SOBEL_FILTER_H
