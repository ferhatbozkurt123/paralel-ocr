#ifndef CUDA_OTSU_BINARIZER_H
#define CUDA_OTSU_BINARIZER_H

#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

/**
 * @class CudaOtsuBinarizer
 * @brief CUDA SIMT mimarisi kullanarak paralel histogram hesaplama ve 
 * Otsu Global Eşikleme algoritmasıyla binarizasyon yapan sınıf.
 */
class CudaOtsuBinarizer {
public:
    /**
     * @brief GPU üzerinde paylaşımlı bellek (shared memory) ve atomik işlemler kullanarak
     * görüntünün 256 bölmeli histogramını paralel olarak hesaplar.
     * @param d_input Giriş gri tonlamalı GPU görüntüsü
     * @param d_histogram 256 elemanlı çıktı histogram dizisi (GPU belleğinde)
     * @param width Görüntünün genişliği
     * @param height Görüntünün yüksekliği
     */
    static void computeHistogram(
        const unsigned char* d_input,
        unsigned int* d_histogram,
        int width,
        int height
    );

    /**
     * @brief Otsu algoritmasını çalıştırarak görüntüyü binarize eder.
     * @param d_input Giriş görüntüsü (GPU)
     * @param d_output Çıktı binarize görüntü (GPU)
     * @param width Genişlik
     * @param height Yükseklik
     * @return Hesaplanan optimum Otsu eşik değeri (0-255)
     */
    static int applyOtsuBinarization(
        const GpuImage& d_input,
        GpuImage& d_output
    );
};

#endif // CUDA_OTSU_BINARIZER_H
