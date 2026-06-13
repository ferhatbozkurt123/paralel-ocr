#ifndef CUDA_MORPHOLOGY_H
#define CUDA_MORPHOLOGY_H

#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

/**
 * @class CudaMorphology
 * @brief Görüntü işleme morfolojik operasyonlarını (Aşındırma/Erosion ve Yayma/Dilation)
 * GPU üzerinde paralel olarak gerçekleştiren sınıf.
 */
class CudaMorphology {
public:
    /**
     * @brief Paralel Yayma (Dilation) işlemini uygular. Piksel komşuluğundaki
     * maksimum değeri seçerek harfleri kalınlaştırır ve boşlukları kapatır.
     */
    static void dilate(const GpuImage& d_input, GpuImage& d_output, int elementSize = 3);

    /**
     * @brief Paralel Aşındırma (Erosion) işlemini uygular. Piksel komşuluğundaki
     * minimum değeri seçerek gürültü piksellerini inceltir ve ayırır.
     */
    static void erode(const GpuImage& d_input, GpuImage& d_output, int elementSize = 3);
};

#endif // CUDA_MORPHOLOGY_H
