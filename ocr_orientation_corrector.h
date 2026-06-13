#ifndef OCR_ORIENTATION_CORRECTOR_H
#define OCR_ORIENTATION_CORRECTOR_H

#include <vector>
#include <cmath>
#include "sequential_preprocessor.h" // CPU Image modelini kullanmak için

/**
 * @class OcrOrientationCorrector
 * @brief Belge görüntüsündeki eğrilikleri (skew angle) tespit edip düzeltmek 
 * amacıyla Hough Dönüşümü (Hough Transform) ve 2D rotasyon uygulayan sınıf.
 */
class OcrOrientationCorrector {
public:
    /**
     * @brief Sobel gradyan görüntüsü üzerinden Hough Akümülatör matrisini 
     * hesaplayarak belgenin eğrilik açısını (skew angle) tespit eder.
     * @param edgeImage Sobel veya binarize kenar görüntüsü (CPU)
     * @return Derece cinsinden eğrilik açısı (Örn: -3.5)
     */
    static double detectSkewAngle(const CpuImage& edgeImage);

    /**
     * @brief Belge görüntüsünü verilen açı miktarınca geriye döndürür (Bilinear Interpolation).
     * @param input Giriş görüntüsü
     * @param angleDegrees Döndürme açısı (derece cinsinden)
     * @return Eğriliği giderilmiş (straightened) yeni CPU görüntüsü
     */
    static CpuImage rotateImage(const CpuImage& input, double angleDegrees);

    /**
     * @brief Eğrilik tespiti ve rotasyon işlemlerini birleştirerek düzeltmeyi uygular.
     * @param input Orijinal gri tonlu görüntü
     * @return Düzeltilmiş çıktı görüntüsü
     */
    static CpuImage deskewDocument(const CpuImage& input);
};

#endif // OCR_ORIENTATION_CORRECTOR_H
