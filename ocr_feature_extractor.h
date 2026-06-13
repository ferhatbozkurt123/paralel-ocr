#ifndef OCR_FEATURE_EXTRACTOR_H
#define OCR_FEATURE_EXTRACTOR_H

#include <vector>
#include <string>
#include "ocr_segmenter.h" // BoundingBox tanımı için

/**
 * @struct OcrFeatures
 * @brief Bir karakter segmentinin geometrik, topolojik ve
 * moment tabanlı özniteliklerini (features) tutan veri yapısı.
 */
struct OcrFeatures {
    double aspect_ratio;
    double fill_factor;
    double centroid_x;
    double centroid_y;
    int euler_number;      // Topolojik delik/bağlantı sayısı göstergesi
    double hu_moments[7];  // Ölçek ve rotasyondan bağımsız Hu Momentleri
};

/**
 * @class OcrFeatureExtractor
 * @brief Binarize edilmiş karakter pikselleri üzerinden matematiksel ve 
 * topolojik öznitelik çıkarma işlemlerini gerçekleştiren sınıf.
 */
class OcrFeatureExtractor {
public:
    /**
     * @brief Belirli bir bounding box içindeki karakter piksellerinden öznitelik çıkarır.
     * @param binaryImage Belgenin binarize görüntüsü
     * @param width Görüntü genişliği
     * @param box Karakter sınır kutusu
     */
    static OcrFeatures extractFeatures(
        const std::vector<unsigned char>& binaryImage, 
        int width, 
        const BoundingBox& box
    );

    /**
     * @brief Karakterin Hu Momentlerini (1-7) hesaplar.
     */
    static void computeHuMoments(
        const std::vector<unsigned char>& charPatch, 
        int patchW, 
        int patchH, 
        double hu[7]
    );

    /**
     * @brief 2x2 komşuluk kalıpları üzerinden karakterin Euler Sayısını (Euler Number) hesaplar.
     */
    static int computeEulerNumber(
        const std::vector<unsigned char>& charPatch, 
        int patchW, 
        int patchH
    );
};

#endif // OCR_FEATURE_EXTRACTOR_H
