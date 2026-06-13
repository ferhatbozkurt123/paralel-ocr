#ifndef OCR_SEGMENTER_H
#define OCR_SEGMENTER_H

#include <vector>
#include <string>
#include "sequential_preprocessor.h"

/**
 * @struct BoundingBox
 * @brief Segment edilmiş karakterlerin veya satırların koordinatlarını temsil eder.
 */
struct BoundingBox {
    int x;
    int y;
    int width;
    int height;
};

/**
 * @struct TextLine
 * @brief Segment edilmiş bir satırı ve içerisindeki karakter kutularını tutar.
 */
struct TextLine {
    BoundingBox lineBox;
    std::vector<BoundingBox> characters;
};

/**
 * @class OcrSegmenter
 * @brief Binarize edilmiş belgeler üzerinde karakter segmentasyonu ve 
 * OCR öncesi metin satırı tespiti yapan sınıf (Projection Profile Analysis).
 */
class OcrSegmenter {
public:
    /**
     * @brief Giriş görüntüsünün yatay projeksiyon profilini (horizontal projection profile) hesaplar.
     * Bu profil, her bir satırdaki siyah (metin) piksel yoğunluğunu gösterir.
     */
    static std::vector<int> computeHorizontalProjection(const Image& binaryImg);

    /**
     * @brief Giriş görüntüsünün dikey projeksiyon profilini (vertical projection profile) hesaplar.
     * Belirli bir bölgedeki karakterlerin dikey olarak ayrılmasını sağlar.
     */
    static std::vector<int> computeVerticalProjection(const Image& binaryImg, const BoundingBox& area);

    /**
     * @brief Binarize edilmiş belgeden metin satırlarını ve karakter sınır kutularını segment eder.
     * @param binaryImg Binarize edilmiş (sadece 0 ve 255 değerleri içeren) görsel
     * @param lineThreshold Satır tespiti için minimum piksel eşiği
     * @param charThreshold Karakter ayrımı için minimum piksel eşiği
     */
    static std::vector<TextLine> segmentDocument(const Image& binaryImg, int lineThreshold = 5, int charThreshold = 2);

    /**
     * @brief Segmentasyon sonuçlarını görselleştirmek için Bounding Box'ları resim üzerine çizer.
     * Karakterleri yeşil, satırları kırmızı kutularla işaretler.
     * @param originalImg Gri seviyeli veya renkli arka plan
     * @param segmentedLines Segmentasyon çıktı listesi
     */
    static std::vector<unsigned char> drawSegmentationBoxes(const Image& originalImg, const std::vector<TextLine>& segmentedLines);

    /**
     * @brief Karakterlerin ortalama boyut ve istatistiklerini hesaplayarak OCR motoruna girdi hazırlar.
     */
    static void printSegmentationStats(const std::vector<TextLine>& segmentedLines);
};

#endif // OCR_SEGMENTER_H
