#ifndef CUDA_OCR_CLASSIFIER_H
#define CUDA_OCR_CLASSIFIER_H

#include <cuda_runtime.h>
#include "ocr_segmenter.h"

// Şablon karakter boyutu (Örn: 16x16 piksel)
#define TEMPLATE_SIZE 16
#define NUM_TEMPLATES 36 // A-Z (26) + 0-9 (10)

/**
 * @struct OcrTemplate
 * @brief GPU'da sınıflandırma için kullanılan karakter şablonu yapısı.
 */
struct OcrTemplate {
    char character;
    unsigned char bitmap[TEMPLATE_SIZE * TEMPLATE_SIZE];
};

/**
 * @struct RecognitionResult
 * @brief Karakter tanıma işleminin sonucunu tutan yapı.
 */
struct RecognitionResult {
    char recognizedChar;
    float confidence; // Eşleşme doğruluk oranı (0.0 - 1.0)
};

/**
 * @class CudaOcrClassifier
 * @brief CUDA SIMT mimarisini kullanarak karakterleri paralel olarak
 * şablon eşleme (Template Matching) ile tanıyan sınıf.
 */
class CudaOcrClassifier {
public:
    /**
     * @brief Şablon kütüphanesini GPU sabit belleğine (constant memory) veya global belleğe yükler.
     */
    static void loadTemplates(const std::vector<OcrTemplate>& hostTemplates);

    /**
     * @brief GPU belleklerini temizler.
     */
    static void freeClassifier();

    /**
     * @brief Segment edilmiş tüm karakter kutularını paralel olarak sınıflandırır.
     * Her karakter kutusu GPU'da ayrı bir thread veya blok tarafından şablonlarla karşılaştırılır.
     * @param d_binaryInput Binarize edilmiş tam belge görüntüsü (GPU belleğinde)
     * @param imgWidth Belgenin genişliği
     * @param hostBoxes Segmentasyon sonucu bulunan karakter kutuları (CPU belleğinde)
     * @return Tanınan karakterler ve doğruluk oranları
     */
    static std::vector<RecognitionResult> classifyCharacters(
        const unsigned char* d_binaryInput, 
        int imgWidth,
        const std::vector<BoundingBox>& hostBoxes
    );

private:
    static OcrTemplate* d_templates; // GPU global belleğindeki şablonlar
    static bool isLoaded;
};

#endif // CUDA_OCR_CLASSIFIER_H
