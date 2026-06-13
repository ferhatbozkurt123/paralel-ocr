#ifndef SEQUENTIAL_PREPROCESSOR_H
#define SEQUENTIAL_PREPROCESSOR_H

#include <vector>

/**
 * @struct Image
 * @brief CPU'da görüntü verilerini ve boyutlarını tutan temel veri yapısı.
 */
struct Image {
    int width;
    int height;
    std::vector<unsigned char> data; // Grayscale piksel değerleri (0-255)
};

/**
 * @class SequentialPreprocessor
 * @brief CPU üzerinde çalışan ardışık (sıralı) ön işleme algoritmaları sınıfı.
 */
class SequentialPreprocessor {
public:
    // RGB görüntüyü gri seviyeye dönüştürür.
    static Image toGrayscale(const unsigned char* rgbData, int width, int height);

    // Gürültü azaltmak için sıralı Median filtresi uygular.
    static Image applyMedianFilter(const Image& img, int windowSize);

    // Gürültü azaltmak için sıralı Gaussian filtresi uygular.
    static Image applyGaussianFilter(const Image& img, int windowSize, double sigma);

    // Sauvola adaptif eşikleme algoritmasını sıralı olarak uygular.
    static Image applySauvolaBinarization(const Image& img, int windowSize, double k, double R = 128.0);

    // Niblack adaptif eşikleme algoritmasını sıralı olarak uygular.
    static Image applyNiblackBinarization(const Image& img, int windowSize, double k);

private:
    // Eşik değerlerini O(1) sürede sorgulayabilmek için integral görüntüleri hesaplar.
    static void computeIntegralImages(const Image& img, std::vector<double>& sum, std::vector<double>& sqSum);
};

#endif // SEQUENTIAL_PREPROCESSOR_H
