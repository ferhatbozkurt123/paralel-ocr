#include "sequential_preprocessor.h"
#include <cmath>
#include <algorithm>
#include <iostream>

/**
 * @brief RGB piksellerini gri seviyeye dönüştürür.
 * NTSC lüminans ağırlıkları kullanılır: Y = 0.299*R + 0.587*G + 0.114*B
 */
Image SequentialPreprocessor::toGrayscale(const unsigned char* rgbData, int width, int height) {
    Image gray{width, height, std::vector<unsigned char>(width * height)};
    
    for (int i = 0; i < width * height; ++i) {
        unsigned char r = rgbData[3 * i];
        unsigned char g = rgbData[3 * i + 1];
        unsigned char b = rgbData[3 * i + 2];
        gray.data[i] = static_cast<unsigned char>(0.299 * r + 0.587 * g + 0.114 * b);
    }
    return gray;
}

/**
 * @brief Sıralı Median filtresi uygulaması.
 * Belirlenen pencere boyutu içindeki pikselleri toplar, sıralar ve ortadaki değeri atar.
 * Zaman Karmaşıklığı: O(H * W * windowSize^2 * log(windowSize))
 */
Image SequentialPreprocessor::applyMedianFilter(const Image& img, int windowSize) {
    Image output{img.width, img.height, std::vector<unsigned char>(img.width * img.height)};
    int radius = windowSize / 2;
    std::vector<unsigned char> window(windowSize * windowSize);

    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            int count = 0;
            // Komşuluk piksellerini topla
            for (int wy = -radius; wy <= radius; ++wy) {
                for (int wx = -radius; wx <= radius; ++wx) {
                    // Sınır durumları için pikselleri kenarlara yasla (clamp)
                    int ny = std::clamp(y + wy, 0, img.height - 1);
                    int nx = std::clamp(x + wx, 0, img.width - 1);
                    window[count++] = img.data[ny * img.width + nx];
                }
            }
            // Sırala ve medianı al
            std::sort(window.begin(), window.end());
            output.data[y * img.width + x] = window[count / 2];
        }
    }
    return output;
}

/**
 * @brief Sıralı Gaussian Blur filtresi uygulaması.
 * 2B Gaussian Kernel katsayılarını hesaplar ve evrişim (convolution) gerçekleştirir.
 */
Image SequentialPreprocessor::applyGaussianFilter(const Image& img, int windowSize, double sigma) {
    Image output{img.width, img.height, std::vector<unsigned char>(img.width * img.height)};
    int radius = windowSize / 2;
    
    // Gaussian Kernel oluşturma
    std::vector<std::vector<double>> kernel(windowSize, std::vector<double>(windowSize));
    double sum = 0.0;
    double s = 2.0 * sigma * sigma;

    for (int x = -radius; x <= radius; ++x) {
        for (int y = -radius; y <= radius; ++y) {
            double r = std::sqrt(x * x + y * y);
            kernel[x + radius][y + radius] = (std::exp(-(r * r) / s)) / (M_PI * s);
            sum += kernel[x + radius][y + radius];
        }
    }

    // Normalizasyon
    for (int i = 0; i < windowSize; ++i) {
        for (int j = 0; j < windowSize; ++j) {
            kernel[i][j] /= sum;
        }
    }

    // Görüntü üzerinde evrişim işlemi
    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            double pixelSum = 0.0;
            for (int wy = -radius; wy <= radius; ++wy) {
                for (int wx = -radius; wx <= radius; ++wx) {
                    int ny = std::clamp(y + wy, 0, img.height - 1);
                    int nx = std::clamp(x + wx, 0, img.width - 1);
                    pixelSum += img.data[ny * img.width + nx] * kernel[wy + radius][wx + radius];
                }
            }
            output.data[y * img.width + x] = static_cast<unsigned char>(std::clamp(pixelSum, 0.0, 255.0));
        }
    }
    return output;
}

/**
 * @brief İntegral görüntüsünü (Sum ve Squared Sum) hesaplar.
 * Sol üst köşeden itibaren piksellerin kümülatif toplamını tek geçişte hesaplar (Dynamic Programming).
 * Zaman Karmaşıklığı: O(width * height)
 */
void SequentialPreprocessor::computeIntegralImages(const Image& img, std::vector<double>& sum, std::vector<double>& sqSum) {
    int w = img.width;
    int h = img.height;
    sum.resize(w * h, 0.0);
    sqSum.resize(w * h, 0.0);

    for (int y = 0; y < h; ++y) {
        double rowSum = 0.0;
        double rowSqSum = 0.0;
        for (int x = 0; x < w; ++x) {
            int idx = y * w + x;
            double val = static_cast<double>(img.data[idx]);
            rowSum += val;
            rowSqSum += val * val;

            if (y == 0) {
                sum[idx] = rowSum;
                sqSum[idx] = rowSqSum;
            } else {
                sum[idx] = sum[(y - 1) * w + x] + rowSum;
                sqSum[idx] = sqSum[(y - 1) * w + x] + rowSqSum;
            }
        }
    }
}

/**
 * @brief Sauvola Adaptif Binarizasyon Eşitliği.
 * Formül: T(x,y) = m(x,y) * [1 + k * (s(x,y) / R - 1)]
 * İntegral Görüntü sayesinde yerel ortalama (mean - m) ve standart sapma (stddev - s) 
 * pencere boyutundan bağımsız olarak O(1) sürede hesaplanır.
 */
Image SequentialPreprocessor::applySauvolaBinarization(const Image& img, int windowSize, double k, double R) {
    int w = img.width;
    int h = img.height;
    Image output{w, h, std::vector<unsigned char>(w * h)};
    
    std::vector<double> sum, sqSum;
    computeIntegralImages(img, sum, sqSum);

    int radius = windowSize / 2;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Arama penceresi sınırları
            int x1 = std::max(0, x - radius - 1);
            int y1 = std::max(0, y - radius - 1);
            int x2 = std::min(w - 1, x + radius);
            int y2 = std::min(h - 1, y + radius);

            int count = (x2 - x1) * (y2 - y1);
            if (count <= 0) count = 1;

            // İntegral tablodan 4 okuma ile alan toplamlarının bulunması
            double s = sum[y2 * w + x2] - sum[y1 * w + x2] - sum[y2 * w + x1] + sum[y1 * w + x1];
            double sq = sqSum[y2 * w + x2] - sqSum[y1 * w + x2] - sqSum[y2 * w + x1] + sqSum[y1 * w + x1];

            double mean = s / count;
            double variance = (sq - (s * s) / count) / count;
            double stddev = std::sqrt(std::max(0.0, variance));

            // Sauvola Eşik Değeri
            double threshold = mean * (1.0 + k * ((stddev / R) - 1.0));

            int idx = y * w + x;
            output.data[idx] = (img.data[idx] >= threshold) ? 255 : 0;
        }
    }
    return output;
}

/**
 * @brief Niblack Adaptif Binarizasyon Eşitliği.
 * Formül: T(x,y) = m(x,y) + k * s(x,y)
 */
Image SequentialPreprocessor::applyNiblackBinarization(const Image& img, int windowSize, double k) {
    int w = img.width;
    int h = img.height;
    Image output{w, h, std::vector<unsigned char>(w * h)};
    
    std::vector<double> sum, sqSum;
    computeIntegralImages(img, sum, sqSum);

    int radius = windowSize / 2;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int x1 = std::max(0, x - radius - 1);
            int y1 = std::max(0, y - radius - 1);
            int x2 = std::min(w - 1, x + radius);
            int y2 = std::min(h - 1, y + radius);

            int count = (x2 - x1) * (y2 - y1);
            if (count <= 0) count = 1;

            double s = sum[y2 * w + x2] - sum[y1 * w + x2] - sum[y2 * w + x1] + sum[y1 * w + x1];
            double sq = sqSum[y2 * w + x2] - sqSum[y1 * w + x2] - sqSum[y2 * w + x1] + sqSum[y1 * w + x1];

            double mean = s / count;
            double variance = (sq - (s * s) / count) / count;
            double stddev = std::sqrt(std::max(0.0, variance));

            // Niblack Eşik Değeri
            double threshold = mean + k * stddev;

            int idx = y * w + x;
            output.data[idx] = (img.data[idx] >= threshold) ? 255 : 0;
        }
    }
    return output;
}
