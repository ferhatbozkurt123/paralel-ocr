#include "ocr_orientation_corrector.h"
#include <iostream>
#include <algorithm>
#include <map>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

double OcrOrientationCorrector::detectSkewAngle(const CpuImage& edgeImage) {
    int w = edgeImage.width;
    int h = edgeImage.height;

    // Açı çözünürlüğü: -20 ile +20 derece arası, 0.5 derece adımlarla
    double startAngle = -20.0;
    double endAngle = 20.0;
    double angleStep = 0.5;
    int numAngles = static_cast<int>((endAngle - startAngle) / angleStep) + 1;

    // Maksimum diyagonal mesafe (Rho sınırı)
    double maxRho = std::sqrt(w * w + h * h);
    int numRhos = static_cast<int>(maxRho * 2);

    // Akümülatör matrisini sıfırla
    std::vector<std::vector<int>> accumulator(numAngles, std::vector<int>(numRhos, 0));

    // Ön-hesaplamalı sinüs/kosinüs tabloları (Performans için)
    std::vector<double> sinTable(numAngles);
    std::vector<double> cosTable(numAngles);
    for (int i = 0; i < numAngles; ++i) {
        double angleRad = (startAngle + i * angleStep) * M_PI / 180.0;
        sinTable[i] = std::sin(angleRad);
        cosTable[i] = std::cos(angleRad);
    }

    // Kenar piksellerini tara ve akümülatörü oyla (Hough voting)
    // Hızlandırmak için her 2 satırdan birini tarayabiliriz (Grid subsampling)
    for (int y = 0; y < h; y += 2) {
        for (int x = 0; x < w; x += 2) {
            if (edgeImage.data[y * w + x] > 127) {
                for (int a = 0; a < numAngles; ++a) {
                    double rho = x * cosTable[a] + y * sinTable[a];
                    int rhoIdx = static_cast<int>(rho + maxRho);
                    if (rhoIdx >= 0 && rhoIdx < numRhos) {
                        accumulator[a][rhoIdx]++;
                    }
                }
            }
        }
    }

    // En yüksek oyu alan açıyı bul
    int maxVotes = 0;
    int bestAngleIdx = 0;
    for (int a = 0; a < numAngles; ++a) {
        for (int r = 0; r < numRhos; ++r) {
            if (accumulator[a][r] > maxVotes) {
                maxVotes = accumulator[a][r];
                bestAngleIdx = a;
            }
        }
    }

    double detectedAngle = startAngle + bestAngleIdx * angleStep;
    std::cout << "[HOUGH TRANSFORM] Tespit Edilen Eğrilik Açısı: " << detectedAngle << " derece (Oy: " << maxVotes << ")\n";
    return detectedAngle;
}

CpuImage OcrOrientationCorrector::rotateImage(const CpuImage& input, double angleDegrees) {
    int w = input.width;
    int h = input.height;
    
    CpuImage output;
    output.width = w;
    output.height = h;
    output.data.resize(w * h, 255); // Beyaz arka plan doldur

    // Radyan cinsinden açı
    double angleRad = -angleDegrees * M_PI / 180.0; // Geriye döndürme
    double cosA = std::cos(angleRad);
    double sinA = std::sin(angleRad);

    // Görüntü merkez koordinatları
    double cx = w / 2.0;
    double cy = h / 2.0;

    // Bilinear Interpolation ile pikselleri eşle
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Orijin merkezli koordinat dönüşümü
            double dx = x - cx;
            double dy = y - cy;

            // Ters rotasyon haritalama
            double srcX = dx * cosA - dy * sinA + cx;
            double srcY = dx * sinA + dy * cosA + cy;

            // Sınır sınır kontrolleri ve interpolasyon
            int x1 = static_cast<int>(std::floor(srcX));
            int y1 = static_cast<int>(std::floor(srcY));
            int x2 = x1 + 1;
            int y2 = y1 + 1;

            if (x1 >= 0 && x2 < w && y1 >= 0 && y2 < h) {
                double fx = srcX - x1;
                double fy = srcY - y1;

                unsigned char p11 = input.data[y1 * w + x1];
                unsigned char p12 = input.data[y1 * w + x2];
                unsigned char p21 = input.data[y2 * w + x1];
                unsigned char p22 = input.data[y2 * w + x2];

                // Çift doğrusal ağırlık hesaplama
                double val = (1.0 - fx) * (1.0 - fy) * p11 +
                             fx * (1.0 - fy) * p12 +
                             (1.0 - fx) * fy * p21 +
                             fx * fy * p22;

                output.data[y * w + x] = static_cast<unsigned char>(val);
            }
        }
    }

    return output;
}

CpuImage OcrOrientationCorrector::deskewDocument(const CpuImage& input) {
    std::cout << "[ANALİZ] Belge doğrultma işlemi başlatılıyor...\n";
    // Bu işlem için basit bir kenar görüntüsüne ihtiyacımız var.
    // Düşük çözünürlüklü veya filtrelenmiş bir kenar haritası oluşturulur
    CpuImage edges;
    edges.width = input.width;
    edges.height = input.height;
    edges.data.resize(input.width * input.height, 0);

    // Basit bir türevsel kenar filtresi uygulayalım (Hızlı CPU kenar tespiti)
    for (int y = 1; y < input.height - 1; ++y) {
        for (int x = 1; x < input.width - 1; ++x) {
            int gx = input.data[y * input.width + (x + 1)] - input.data[y * input.width + (x - 1)];
            int gy = input.data[(y + 1) * input.width + x] - input.data[(y - 1) * input.width + x];
            int magnitude = std::abs(gx) + std::abs(gy);
            edges.data[y * input.width + x] = (magnitude > 60) ? 255 : 0;
        }
    }

    double angle = detectSkewAngle(edges);
    if (std::abs(angle) < 0.1) {
        std::cout << "[BİLGİ] Eğrilik tespit edilmedi, orijinal görsel korunuyor.\n";
        return input;
    }

    return rotateImage(input, angle);
}
