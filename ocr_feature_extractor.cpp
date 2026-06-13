#include "ocr_feature_extractor.h"
#include <cmath>
#include <algorithm>
#include <iostream>

OcrFeatures OcrFeatureExtractor::extractFeatures(
    const std::vector<unsigned char>& binaryImage, 
    int width, 
    const BoundingBox& box
) {
    OcrFeatures feats = {};
    feats.aspect_ratio = static_cast<double>(box.width) / (box.height > 0 ? box.height : 1);

    // Patch çıkaralım (Kırpma)
    std::vector<unsigned char> patch(box.width * box.height, 0);
    double sumX = 0, sumY = 0;
    int fgCount = 0;

    for (int y = 0; y < box.height; ++y) {
        int globalY = box.y + y;
        for (int x = 0; x < box.width; ++x) {
            int globalX = box.x + x;
            unsigned char pixel = binaryImage[globalY * width + globalX];
            
            // Ön plan pikseli ise (Siyah yazı / Beyaz arka plan varsayımı)
            // Ya da binarizasyon yönüne göre ön plan değeri (0 veya 255)
            if (pixel == 0) { // Genelde binarize OCR çıktısında 0 ön plandır (siyah yazı)
                patch[y * box.width + x] = 1; // Analiz için 1 yapalım
                sumX += x;
                sumY += y;
                fgCount++;
            } else {
                patch[y * box.width + x] = 0;
            }
        }
    }

    feats.fill_factor = static_cast<double>(fgCount) / (box.width * box.height);
    
    if (fgCount > 0) {
        feats.centroid_x = sumX / fgCount;
        feats.centroid_y = sumY / fgCount;
    } else {
        feats.centroid_x = box.width / 2.0;
        feats.centroid_y = box.height / 2.0;
    }

    // Hu Momentlerini hesapla
    computeHuMoments(patch, box.width, box.height, feats.hu_moments);

    // Euler Sayısını hesapla
    feats.euler_number = computeEulerNumber(patch, box.width, box.height);

    return feats;
}

void OcrFeatureExtractor::computeHuMoments(
    const std::vector<unsigned char>& charPatch, 
    int patchW, 
    int patchH, 
    double hu[7]
) {
    // 1. Ham Momentleri Hesapla (Raw Moments M_pq)
    double m00 = 0, m10 = 0, m01 = 0, m20 = 0, m02 = 0, m11 = 0, m30 = 0, m03 = 0, m21 = 0, m12 = 0;

    for (int y = 0; y < patchH; ++y) {
        for (int x = 0; x < patchW; ++x) {
            double val = charPatch[y * patchW + x];
            if (val > 0) {
                m00 += val;
                m10 += x * val;
                m01 += y * val;
                m20 += x * x * val;
                m02 += y * y * val;
                m11 += x * y * val;
                m30 += x * x * x * val;
                m03 += y * y * y * val;
                m21 += x * x * y * val;
                m12 += x * y * y * val;
            }
        }
    }

    if (m00 == 0) {
        for (int i = 0; i < 7; ++i) hu[i] = 0.0;
        return;
    }

    // Ağırlık merkezi (Centroid)
    double cx = m10 / m00;
    double cy = m01 / m00;

    // 2. Merkezi Momentleri Hesapla (Central Moments mu_pq)
    double mu20 = m20 - cx * m10;
    double mu02 = m02 - cy * m01;
    double mu11 = m11 - cx * m01;
    double mu30 = m30 - 3 * cx * m20 + 2 * cx * cx * m10;
    double mu03 = m03 - 3 * cy * m02 + 2 * cy * cy * m01;
    double mu21 = m21 - 2 * cx * m11 - cy * m20 + 2 * cx * cx * m01;
    double mu12 = m12 - 2 * cy * m11 - cx * m02 + 2 * cy * cy * m10;

    // 3. Normalleştirilmiş Merkezi Momentleri Hesapla (Normalized Central Moments eta_pq)
    auto calcEta = [&](double mu, int p, int q) {
        double power = (p + q) / 2.0 + 1.0;
        return mu / std::pow(m00, power);
    };

    double eta20 = calcEta(mu20, 2, 0);
    double eta02 = calcEta(mu02, 0, 2);
    double eta11 = calcEta(mu11, 1, 1);
    double eta30 = calcEta(mu30, 3, 0);
    double eta03 = calcEta(mu03, 0, 3);
    double eta21 = calcEta(mu21, 2, 1);
    double eta12 = calcEta(mu12, 1, 2);

    // 4. Hu Moment Değişmezlerini Hesapla (Hu Invariant Moments)
    hu[0] = eta20 + eta02;
    hu[1] = std::pow(eta20 - eta02, 2) + 4 * std::pow(eta11, 2);
    hu[2] = std::pow(eta30 - 3 * eta12, 2) + std::pow(3 * eta21 - eta03, 2);
    hu[3] = std::pow(eta30 + eta12, 2) + std::pow(eta21 + eta03, 2);
    
    hu[4] = (eta30 - 3 * eta12) * (eta30 + eta12) * (std::pow(eta30 + eta12, 2) - 3 * std::pow(eta21 + eta03, 2)) +
            (3 * eta21 - eta03) * (eta21 + eta03) * (3 * std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2));
            
    hu[5] = (eta20 - eta02) * (std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2)) +
            4 * eta11 * (eta30 + eta12) * (eta21 + eta03);
            
    hu[6] = (3 * eta21 - eta03) * (eta30 + eta12) * (std::pow(eta30 + eta12, 2) - 3 * std::pow(eta21 + eta03, 2)) -
            (eta30 - 3 * eta12) * (eta21 + eta03) * (3 * std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2));
}

int OcrFeatureExtractor::computeEulerNumber(
    const std::vector<unsigned char>& charPatch, 
    int patchW, 
    int patchH
) {
    // Topolojik örüntü algılama (Gray-level Euler calculation on 2x2 tiles)
    // E = (Q1 - Q3 + 2 * Qd) / 4
    int q1 = 0; // Sadece 1 adet ön plan pikseli içeren 2x2 bloklar
    int q3 = 0; // Tam 3 adet ön plan pikseli içeren 2x2 bloklar
    int qd = 0; // Çapraz ön plan pikselleri içeren 2x2 bloklar (Örn: [1, 0; 0, 1])

    for (int y = 0; y < patchH - 1; ++y) {
        for (int x = 0; x < patchW - 1; ++x) {
            int p00 = charPatch[y * patchW + x];
            int p01 = charPatch[y * patchW + (x + 1)];
            int p10 = charPatch[(y + 1) * patchW + x];
            int p11 = charPatch[(y + 1) * patchW + (x + 1)];

            int sum = p00 + p01 + p10 + p11;

            if (sum == 1) {
                q1++;
            } else if (sum == 3) {
                q3++;
            } else if (sum == 2) {
                // Çapraz kontrolü
                if ((p00 == 1 && p11 == 1) || (p01 == 1 && p10 == 1)) {
                    qd++;
                }
            }
        }
    }

    return (q1 - q3 + 2 * qd) / 4;
}
