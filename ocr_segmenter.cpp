#include "ocr_segmenter.h"
#include <iostream>
#include <iomanip>
#include <algorithm>

std::vector<int> OcrSegmenter::computeHorizontalProjection(const Image& binaryImg) {
    std::vector<int> projection(binaryImg.height, 0);
    for (int y = 0; y < binaryImg.height; ++y) {
        int blackPixelCount = 0;
        for (int x = 0; x < binaryImg.width; ++x) {
            // İkili görüntüde siyah piksel (metin) 0 değerine sahiptir
            if (binaryImg.data[y * binaryImg.width + x] == 0) {
                blackPixelCount++;
            }
        }
        projection[y] = blackPixelCount;
    }
    return projection;
}

std::vector<int> OcrSegmenter::computeVerticalProjection(const Image& binaryImg, const BoundingBox& area) {
    std::vector<int> projection(area.width, 0);
    for (int x = 0; x < area.width; ++x) {
        int blackPixelCount = 0;
        for (int y = 0; y < area.height; ++y) {
            int gx = area.x + x;
            int gy = area.y + y;
            if (gx < binaryImg.width && gy < binaryImg.height) {
                if (binaryImg.data[gy * binaryImg.width + gx] == 0) {
                    blackPixelCount++;
                }
            }
        }
        projection[x] = blackPixelCount;
    }
    return projection;
}

std::vector<TextLine> OcrSegmenter::segmentDocument(const Image& binaryImg, int lineThreshold, int charThreshold) {
    std::vector<TextLine> lines;
    std::vector<int> hProj = computeHorizontalProjection(binaryImg);

    bool inLine = false;
    int lineStart = 0;

    // 1. AŞAMA: Satırların (Lines) Tespiti (Yatay Analiz)
    for (int y = 0; y < binaryImg.height; ++y) {
        if (!inLine && hProj[y] > lineThreshold) {
            inLine = true;
            lineStart = y;
        } else if (inLine && (hProj[y] <= lineThreshold || y == binaryImg.height - 1)) {
            inLine = false;
            int lineEnd = y;
            int lineHeight = lineEnd - lineStart;

            if (lineHeight > 5) { // Çok dar gürültü satırlarını ele
                TextLine textLine;
                textLine.lineBox = BoundingBox{0, lineStart, binaryImg.width, lineHeight};
                
                // 2. AŞAMA: Karakterlerin (Characters) Tespiti (Dikey Analiz)
                std::vector<int> vProj = computeVerticalProjection(binaryImg, textLine.lineBox);
                bool inChar = false;
                int charStart = 0;

                for (int x = 0; x < textLine.lineBox.width; ++x) {
                    if (!inChar && vProj[x] > charThreshold) {
                        inChar = true;
                        charStart = x;
                    } else if (inChar && (vProj[x] <= charThreshold || x == textLine.lineBox.width - 1)) {
                        inChar = false;
                        int charEnd = x;
                        int charWidth = charEnd - charStart;

                        if (charWidth > 1) { // 1px gürültüleri filtrele
                            // Karakterin üst ve alt sınırlarını kırp
                            int localTop = lineStart;
                            int localBottom = lineEnd;
                            
                            // Dikeyde tam sınırları bulmak için pikselleri tara
                            bool foundPixel = false;
                            for (int cy = lineStart; cy < lineEnd; ++cy) {
                                for (int cx = charStart; cx < charEnd; ++cx) {
                                    if (binaryImg.data[cy * binaryImg.width + cx] == 0) {
                                        if (!foundPixel) {
                                            localTop = cy;
                                            foundPixel = true;
                                        }
                                        localBottom = cy;
                                    }
                                }
                            }

                            int finalHeight = std::max(1, localBottom - localTop + 1);
                            BoundingBox charBox = BoundingBox{charStart, localTop, charWidth, finalHeight};
                            textLine.characters.push_back(charBox);
                        }
                    }
                }
                
                if (!textLine.characters.empty()) {
                    lines.push_back(textLine);
                }
            }
        }
    }
    return lines;
}

std::vector<unsigned char> OcrSegmenter::drawSegmentationBoxes(const Image& originalImg, const std::vector<TextLine>& segmentedLines) {
    // RGB çıktı için veri tamponu (3 kanal)
    std::vector<unsigned char> rgbOutput(originalImg.width * originalImg.height * 3);
    
    // Gri görseli RGB çıktıya kopyala
    for (int i = 0; i < originalImg.width * originalImg.height; ++i) {
        unsigned char val = originalImg.data[i];
        rgbOutput[3 * i]     = val; // R
        rgbOutput[3 * i + 1] = val; // G
        rgbOutput[3 * i + 2] = val; // B
    }

    auto drawPixel = [&](int x, int y, unsigned char r, unsigned char g, unsigned char b) {
        if (x >= 0 && x < originalImg.width && y >= 0 && y < originalImg.height) {
            int idx = (y * originalImg.width + x) * 3;
            rgbOutput[idx]     = r;
            rgbOutput[idx + 1] = g;
            rgbOutput[idx + 2] = b;
        }
    };

    auto drawRect = [&](const BoundingBox& box, unsigned char r, unsigned char g, unsigned char b) {
        // Yatay çizgiler
        for (int x = box.x; x < box.x + box.width; ++x) {
            drawPixel(x, box.y, r, g, b);
            drawPixel(x, box.y + box.height - 1, r, g, b);
        }
        // Dikey çizgiler
        for (int y = box.y; y < box.y + box.height; ++y) {
            drawPixel(box.x, y, r, g, b);
            drawPixel(box.x + box.width - 1, y, r, g, b);
        }
    };

    // Kutuları çiz (Satırlar: Kırmızı, Karakterler: Yeşil)
    for (const auto& line : segmentedLines) {
        drawRect(line.lineBox, 255, 0, 0); // Kırmızı
        for (const auto& ch : line.characters) {
            drawRect(ch, 0, 255, 0); // Yeşil
        }
    }

    return rgbOutput;
}

void OcrSegmenter::printSegmentationStats(const std::vector<TextLine>& segmentedLines) {
    int totalLines = segmentedLines.size();
    int totalChars = 0;
    double avgWidth = 0.0;
    double avgHeight = 0.0;

    for (const auto& line : segmentedLines) {
        totalChars += line.characters.size();
        for (const auto& ch : line.characters) {
            avgWidth += ch.width;
            avgHeight += ch.height;
        }
    }

    if (totalChars > 0) {
        avgWidth /= totalChars;
        avgHeight /= totalChars;
    }

    std::cout << "=========================================================\n";
    std::cout << "              METIN SEGMENTASYON ANALIZI                 \n";
    std::cout << "=========================================================\n";
    std::cout << "Tespit Edilen Satır Sayısı:      " << totalLines << "\n";
    std::cout << "Tespit Edilen Karakter Sayısı:  " << totalChars << "\n";
    std::cout << "Ortalama Karakter Genişliği (px): " << std::fixed << std::setprecision(2) << avgWidth << " px\n";
    std::cout << "Ortalama Karakter Yüksekliği (px):" << avgHeight << " px\n";
    std::cout << "=========================================================\n\n";
}
