#ifndef OCR_TEMPLATES_H
#define OCR_TEMPLATES_H

#include <vector>
#include "cuda_ocr_classifier.h"

class OcrTemplateGenerator {
public:
    /**
     * @brief Sınıflandırıcının test edilmesi için sentetik 16x16 piksel
     * karakter şablonları (A-Z ve 0-9) oluşturur.
     */
    static std::vector<OcrTemplate> generateDefaultTemplates() {
        std::vector<OcrTemplate> templates;
        
        // A-Z harfleri ve 0-9 sayıları için döngü
        std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        
        for (char c : chars) {
            OcrTemplate t;
            t.character = c;
            // Varsayılan boş (beyaz = 255) doldurma
            for (int i = 0; i < TEMPLATE_SIZE * TEMPLATE_SIZE; ++i) {
                t.bitmap[i] = 255; 
            }

            // Basit piksellerle harf/sayı sembollerini simüle edelim (Rasterization)
            if (c == 'I' || c == '1') {
                // Ortada dikey çizgi
                for (int y = 2; y < 14; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 8] = 0;
                }
            } else if (c == 'T') {
                // Üstte yatay çizgi, ortada dikey çizgi
                for (int x = 2; x < 14; ++x) {
                    t.bitmap[2 * TEMPLATE_SIZE + x] = 0;
                }
                for (int y = 2; y < 14; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 8] = 0;
                }
            } else if (c == 'H') {
                // İki dikey, ortada bir yatay çizgi
                for (int y = 2; y < 14; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 3] = 0;
                    t.bitmap[y * TEMPLATE_SIZE + 12] = 0;
                }
                for (int x = 3; x <= 12; ++x) {
                    t.bitmap[7 * TEMPLATE_SIZE + x] = 0;
                }
            } else if (c == 'L') {
                // Sol dikey çizgi, altta yatay çizgi
                for (int y = 2; y < 14; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 3] = 0;
                }
                for (int x = 3; x < 12; ++x) {
                    t.bitmap[13 * TEMPLATE_SIZE + x] = 0;
                }
            } else if (c == 'E') {
                // Sol dikey, 3 adet yatay çizgi
                for (int y = 2; y < 14; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 3] = 0;
                }
                for (int x = 3; x < 12; ++x) {
                    t.bitmap[2 * TEMPLATE_SIZE + x] = 0;
                    t.bitmap[7 * TEMPLATE_SIZE + x] = 0;
                    t.bitmap[13 * TEMPLATE_SIZE + x] = 0;
                }
            } else {
                // Diğer karakterler için kenar sınır çizgilerini simüle et (Kutu benzeri)
                for (int y = 3; y < 13; ++y) {
                    t.bitmap[y * TEMPLATE_SIZE + 3] = 0;
                    t.bitmap[y * TEMPLATE_SIZE + 12] = 0;
                }
                for (int x = 3; x <= 12; ++x) {
                    t.bitmap[3 * TEMPLATE_SIZE + x] = 0;
                    t.bitmap[12 * TEMPLATE_SIZE + x] = 0;
                }
            }
            templates.push_back(t);
        }
        
        return templates;
    }
};

#endif // OCR_TEMPLATES_H
