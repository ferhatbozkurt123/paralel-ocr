#include "cuda_ocr_classifier.h"
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>

// GPU static pointer'ları tanımlayalım
OcrTemplate* CudaOcrClassifier::d_templates = nullptr;
bool CudaOcrClassifier::isLoaded = false;

// CUDA Kernel: Şablon Eşleme ile Karakter Sınıflandırma
__global__ void templateMatchingKernel(
    const unsigned char* input, 
    int imgWidth,
    const BoundingBox* boxes, 
    int numBoxes,
    const OcrTemplate* templates,
    int numTemplates,
    RecognitionResult* results
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numBoxes) return;

    BoundingBox box = boxes[idx];
    
    // Karakter alt-görselini TEMPLATE_SIZE x TEMPLATE_SIZE boyutuna uyduralım (Bilinear/Nearest-neighbor approximation)
    unsigned char localSubImage[TEMPLATE_SIZE * TEMPLATE_SIZE];
    
    for (int ty = 0; ty < TEMPLATE_SIZE; ++ty) {
        for (int tx = 0; tx < TEMPLATE_SIZE; ++tx) {
            // Koordinat haritalama (Rescale)
            float sy = static_cast<float>(ty) / TEMPLATE_SIZE * box.height;
            float sx = static_cast<float>(tx) / TEMPLATE_SIZE * box.width;
            
            int srcY = box.y + static_cast<int>(sy);
            int srcX = box.x + static_cast<int>(sx);
            
            localSubImage[ty * TEMPLATE_SIZE + tx] = input[srcY * imgWidth + srcX];
        }
    }

    int bestMatchIdx = -1;
    int minSad = 999999; // Minimum Sum of Absolute Differences

    // Tüm şablonları tara
    for (int t = 0; t < numTemplates; ++t) {
        int sad = 0;
        for (int p = 0; p < TEMPLATE_SIZE * TEMPLATE_SIZE; ++p) {
            // Şablon ve alt görsel farkı (SAD)
            int valInput = localSubImage[p] == 0 ? 0 : 255; // Normalize et
            int valTemplate = templates[t].bitmap[p] == 0 ? 0 : 255;
            sad += abs(valInput - valTemplate);
        }

        if (sad < minSad) {
            minSad = sad;
            bestMatchIdx = t;
        }
    }

    // Sonucu kaydet
    if (bestMatchIdx != -1) {
        results[idx].recognizedChar = templates[bestMatchIdx].character;
        // Doğruluk oranı: 0.0 ile 1.0 arasında (Maksimum SAD = TEMPLATE_SIZE*TEMPLATE_SIZE*255)
        float maxSadPossible = TEMPLATE_SIZE * TEMPLATE_SIZE * 255.0f;
        results[idx].confidence = 1.0f - (static_cast<float>(minSad) / maxSadPossible);
    } else {
        results[idx].recognizedChar = '?';
        results[idx].confidence = 0.0f;
    }
}

void CudaOcrClassifier::loadTemplates(const std::vector<OcrTemplate>& hostTemplates) {
    if (isLoaded && d_templates != nullptr) {
        cudaFree(d_templates);
    }

    size_t bytes = hostTemplates.size() * sizeof(OcrTemplate);
    cudaMalloc(&d_templates, bytes);
    cudaMemcpy(d_templates, hostTemplates.data(), bytes, cudaMemcpyHostToDevice);
    isLoaded = true;
    std::cout << "[CUDA CLASSIFIER] " << hostTemplates.size() << " adet şablon GPU belleğine aktarıldı.\n";
}

void CudaOcrClassifier::freeClassifier() {
    if (d_templates) {
        cudaFree(d_templates);
        d_templates = nullptr;
    }
    isLoaded = false;
}

std::vector<RecognitionResult> CudaOcrClassifier::classifyCharacters(
    const unsigned char* d_binaryInput, 
    int imgWidth,
    const std::vector<BoundingBox>& hostBoxes
) {
    int numBoxes = hostBoxes.size();
    if (numBoxes == 0) {
        return std::vector<RecognitionResult>();
    }

    if (!isLoaded || d_templates == nullptr) {
        std::cerr << "[HATA] Şablonlar yüklenmeden sınıflandırma başlatılamaz.\n";
        return std::vector<RecognitionResult>(numBoxes, RecognitionResult{'?', 0.0f});
    }

    // 1. Kutuları GPU'ya kopyala
    BoundingBox* d_boxes;
    cudaMalloc(&d_boxes, numBoxes * sizeof(BoundingBox));
    cudaMemcpy(d_boxes, hostBoxes.data(), numBoxes * sizeof(BoundingBox), cudaMemcpyHostToDevice);

    // 2. Çıktı alanını GPU'da oluştur
    RecognitionResult* d_results;
    cudaMalloc(&d_results, numBoxes * sizeof(RecognitionResult));

    // 3. Kernel Parametrelerini ayarla
    int threadsPerBlock = 256;
    int numBlocks = (numBoxes + threadsPerBlock - 1) / threadsPerBlock;

    templateMatchingKernel<<<numBlocks, threadsPerBlock>>>(
        d_binaryInput, 
        imgWidth, 
        d_boxes, 
        numBoxes, 
        d_templates, 
        NUM_TEMPLATES, 
        d_results
    );
    cudaDeviceSynchronize();

    // 4. Sonuçları CPU'ya geri kopyala
    std::vector<RecognitionResult> hostResults(numBoxes);
    cudaMemcpy(hostResults.data(), d_results, numBoxes * sizeof(RecognitionResult), cudaMemcpyDeviceToHost);

    // Temizlik
    cudaFree(d_boxes);
    cudaFree(d_results);

    return hostResults;
}
