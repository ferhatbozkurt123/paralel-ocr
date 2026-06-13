#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>
#include "sequential_preprocessor.h"
#include "cuda_preprocessor.h"
#include "ocr_segmenter.h"
#include "cuda_ocr_classifier.h"
#include "ocr_templates.h"
#include "cuda_otsu_binarizer.h"
#include "cuda_sobel_filter.h"
#include "cuda_morphology.h"
#include "ocr_postprocessor.h"
#include "ocr_orientation_corrector.h"
#include "ocr_feature_extractor.h"
#include "utils.h"

void runSingleBenchmark(const std::string& imagePath, int windowSize, float k) {
    std::cout << "Görüntü İşleniyor: " << imagePath << "\n";
    
    // 1. OpenCV ile görüntüyü oku
    cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "[HATA] Görüntü dosyası yüklenemedi: " << imagePath << "\n";
        return;
    }

    int width = src.cols;
    int height = src.rows;
    int totalPixels = width * height;
    std::cout << "Çözünürlük: " << width << "x" << height << " (" << (totalPixels / 1e6) << " Megapiksel)\n\n";

    // -------------------------------------------------------------------------
    // CPU ARDIŞIK (SEQUENTIAL) YÜRÜTME
    // -------------------------------------------------------------------------
    std::cout << "[CPU] Ardışık işlemler başlatılıyor...\n";
    PerformanceTimer cpuTimer;
    
    cpuTimer.start();
    Image grayCpu = SequentialPreprocessor::toGrayscale(src.data, width, height);
    CpuImage rawCpuImg = {grayCpu.data, grayCpu.width, grayCpu.height};
    CpuImage deskewedCpu = OcrOrientationCorrector::deskewDocument(rawCpuImg);
    Image grayDeskewed = {deskewedCpu.data, deskewedCpu.width, deskewedCpu.height};
    Image filteredCpu = SequentialPreprocessor::applyMedianFilter(grayDeskewed, 3);
    Image binaryCpu = SequentialPreprocessor::applySauvolaBinarization(filteredCpu, windowSize, k);
    double cpuTimeMs = cpuTimer.stop();
    
    std::cout << "[CPU] Toplam Ön İşleme Süresi: " << cpuTimeMs << " ms\n\n";

    // -------------------------------------------------------------------------
    // GPU PARALEL (CUDA) YÜRÜTME
    // -------------------------------------------------------------------------
    std::cout << "[GPU] Paralel işlemler başlatılıyor...\n";
    
    // GPU'da Giriş RGB verisi için alan ayırma
    unsigned char* d_rgb;
    cudaMalloc(&d_rgb, width * height * 3 * sizeof(unsigned char));
    cudaMemcpy(d_rgb, src.data, width * height * 3 * sizeof(unsigned char), cudaMemcpyHostToDevice);

    // Çıktı tamponları (buffers) oluşturma
    GpuImage d_gray, d_filtered, d_binary;
    CudaPreprocessor::allocateDeviceImage(d_gray, width, height);
    CudaPreprocessor::allocateDeviceImage(d_filtered, width, height);
    CudaPreprocessor::allocateDeviceImage(d_binary, width, height);

    // CUDA Kernel Isınma Turu (Warming up - İlk çalıştırma gecikmesini önlemek için)
    CudaPreprocessor::toGrayscale(d_rgb, d_gray);
    cudaDeviceSynchronize();

    // Zamanlayıcıyı Başlat
    CudaTimer gpuTimer;
    gpuTimer.start();

    // CUDA Ön İşleme Adımları
    CudaPreprocessor::toGrayscale(d_rgb, d_gray);
    CudaPreprocessor::applyMedianFilter(d_gray, d_filtered, 3);
    CudaPreprocessor::applySauvolaBinarization(d_filtered, d_binary, windowSize, k);

    float gpuTimeMs = gpuTimer.stop();
    std::cout << "[GPU] Toplam Ön İşleme Süresi: " << gpuTimeMs << " ms\n\n";

    // -------------------------------------------------------------------------
    // GPU PARALEL SOBEL KENAR FILTRESI YÜRÜTME
    // -------------------------------------------------------------------------
    std::cout << "[GPU] Paralel Sobel Kenar Algılama başlatılıyor...\n";
    GpuImage d_sobel;
    CudaPreprocessor::allocateDeviceImage(d_sobel, width, height);

    CudaTimer sobelTimer;
    sobelTimer.start();
    CudaSobelFilter::applySobelFilter(d_filtered, d_sobel);
    float sobelTimeMs = sobelTimer.stop();
    std::cout << "[GPU] Sobel Filtre Süresi: " << sobelTimeMs << " ms\n\n";

    cv::Mat resultSobelGpu(height, width, CV_8UC1);
    cudaMemcpy(resultSobelGpu.data, d_sobel.d_data, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cv::imwrite("output_gpu_sobel.png", resultSobelGpu);

    // -------------------------------------------------------------------------
    // GPU PARALEL OTSU BINARIZATION YÜRÜTME
    // -------------------------------------------------------------------------
    std::cout << "[GPU] Paralel Otsu Binarizasyon başlatılıyor...\n";
    GpuImage d_otsuOut;
    CudaPreprocessor::allocateDeviceImage(d_otsuOut, width, height);

    CudaTimer otsuTimer;
    otsuTimer.start();
    int otsuThreshold = CudaOtsuBinarizer::applyOtsuBinarization(d_filtered, d_otsuOut);
    float otsuTimeMs = otsuTimer.stop();
    std::cout << "[GPU] Otsu Binarizasyon Süresi: " << otsuTimeMs << " ms (Hesaplanan Eşik: " << otsuThreshold << ")\n\n";

    // Sonuç verilerini GPU'dan Host belleğe geri kopyala
    cv::Mat resultGpu(height, width, CV_8UC1);
    cudaMemcpy(resultGpu.data, d_binary.d_data, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    cv::Mat resultOtsuGpu(height, width, CV_8UC1);
    cudaMemcpy(resultOtsuGpu.data, d_otsuOut.d_data, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cv::imwrite("output_gpu_otsu.png", resultOtsuGpu);

    // -------------------------------------------------------------------------
    // GPU PARALEL MORFOLOJIK OPERASYONLAR YÜRÜTME
    // -------------------------------------------------------------------------
    std::cout << "[GPU] Paralel Morfolojik Filtreler (Dilation/Erosion) başlatılıyor...\n";
    GpuImage d_dilated, d_eroded;
    CudaPreprocessor::allocateDeviceImage(d_dilated, width, height);
    CudaPreprocessor::allocateDeviceImage(d_eroded, width, height);

    CudaTimer morphTimer;
    morphTimer.start();
    CudaMorphology::dilate(d_binary, d_dilated, 3);
    CudaMorphology::erode(d_dilated, d_eroded, 3);
    float morphTimeMs = morphTimer.stop();
    std::cout << "[GPU] Morfolojik Operasyonlar Süresi: " << morphTimeMs << " ms\n\n";

    cv::Mat resultDilatedGpu(height, width, CV_8UC1);
    cudaMemcpy(resultDilatedGpu.data, d_dilated.d_data, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cv::imwrite("output_gpu_dilated.png", resultDilatedGpu);

    // -------------------------------------------------------------------------
    // DOĞRULAMA VE HIZLANMA ORANI (SPEEDUP) ANALİZİ
    // -------------------------------------------------------------------------
    double speedup = cpuTimeMs / gpuTimeMs;
    std::cout << "---------------------------------------------------------\n";
    std::cout << "PERFORMANS SONUÇLARI:\n";
    std::cout << "  - CPU Süresi: " << cpuTimeMs << " ms\n";
    std::cout << "  - GPU Süresi: " << gpuTimeMs << " ms\n";
    std::cout << "  - Elde Edilen Hızlanma (Speedup): " << speedup << "x\n";
    std::cout << "---------------------------------------------------------\n";

    // CPU ve GPU çıktılarının doğruluğunu karşılaştır
    bool match = Utils::compareImages(binaryCpu.data.data(), resultGpu.data, totalPixels);
    if (match) {
        std::cout << "[DOĞRULAMA BAŞARILI]: GPU çıktısı CPU sıralı çıktısıyla 100% uyuşmaktadır.\n";
    } else {
        std::cout << "[UYARI]: GPU ve CPU çıktıları arasında hafif sapmalar mevcut.\n";
    }

    // Sonuç görsel kaydetme
    cv::imwrite("output_cpu_binarized.png", cv::Mat(height, width, CV_8UC1, binaryCpu.data.data()));
    cv::imwrite("output_gpu_binarized.png", resultGpu);
    std::cout << "Binarize edilmiş çıktılar diske kaydedildi.\n\n";

    // -------------------------------------------------------------------------
    // METİN VE KARAKTER SEGMENTASYONU (OCR ÖNCESİ SATIR/KARAKTER BULMA)
    // -------------------------------------------------------------------------
    std::cout << "[ANALİZ] Segmentasyon motoru başlatılıyor...\n";
    std::vector<TextLine> segmentedLines = OcrSegmenter::segmentDocument(binaryCpu, 5, 2);
    OcrSegmenter::printSegmentationStats(segmentedLines);

    // Segmentasyon kutularını çiz ve diske kaydet
    std::vector<unsigned char> boxedImgData = OcrSegmenter::drawSegmentationBoxes(filteredCpu, segmentedLines);
    cv::Mat boxedImg(height, width, CV_8UC3, boxedImgData.data());
    cv::imwrite("output_segmented_boxes.png", boxedImg);
    std::cout << "Segmentasyon kutuları 'output_segmented_boxes.png' olarak diske kaydedildi.\n\n";

    // -------------------------------------------------------------------------
    // PARALEL KARAKTER TANIMA (OCR) MODÜLÜ
    // -------------------------------------------------------------------------
    std::cout << "[ANALİZ] Paralel CUDA OCR Sınıflandırıcı başlatılıyor...\n";
    
    std::vector<BoundingBox> charBoxes;
    for (const auto& line : segmentedLines) {
        charBoxes.push_back(line.lineBox);
    }
    
    std::vector<OcrTemplate> hostTemplates = OcrTemplateGenerator::generateDefaultTemplates();
    CudaOcrClassifier::loadTemplates(hostTemplates);

    std::vector<RecognitionResult> ocrResults = CudaOcrClassifier::classifyCharacters(
        d_binary.d_data, 
        width, 
        charBoxes
    );

    std::cout << "\n=========================================================\n";
    std::cout << "PARALEL ŞABLON EŞLEŞTİRME (OCR) SONUÇLARI:\n";
    for (size_t i = 0; i < ocrResults.size(); ++i) {
        std::cout << "  - Bölge [" << i << "]: Tanınan Karakter = '" 
                  << ocrResults[i].recognizedChar << "' | Eşleşme Güveni = " 
                  << (ocrResults[i].confidence * 100.0f) << "%\n";
    }
    std::cout << "=========================================================\n\n";

    CudaOcrClassifier::freeClassifier();

    // -------------------------------------------------------------------------
    // GEOMETRIK VE TOPOLOJIK ÖZNITELIK ÇIKARIMI (FEATURE EXTRACTION)
    // -------------------------------------------------------------------------
    std::cout << "[ANALİZ] Karakter Öznitelik Çıkarıcı başlatılıyor...\n";
    for (size_t i = 0; i < charBoxes.size(); ++i) {
        OcrFeatures feats = OcrFeatureExtractor::extractFeatures(grayCpu.data, width, charBoxes[i]);
        std::cout << "  - Bölge [" << i << "] Öznitelikleri:\n"
                  << "    * En-Boy Oranı: " << feats.aspect_ratio << "\n"
                  << "    * Doluluk Faktörü: " << feats.fill_factor << "\n"
                  << "    * Euler Sayısı: " << feats.euler_number << "\n"
                  << "    * Hu Momentleri [0, 1]: [" << feats.hu_moments[0] << ", " << feats.hu_moments[1] << "]\n";
    }
    std::cout << "---------------------------------------------------------\n\n";

    // -------------------------------------------------------------------------
    // DİL MODELLEMESİ VE DÜZELTME (POST-PROCESSOR - BK-TREE SPELING)
    // -------------------------------------------------------------------------
    std::cout << "[ANALİZ] BK-Tree Edit-Distance Yazım Düzeltme Modülü Başlatılıyor...\n";
    OcrPostprocessor postProcessor;
    
    std::vector<std::string> noisyWords = {"PARALEL", "CNDA", "ALGORTIM", "COMPUTIN", "THRADS", "RECOGNITON"};
    std::cout << "\nYAZIM DÜZELTME (POST-PROCESSING) SİMÜLASYONU:\n";
    std::cout << "---------------------------------------------------------\n";
    for (const auto& word : noisyWords) {
        std::string corrected = postProcessor.correctWord(word, 2);
        std::cout << "  - Hatalı OCR Çıktısı: \"" << word << "\" -> Düzeltilen Kelime: \"" << corrected << "\"\n";
    }
    std::cout << "---------------------------------------------------------\n\n";

    // CSV formatında dışa aktarma
    std::string csvHeader = "Resolution,CPU_Time_ms,GPU_Time_ms,Speedup";
    std::string csvData = std::to_string(width) + "x" + std::to_string(height) + "," + 
                          std::to_string(cpuTimeMs) + "," + 
                          std::to_string(gpuTimeMs) + "," + 
                          std::to_string(speedup);
    Utils::exportToCSV("speedup_report.csv", csvData);

    // GPU Belleklerini Temizle
    cudaFree(d_rgb);
    CudaPreprocessor::freeDeviceImage(d_gray);
    CudaPreprocessor::freeDeviceImage(d_filtered);
    CudaPreprocessor::freeDeviceImage(d_binary);
    CudaPreprocessor::freeDeviceImage(d_otsuOut);
    CudaPreprocessor::freeDeviceImage(d_sobel);
    CudaPreprocessor::freeDeviceImage(d_dilated);
    CudaPreprocessor::freeDeviceImage(d_eroded);
}

int main(int argc, char** argv) {
    Utils::printCudaDeviceInfo();

    if (argc < 2) {
        std::cout << "Kullanım: ./ocr_preprocessor <gorsel_yolu> [pencere_boyutu: varsayilan 15] [k_esigi: varsayilan 0.2]\n";
        return -1;
    }

    std::string imagePath = argv[1];
    int windowSize = (argc >= 3) ? std::stoi(argv[2]) : 15;
    float k = (argc >= 4) ? std::stof(argv[3]) : 0.2f;

    runSingleBenchmark(imagePath, windowSize, k);

    return 0;
}
