#include "utils.h"
#include <iostream>
#include <fstream>
#include <cmath>
#include <cuda_runtime.h>

namespace Utils {

    void printCudaDeviceInfo() {
        int deviceCount = 0;
        cudaError_t err = cudaGetDeviceCount(&deviceCount);

        if (err != cudaSuccess) {
            std::cout << "[CUDA Warning]: CUDA GPU aygıtı bulunamadı veya sürücü yüklü değil. Sadece CPU modunda çalıştırılabilir.\n";
            return;
        }

        std::cout << "=========================================================\n";
        std::cout << "                 CUDA DONANIM BİLGİLERİ                  \n";
        std::cout << "=========================================================\n";
        std::cout << "Toplam CUDA Destekli GPU Sayısı: " << deviceCount << "\n";

        for (int i = 0; i < deviceCount; ++i) {
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, i);
            std::cout << "GPU Aygıt ID: " << i << " - " << prop.name << "\n";
            std::cout << "  - Compute Capability:        " << prop.major << "." << prop.minor << "\n";
            std::cout << "  - Toplam Global Bellek (MB): " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
            std::cout << "  - Multiprocessor Sayısı (SM):" << prop.multiProcessorCount << "\n";
            std::cout << "  - Blok Başına Max Thread:    " << prop.maxThreadsPerBlock << "\n";
            std::cout << "  - Warp Boyutu:               " << prop.warpSize << "\n";
            std::cout << "  - Blok Başına Shared Memory: " << (prop.sharedMemPerBlock / 1024.0) << " KB\n";
            std::cout << "  - Regs per Block:            " << prop.regsPerBlock << "\n";
            std::cout << "  - Bellek Veri Yolu (Bits):   " << prop.memoryBusWidth << " bits\n";
        }
        std::cout << "=========================================================\n\n";
    }

    bool compareImages(const unsigned char* imgA, const unsigned char* imgB, int size, double tolerance) {
        int mismatchCount = 0;
        for (int i = 0; i < size; ++i) {
            if (std::abs(imgA[i] - imgB[i]) > 0) {
                mismatchCount++;
            }
        }

        double errorRate = static_cast<double>(mismatchCount) / size;
        std::cout << "Piksel Karşılaştırma Analizi:\n";
        std::cout << "  - Toplam Piksel: " << size << "\n";
        std::cout << "  - Eşleşmeyen Piksel Sayısı: " << mismatchCount << "\n";
        std::cout << "  - Hata Oranı: " << (errorRate * 100.0) << "%\n";

        return errorRate <= tolerance;
    }

    void exportToCSV(const std::string& filename, const std::string& data) {
        std::ofstream file(filename, std::ios::app);
        if (file.is_open()) {
            file << data << "\n";
            file.close();
            std::cout << "Performans verileri '" << filename << "' dosyasına yazıldı.\n";
        } else {
            std::cerr << "Hata: CSV dosyası yazılamadı: " << filename << "\n";
        }
    }
}
