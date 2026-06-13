#ifndef UTILS_H
#define UTILS_H

#include <string>
#include <chrono>

/**
 * @class PerformanceTimer
 * @brief CPU işlemlerinin milisaniye cinsinden hassas süresini ölçen yardımcı sınıf.
 */
class PerformanceTimer {
public:
    void start() {
        m_start = std::chrono::high_resolution_clock::now();
    }

    double stop() {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - m_start).count();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
};

/**
 * @class CudaTimer
 * @brief GPU işlemlerinin (CUDA Kernel) hassas süresini ölçen yardımcı sınıf.
 */
class CudaTimer {
public:
    CudaTimer() {
        cudaEventCreate(&m_startEvent);
        cudaEventCreate(&m_stopEvent);
    }

    ~CudaTimer() {
        cudaEventDestroy(m_startEvent);
        cudaEventDestroy(m_stopEvent);
    }

    void start() {
        cudaEventRecord(m_startEvent, 0);
    }

    float stop() {
        cudaEventRecord(m_stopEvent, 0);
        cudaEventSynchronize(m_stopEvent);
        float elapsedMs = 0.0f;
        cudaEventElapsedTime(&elapsedMs, m_startEvent, m_stopEvent);
        return elapsedMs;
    }

private:
    cudaEvent_t m_startEvent;
    cudaEvent_t m_stopEvent;
};

// Yardımcı işlevler
namespace Utils {
    // GPU donanım bilgilerini ekrana yazdırır.
    void printCudaDeviceInfo();

    // İki görselin piksel düzeyinde doğruluğunu kontrol eder (Sequential vs Parallel testi).
    bool compareImages(const unsigned char* imgA, const unsigned char* imgB, int size, double tolerance = 0.01);

    // CSV formatında performans test verilerini diske yazar.
    void exportToCSV(const std::string& filename, const std::string& data);
}

#endif // UTILS_H
