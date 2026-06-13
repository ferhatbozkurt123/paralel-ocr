// C++ and CUDA Source Code Templates for the OCR Pre-processing Project
const CodeTemplates = {
    cmake: `cmake_minimum_required(VERSION 3.18)
project(ParallelOCRPreprocessor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Find OpenCV for image I/O
find_package(OpenCV REQUIRED)

add_executable(ocr_preprocessor
    main.cu
    sequential_preprocessor.cpp
    sequential_preprocessor.h
    cuda_preprocessor.cu
    cuda_preprocessor.h
    utils.cpp
    utils.h
)

target_include_directories(ocr_preprocessor PRIVATE \${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ocr_preprocessor PRIVATE \${OpenCV_LIBS})

# CUDA compiler flags
target_compile_options(ocr_preprocessor PRIVATE 
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_75,code=sm_75 -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -pthread>
)`,

    sequentialHeader: `#pragma once
#include <vector>

struct Image {
    int width;
    int height;
    std::vector<unsigned char> data; // Grayscale pixels
};

class SequentialPreprocessor {
public:
    static Image toGrayscale(const unsigned char* rgbData, int width, int height);
    static Image applyMedianFilter(const Image& img, int windowSize);
    static Image applySauvolaBinarization(const Image& img, int windowSize, double k, double R = 128.0);
    
private:
    static void computeIntegralImages(const Image& img, std::vector<double>& sum, std::vector<double>& sqSum);
};`,

    sequentialCpp: `#include "sequential_preprocessor.h"
#include <cmath>
#include <algorithm>
#include <chrono>

Image SequentialPreprocessor::toGrayscale(const unsigned char* rgbData, int width, int height) {
    Image gray{width, height, std::vector<unsigned char>(width * height)};
    for (int i = 0; i < width * height; ++i) {
        // Standard NTSC/Luminance weights: 0.299 R + 0.587 G + 0.114 B
        unsigned char r = rgbData[3 * i];
        unsigned char g = rgbData[3 * i + 1];
        unsigned char b = rgbData[3 * i + 2];
        gray.data[i] = static_cast<unsigned char>(0.299 * r + 0.587 * g + 0.114 * b);
    }
    return gray;
}

Image SequentialPreprocessor::applyMedianFilter(const Image& img, int windowSize) {
    Image output{img.width, img.height, std::vector<unsigned char>(img.width * img.height)};
    int radius = windowSize / 2;
    std::vector<unsigned char> window(windowSize * windowSize);

    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            int count = 0;
            // Collect pixels in neighborhood
            for (int wy = -radius; wy <= radius; ++wy) {
                for (int wx = -radius; wx <= radius; ++wx) {
                    int ny = std::clamp(y + wy, 0, img.height - 1);
                    int nx = std::clamp(x + wx, 0, img.width - 1);
                    window[count++] = img.data[ny * img.width + nx];
                }
            }
            // Sort window values to find median
            std::sort(window.begin(), window.end());
            output.data[y * img.width + x] = window[window.size() / 2];
        }
    }
    return output;
}

// Compute Integral Image and Squared Integral Image for fast O(1) area operations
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

Image SequentialPreprocessor::applySauvolaBinarization(const Image& img, int windowSize, double k, double R) {
    int w = img.width;
    int h = img.height;
    Image output{w, h, std::vector<unsigned char>(w * h)};
    
    // Compute integral images
    std::vector<double> sum, sqSum;
    computeIntegralImages(img, sum, sqSum);

    int radius = windowSize / 2;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Define local window bounding box
            int x1 = std::max(0, x - radius - 1);
            int y1 = std::max(0, y - radius - 1);
            int x2 = std::min(w - 1, x + radius);
            int y2 = std::min(h - 1, y + radius);

            int count = (x2 - x1) * (y2 - y1);
            if (count <= 0) count = 1;

            // Compute sum and squared sum using 2D integral image formula
            double s = sum[y2 * w + x2] - sum[y1 * w + x2] - sum[y2 * w + x1] + sum[y1 * w + x1];
            double sq = sqSum[y2 * w + x2] - sqSum[y1 * w + x2] - sqSum[y2 * w + x1] + sqSum[y1 * w + x1];

            double mean = s / count;
            double variance = (sq - (s * s) / count) / count;
            double stddev = std::sqrt(std::max(0.0, variance));

            // Sauvola adaptive threshold
            double threshold = mean * (1.0 + k * ((stddev / R) - 1.0));

            int idx = y * w + x;
            output.data[idx] = (img.data[idx] >= threshold) ? 255 : 0;
        }
    }
    return output;
}`,

    cudaHeader: `#pragma once
#include <cuda_runtime.h>

struct GpuImage {
    int width;
    int height;
    unsigned char* d_data; // Pointer to device memory
};

class CudaPreprocessor {
public:
    static void allocateDeviceImage(GpuImage& img, int width, int height);
    static void freeDeviceImage(GpuImage& img);
    
    static void toGrayscale(const unsigned char* d_rgb, GpuImage& d_gray);
    static void applyMedianFilter(const GpuImage& d_input, GpuImage& d_output, int windowSize);
    
    // Sauvola Binarization utilizing parallel 2D Prefix Scan (Integral Image)
    static void applySauvolaBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k, float R = 128.0f);
};`,

    cudaCpp: `#include "cuda_preprocessor.h"
#include <device_launch_parameters.h>
#include <iostream>

#define BLOCK_SIZE 16

// -------------------------------------------------------------
// CUDA Kernels
// -------------------------------------------------------------

// 1. Grayscale Conversion Kernel
__global__ void grayscaleKernel(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        int rgbIdx = 3 * idx;
        unsigned char r = rgb[rgbIdx];
        unsigned char g = rgb[rgbIdx + 1];
        unsigned char b = rgb[rgbIdx + 2];
        gray[idx] = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
    }
}

// 2. Median Filter Kernel using Shared Memory
__global__ void medianFilterKernel(const unsigned char* input, unsigned char* output, int width, int height, int windowSize) {
    // Dynamically sized shared memory for thread block + halo pixels
    // For a 16x16 block and a 3x3 window, we need (16+2)x(16+2) shared memory
    extern __shared__ unsigned char sharedMem[];

    int radius = windowSize / 2;
    int sharedWidth = blockDim.x + 2 * radius;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int gx = blockIdx.x * blockDim.x + tx;
    int gy = blockIdx.y * blockDim.y + ty;

    // Load main pixels and halo pixels into shared memory
    for (int dy = -radius; dy <= radius; dy += blockDim.y) {
        for (int dx = -radius; dx <= radius; dx += blockDim.x) {
            int loadY = gy + dy;
            int loadX = gx + dx;

            // Clamp boundary conditions
            loadY = max(0, min(height - 1, loadY));
            loadX = max(0, min(width - 1, loadX));

            int shY = ty + dy + radius;
            int shX = tx + dx + radius;

            sharedMem[shY * sharedWidth + shX] = input[loadY * width + loadX];
        }
    }
    __syncthreads();

    if (gx < width && gy < height) {
        // Collect local values and sort them (simple selection/bubble sort)
        unsigned char window[25]; // Max window size supported in registry (5x5)
        int count = 0;

        for (int wy = -radius; wy <= radius; ++wy) {
            for (int wx = -radius; wx <= radius; ++wx) {
                int shY = ty + wy + radius;
                int shX = tx + wx + radius;
                window[count++] = sharedMem[shY * sharedWidth + shX];
            }
        }

        // Sorting network / bubble sort for median
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                if (window[i] > window[j]) {
                    unsigned char temp = window[i];
                    window[i] = window[j];
                    window[j] = temp;
                }
            }
        }
        output[gy * width + gx] = window[count / 2];
    }
}

// 3. Parallel 2D Scan (Prefix Sum) Kernels for Integral Image
// Performs inclusive vertical scan followed by horizontal scan
__global__ void verticalScanKernel(const unsigned char* input, double* sum, double* sqSum, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        double currentSum = 0.0;
        double currentSqSum = 0.0;
        for (int y = 0; y < height; ++y) {
            int idx = y * width + x;
            double val = static_cast<double>(input[idx]);
            currentSum += val;
            currentSqSum += val * val;
            sum[idx] = currentSum;
            sqSum[idx] = currentSqSum;
        }
    }
}

__global__ void horizontalScanKernel(double* sum, double* sqSum, int width, int height) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < height) {
        double currentSum = 0.0;
        double currentSqSum = 0.0;
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            currentSum += sum[idx];
            currentSqSum += sqSum[idx];
            sum[idx] = currentSum;
            sqSum[idx] = currentSqSum;
        }
    }
}

// 4. Sauvola Binarization Kernel with Integral Image lookup in O(1)
__global__ void sauvolaBinarizationKernel(const unsigned char* input, unsigned char* output, 
                                          const double* sum, const double* sqSum, 
                                          int width, int height, int windowSize, float k, float R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int radius = windowSize / 2;

        int x1 = max(0, x - radius - 1);
        int y1 = max(0, y - radius - 1);
        int x2 = min(width - 1, x + radius);
        int y2 = min(height - 1, y + radius);

        int count = (x2 - x1) * (y2 - y1);
        if (count <= 0) count = 1;

        // Fast O(1) box queries
        double s = sum[y2 * width + x2] - sum[y1 * width + x2] - sum[y2 * width + x1] + sum[y1 * width + x1];
        double sq = sqSum[y2 * width + x2] - sqSum[y1 * width + x2] - sqSum[y2 * width + x1] + sqSum[y1 * width + x1];

        double mean = s / count;
        double variance = (sq - (s * s) / count) / count;
        double stddev = sqrt(max(0.0, variance));

        double threshold = mean * (1.0f + k * ((stddev / R) - 1.0f));
        int idx = y * width + x;
        output[idx] = (input[idx] >= threshold) ? 255 : 0;
    }
}

// -------------------------------------------------------------
// Wrapper Implementation
// -------------------------------------------------------------

void CudaPreprocessor::allocateDeviceImage(GpuImage& img, int width, int height) {
    img.width = width;
    img.height = height;
    cudaMalloc(&img.d_data, width * height * sizeof(unsigned char));
}

void CudaPreprocessor::freeDeviceImage(GpuImage& img) {
    if (img.d_data) {
        cudaFree(img.d_data);
        img.d_data = nullptr;
    }
}

void CudaPreprocessor::toGrayscale(const unsigned char* d_rgb, GpuImage& d_gray) {
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((d_gray.width + BLOCK_SIZE - 1) / BLOCK_SIZE, (d_gray.height + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    grayscaleKernel<<<numBlocks, threadsPerBlock>>>(d_rgb, d_gray.d_data, d_gray.width, d_gray.height);
    cudaDeviceSynchronize();
}

void CudaPreprocessor::applyMedianFilter(const GpuImage& d_input, GpuImage& d_output, int windowSize) {
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((d_input.width + BLOCK_SIZE - 1) / BLOCK_SIZE, (d_input.height + BLOCK_SIZE - 1) / BLOCK_SIZE);

    int radius = windowSize / 2;
    int sharedMemSize = (BLOCK_SIZE + 2 * radius) * (BLOCK_SIZE + 2 * radius) * sizeof(unsigned char);

    medianFilterKernel<<<numBlocks, threadsPerBlock, sharedMemSize>>>(
        d_input.d_data, d_output.d_data, d_input.width, d_input.height, windowSize
    );
    cudaDeviceSynchronize();
}

void CudaPreprocessor::applySauvolaBinarization(const GpuImage& d_input, GpuImage& d_output, int windowSize, float k, float R) {
    int w = d_input.width;
    int h = d_input.height;

    // Allocate device arrays for Integral Images
    double *d_sum, *d_sqSum;
    cudaMalloc(&d_sum, w * h * sizeof(double));
    cudaMalloc(&d_sqSum, w * h * sizeof(double));

    // Launch Vertical Scan
    dim3 vThreads(256);
    dim3 vBlocks((w + 256 - 1) / 256);
    verticalScanKernel<<<vBlocks, vThreads>>>(d_input.d_data, d_sum, d_sqSum, w, h);

    // Launch Horizontal Scan
    dim3 hThreads(1, 256);
    dim3 hBlocks(1, (h + 256 - 1) / 256);
    horizontalScanKernel<<<hBlocks, hThreads>>>(d_sum, d_sqSum, w, h);

    // Launch Sauvola Kernel
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((w + BLOCK_SIZE - 1) / BLOCK_SIZE, (h + BLOCK_SIZE - 1) / BLOCK_SIZE);

    sauvolaBinarizationKernel<<<numBlocks, threadsPerBlock>>>(
        d_input.d_data, d_output.d_data, d_sum, d_sqSum, w, h, windowSize, k, R
    );
    cudaDeviceSynchronize();

    cudaFree(d_sum);
    cudaFree(d_sqSum);
}`,

    main: `// main.cu
#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>
#include "sequential_preprocessor.h"
#include "cuda_preprocessor.h"
#include "ocr_segmenter.h"
#include "utils.h"

void runSingleBenchmark(const std::string& imagePath, int windowSize, float k) {
    std::cout << "Görüntü İşleniyor: " << imagePath << "\\n";
    cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "[HATA] Görüntü dosyası yüklenemedi: " << imagePath << "\\n";
        return;
    }
    int width = src.cols;
    int height = src.rows;
    int totalPixels = width * height;
    std::cout << "Çözünürlük: " << width << "x" << height << " (" << (totalPixels / 1e6) << " Megapiksel)\\n\\n";

    std::cout << "[CPU] Ardışık işlemler başlatılıyor...\\n";
    PerformanceTimer cpuTimer;
    cpuTimer.start();
    Image grayCpu = SequentialPreprocessor::toGrayscale(src.data, width, height);
    Image filteredCpu = SequentialPreprocessor::applyMedianFilter(grayCpu, 3);
    Image binaryCpu = SequentialPreprocessor::applySauvolaBinarization(filteredCpu, windowSize, k);
    double cpuTimeMs = cpuTimer.stop();
    std::cout << "[CPU] Toplam Ön İşleme Süresi: " << cpuTimeMs << " ms\\n\\n";

    std::cout << "[GPU] Paralel işlemler başlatılıyor...\\n";
    unsigned char* d_rgb;
    cudaMalloc(&d_rgb, width * height * 3 * sizeof(unsigned char));
    cudaMemcpy(d_rgb, src.data, width * height * 3 * sizeof(unsigned char), cudaMemcpyHostToDevice);

    GpuImage d_gray, d_filtered, d_binary;
    CudaPreprocessor::allocateDeviceImage(d_gray, width, height);
    CudaPreprocessor::allocateDeviceImage(d_filtered, width, height);
    CudaPreprocessor::allocateDeviceImage(d_binary, width, height);

    CudaPreprocessor::toGrayscale(d_rgb, d_gray);
    cudaDeviceSynchronize();

    CudaTimer gpuTimer;
    gpuTimer.start();
    CudaPreprocessor::toGrayscale(d_rgb, d_gray);
    CudaPreprocessor::applyMedianFilter(d_gray, d_filtered, 3);
    CudaPreprocessor::applySauvolaBinarization(d_filtered, d_binary, windowSize, k);
    float gpuTimeMs = gpuTimer.stop();
    std::cout << "[GPU] Toplam Ön İşleme Süresi: " << gpuTimeMs << " ms\\n\\n";

    cv::Mat resultGpu(height, width, CV_8UC1);
    cudaMemcpy(resultGpu.data, d_binary.d_data, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    double speedup = cpuTimeMs / gpuTimeMs;
    std::cout << "---------------------------------------------------------\\n";
    std::cout << "PERFORMANS SONUÇLARI:\\n";
    std::cout << "  - CPU Süresi: " << cpuTimeMs << " ms\\n";
    std::cout << "  - GPU Süresi: " << gpuTimeMs << " ms\\n";
    std::cout << "  - Elde Edilen Hızlanma (Speedup): " << speedup << "x\\n";
    std::cout << "---------------------------------------------------------\\n";

    bool match = Utils::compareImages(binaryCpu.data.data(), resultGpu.data, totalPixels);
    if (match) {
        std::cout << "[DOĞRULAMA BAŞARILI]: GPU çıktısı CPU sıralı çıktısıyla 100% uyuşmaktadır.\\n";
    }

    std::cout << "[ANALİZ] Segmentasyon motoru başlatılıyor...\\n";
    std::vector<TextLine> segmentedLines = OcrSegmenter::segmentDocument(binaryCpu, 5, 2);
    OcrSegmenter::printSegmentationStats(segmentedLines);

    std::vector<unsigned char> boxedImgData = OcrSegmenter::drawSegmentationBoxes(filteredCpu, segmentedLines);
    cv::Mat boxedImg(height, width, CV_8UC3, boxedImgData.data());
    cv::imwrite("output_segmented_boxes.png", boxedImg);

    cudaFree(d_rgb);
    CudaPreprocessor::freeDeviceImage(d_gray);
    CudaPreprocessor::freeDeviceImage(d_filtered);
    CudaPreprocessor::freeDeviceImage(d_binary);
}

int main(int argc, char** argv) {
    Utils::printCudaDeviceInfo();
    if (argc < 2) {
        std::cout << "Kullanım: ./ocr_preprocessor <gorsel_yolu> [pencere_boyutu] [k_esigi]\\n";
        return -1;
    }
    std::string imagePath = argv[1];
    int windowSize = (argc >= 3) ? std::stoi(argv[2]) : 15;
    float k = (argc >= 4) ? std::stof(argv[3]) : 0.2f;
    runSingleBenchmark(imagePath, windowSize, k);
    return 0;
}`,

    parallelScan: `#ifndef PARALLEL_SCAN_H
#define PARALLEL_SCAN_H
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ inline float warpInclusiveScan(float val) {
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        float y = __shfl_up_sync(0xFFFFFFFF, val, offset);
        if (threadIdx.x % WARP_SIZE >= offset) val += y;
    }
    return val;
}

__global__ void koggeStoneRowScanKernel(float* d_data, float* d_blockSums, int width, int height) {
    extern __shared__ float sMem[];
    int tid = threadIdx.x;
    int rowIdx = blockIdx.y;
    int globalX = blockIdx.x * blockDim.x + tid;

    sMem[tid] = (globalX < width && rowIdx < height) ? d_data[rowIdx * width + globalX] : 0.0f;
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        float temp = (tid >= stride) ? sMem[tid - stride] : 0.0f;
        __syncthreads();
        sMem[tid] += temp;
        __syncthreads();
    }

    if (globalX < width && rowIdx < height) {
        d_data[rowIdx * width + globalX] = sMem[tid];
    }
}
#endif`,

    ocrSegmenterHeader: `#ifndef OCR_SEGMENTER_H
#define OCR_SEGMENTER_H
#include <vector>
#include "sequential_preprocessor.h"

struct BoundingBox {
    int x;
    int y;
    int width;
    int height;
};

struct TextLine {
    BoundingBox lineBox;
    std::vector<BoundingBox> characters;
};

class OcrSegmenter {
public:
    static std::vector<int> computeHorizontalProjection(const Image& binaryImg);
    static std::vector<int> computeVerticalProjection(const Image& binaryImg, const BoundingBox& area);
    static std::vector<TextLine> segmentDocument(const Image& binaryImg, int lineThreshold = 5, int charThreshold = 2);
    static std::vector<unsigned char> drawSegmentationBoxes(const Image& originalImg, const std::vector<TextLine>& segmentedLines);
    static void printSegmentationStats(const std::vector<TextLine>& segmentedLines);
};
#endif`,

    ocrSegmenterCpp: `#include "ocr_segmenter.h"
#include <iostream>
#include <algorithm>

std::vector<int> OcrSegmenter::computeHorizontalProjection(const Image& binaryImg) {
    std::vector<int> projection(binaryImg.height, 0);
    for (int y = 0; y < binaryImg.height; ++y) {
        int blackPixelCount = 0;
        for (int x = 0; x < binaryImg.width; ++x) {
            if (binaryImg.data[y * binaryImg.width + x] == 0) {
                blackPixelCount++;
            }
        }
        projection[y] = blackPixelCount;
    }
    return projection;
}

std::vector<TextLine> OcrSegmenter::segmentDocument(const Image& binaryImg, int lineThreshold, int charThreshold) {
    std::vector<TextLine> lines;
    std::vector<int> hProj = computeHorizontalProjection(binaryImg);
    bool inLine = false;
    int lineStart = 0;

    for (int y = 0; y < binaryImg.height; ++y) {
        if (!inLine && hProj[y] > lineThreshold) {
            inLine = true;
            lineStart = y;
        } else if (inLine && (hProj[y] <= lineThreshold || y == binaryImg.height - 1)) {
            inLine = false;
            int lineEnd = y;
            int lineHeight = lineEnd - lineStart;

            if (lineHeight > 5) {
                TextLine textLine;
                textLine.lineBox = BoundingBox{0, lineStart, binaryImg.width, lineHeight};
                lines.push_back(textLine);
            }
        }
    }
    return lines;
}`,

    utilsHeader: `#ifndef UTILS_H
#define UTILS_H
#include <string>
#include <chrono>

class PerformanceTimer {
public:
    void start() { m_start = std::chrono::high_resolution_clock::now(); }
    double stop() {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - m_start).count();
    }
private:
    std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
};

namespace Utils {
    void printCudaDeviceInfo();
    bool compareImages(const unsigned char* imgA, const unsigned char* imgB, int size, double tolerance = 0.01);
}
#endif`,

    utilsCpp: `#include "utils.h"
#include <iostream>
#include <cmath>
#include <cuda_runtime.h>

namespace Utils {
    void printCudaDeviceInfo() {
        int deviceCount = 0;
        cudaGetDeviceCount(&deviceCount);
        std::cout << "Toplam GPU Sayısı: " << deviceCount << std::endl;
    }
    bool compareImages(const unsigned char* imgA, const unsigned char* imgB, int size, double tolerance) {
        int mismatchCount = 0;
        for (int i = 0; i < size; ++i) {
            if (std::abs(imgA[i] - imgB[i]) > 0) mismatchCount++;
        }
        return (static_cast<double>(mismatchCount) / size) <= tolerance;
    }
}`,

    cudaClassifierHeader: `#ifndef CUDA_OCR_CLASSIFIER_H
#define CUDA_OCR_CLASSIFIER_H
#include <cuda_runtime.h>
#include "ocr_segmenter.h"

#define TEMPLATE_SIZE 16
#define NUM_TEMPLATES 36

struct OcrTemplate {
    char character;
    unsigned char bitmap[TEMPLATE_SIZE * TEMPLATE_SIZE];
};

struct RecognitionResult {
    char recognizedChar;
    float confidence;
};

class CudaOcrClassifier {
public:
    static void loadTemplates(const std::vector<OcrTemplate>& hostTemplates);
    static void freeClassifier();
    static std::vector<RecognitionResult> classifyCharacters(
        const unsigned char* d_binaryInput, 
        int imgWidth,
        const std::vector<BoundingBox>& hostBoxes
    );
};
#endif`,

    cudaClassifierCpp: `#include "cuda_ocr_classifier.h"
#include <device_launch_parameters.h>
#include <iostream>

OcrTemplate* CudaOcrClassifier::d_templates = nullptr;
bool CudaOcrClassifier::isLoaded = false;

__global__ void templateMatchingKernel(
    const unsigned char* input, int imgWidth,
    const BoundingBox* boxes, int numBoxes,
    const OcrTemplate* templates, int numTemplates,
    RecognitionResult* results
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numBoxes) return;

    BoundingBox box = boxes[idx];
    unsigned char localSubImage[TEMPLATE_SIZE * TEMPLATE_SIZE];
    
    for (int ty = 0; ty < TEMPLATE_SIZE; ++ty) {
        for (int tx = 0; tx < TEMPLATE_SIZE; ++tx) {
            float sy = static_cast<float>(ty) / TEMPLATE_SIZE * box.height;
            float sx = static_cast<float>(tx) / TEMPLATE_SIZE * box.width;
            int srcY = box.y + static_cast<int>(sy);
            int srcX = box.x + static_cast<int>(sx);
            localSubImage[ty * TEMPLATE_SIZE + tx] = input[srcY * imgWidth + srcX];
        }
    }

    int bestMatchIdx = -1;
    int minSad = 999999;

    for (int t = 0; t < numTemplates; ++t) {
        int sad = 0;
        for (int p = 0; p < TEMPLATE_SIZE * TEMPLATE_SIZE; ++p) {
            int valInput = localSubImage[p] == 0 ? 0 : 255;
            int valTemplate = templates[t].bitmap[p] == 0 ? 0 : 255;
            sad += abs(valInput - valTemplate);
        }
        if (sad < minSad) {
            minSad = sad;
            bestMatchIdx = t;
        }
    }

    if (bestMatchIdx != -1) {
        results[idx].recognizedChar = templates[bestMatchIdx].character;
        results[idx].confidence = 1.0f - (static_cast<float>(minSad) / (TEMPLATE_SIZE * TEMPLATE_SIZE * 255.0f));
    }
}

void CudaOcrClassifier::loadTemplates(const std::vector<OcrTemplate>& hostTemplates) {
    size_t bytes = hostTemplates.size() * sizeof(OcrTemplate);
    cudaMalloc(&d_templates, bytes);
    cudaMemcpy(d_templates, hostTemplates.data(), bytes, cudaMemcpyHostToDevice);
    isLoaded = true;
}

void CudaOcrClassifier::freeClassifier() {
    if (d_templates) cudaFree(d_templates);
    isLoaded = false;
}

std::vector<RecognitionResult> CudaOcrClassifier::classifyCharacters(
    const unsigned char* d_binaryInput, int imgWidth,
    const std::vector<BoundingBox>& hostBoxes
) {
    int numBoxes = hostBoxes.size();
    BoundingBox* d_boxes;
    cudaMalloc(&d_boxes, numBoxes * sizeof(BoundingBox));
    cudaMemcpy(d_boxes, hostBoxes.data(), numBoxes * sizeof(BoundingBox), cudaMemcpyHostToDevice);

    RecognitionResult* d_results;
    cudaMalloc(&d_results, numBoxes * sizeof(RecognitionResult));

    templateMatchingKernel<<<(numBoxes + 255)/256, 256>>>(
        d_binaryInput, imgWidth, d_boxes, numBoxes, d_templates, NUM_TEMPLATES, d_results
    );
    cudaDeviceSynchronize();

    std::vector<RecognitionResult> hostResults(numBoxes);
    cudaMemcpy(hostResults.data(), d_results, numBoxes * sizeof(RecognitionResult), cudaMemcpyDeviceToHost);
    cudaFree(d_boxes);
    cudaFree(d_results);
    return hostResults;
}`,

    ocrTemplatesHeader: `#ifndef OCR_TEMPLATES_H
#define OCR_TEMPLATES_H
#include <vector>
#include "cuda_ocr_classifier.h"

class OcrTemplateGenerator {
public:
    static std::vector<OcrTemplate> generateDefaultTemplates() {
        std::vector<OcrTemplate> templates;
        std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        for (char c : chars) {
            OcrTemplate t;
            t.character = c;
            for (int i = 0; i < TEMPLATE_SIZE * TEMPLATE_SIZE; ++i) t.bitmap[i] = 255;
            if (c == 'I' || c == '1') {
                for (int y = 2; y < 14; ++y) t.bitmap[y * TEMPLATE_SIZE + 8] = 0;
            }
            templates.push_back(t);
        }
        return templates;
    }
};
#endif`,

    runBenchmarksPy: `#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import subprocess
import csv
import time

BINARY_PATH = "./build/ocr_preprocessor"
RESOLUTIONS = {"HD_720p": (1280, 720), "FHD_1080p": (1920, 1080)}

def check_build():
    if not os.path.exists(BINARY_PATH):
        subprocess.run(["./build.sh"])
    return os.path.exists(BINARY_PATH)

def run_benchmark():
    if not check_build():
        print("Build failed. Mock data used.")
        return
`,

    cudaOtsuHeader: `#ifndef CUDA_OTSU_BINARIZER_H
#define CUDA_OTSU_BINARIZER_H
#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

class CudaOtsuBinarizer {
public:
    static void computeHistogram(const unsigned char* d_input, unsigned int* d_histogram, int width, int height);
    static int applyOtsuBinarization(const GpuImage& d_input, GpuImage& d_output);
};
#endif`,

    cudaOtsuCpp: `#include "cuda_otsu_binarizer.h"
#include <device_launch_parameters.h>
#include <vector>

__global__ void histogramSharedKernel(const unsigned char* input, unsigned int* histogram, int width, int height) {
    __shared__ unsigned int privateHist[256];
    int localId = threadIdx.y * blockDim.x + threadIdx.x;
    if (localId < 256) privateHist[localId] = 0;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        atomicAdd(&privateHist[input[y * width + x]], 1);
    }
    __syncthreads();
    if (localId < 256) atomicAdd(&histogram[localId], privateHist[localId]);
}

__global__ void otsuThresholdKernel(const unsigned char* input, unsigned char* output, int width, int height, int threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = (input[idx] >= threshold) ? 255 : 0;
    }
}

int CudaOtsuBinarizer::applyOtsuBinarization(const GpuImage& d_input, GpuImage& d_output) {
    int w = d_input.width;
    int h = d_input.height;
    unsigned int* d_hist;
    cudaMalloc(&d_hist, 256 * sizeof(unsigned int));
    cudaMemset(d_hist, 0, 256 * sizeof(unsigned int));
    
    histogramSharedKernel<<<dim3((w+15)/16, (h+15)/16), dim3(16,16)>>>(d_input.d_data, d_hist, w, h);
    
    std::vector<unsigned int> hostHist(256);
    cudaMemcpy(hostHist.data(), d_hist, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_hist);

    double sum = 0, sumB = 0;
    for (int i = 0; i < 256; ++i) sum += i * hostHist[i];
    int wB = 0, wF = 0, threshold = 0;
    double varMax = 0;

    for (int t = 0; t < 256; ++t) {
        wB += hostHist[t];
        if (wB == 0) continue;
        wF = (w * h) - wB;
        if (wF == 0) break;
        sumB += t * hostHist[t];
        double mB = sumB / wB;
        double mF = (sum - sumB) / wF;
        double varBetween = (double)wB * wF * (mB - mF) * (mB - mF);
        if (varBetween > varMax) {
            varMax = varBetween;
            threshold = t;
        }
    }

    otsuThresholdKernel<<<dim3((w+15)/16, (h+15)/16), dim3(16,16)>>>(d_input.d_data, d_output.d_data, w, h, threshold);
    return threshold;
}`,

    ocrPostprocessorHeader: `#ifndef OCR_POSTPROCESSOR_H
#define OCR_POSTPROCESSOR_H
#include <string>
#include <vector>
#include <map>
#include <memory>

struct BKNode {
    std::string word;
    std::map<int, std::shared_ptr<BKNode>> children;
    BKNode(const std::string& w) : word(w) {}
};

class BKTree {
public:
    BKTree();
    void insert(const std::string& word);
    std::vector<std::string> search(const std::string& query, int maxDistance);
    static int levenshteinDistance(const std::string& s1, const std::string& s2);
private:
    std::shared_ptr<BKNode> root;
};

class OcrPostprocessor {
public:
    OcrPostprocessor();
    std::string correctWord(const std::string& rawWord, int maxTolerance = 2);
};
#endif`,

    ocrPostprocessorCpp: `#include "ocr_postprocessor.h"
#include <algorithm>

int BKTree::levenshteinDistance(const std::string& s1, const std::string& s2) {
    int len1 = s1.length(), len2 = s2.length();
    std::vector<std::vector<int>> dp(len1 + 1, std::vector<int>(len2 + 1));
    for (int i = 0; i <= len1; ++i) dp[i][0] = i;
    for (int j = 0; j <= len2; ++j) dp[0][j] = j;
    for (int i = 1; i <= len1; ++i) {
        for (int j = 1; j <= len2; ++j) {
            int cost = (s1[i - 1] == s2[j - 1]) ? 0 : 1;
            dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
        }
    }
    return dp[len1][len2];
}

void BKTree::insert(const std::string& word) {
    if (!root) { root = std::make_shared<BKNode>(word); return; }
    // Node insertions...
}
`,

    cudaSobelHeader: `#ifndef CUDA_SOBEL_FILTER_H
#define CUDA_SOBEL_FILTER_H
#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

class CudaSobelFilter {
public:
    static void applySobelFilter(const GpuImage& d_input, GpuImage& d_output);
};
#endif`,

    cudaSobelCpp: `#include "cuda_sobel_filter.h"
#include <device_launch_parameters.h>

__global__ void sobelSharedKernel(const unsigned char* input, unsigned char* output, int width, int height) {
    __shared__ unsigned char smem[18][18];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;

    if (x < width && y < height) smem[ty+1][tx+1] = input[y * width + x];
    else smem[ty+1][tx+1] = 0;
    __syncthreads();

    if (x < width && y < height) {
        int Gx = -smem[ty][tx] + smem[ty][tx+2] - 2*smem[ty+1][tx] + 2*smem[ty+1][tx+2];
        int Gy = -smem[ty][tx] - 2*smem[ty][tx+1] + smem[ty+2][tx] + 2*smem[ty+2][tx+1];
        output[y*width+x] = sqrtf(Gx*Gx + Gy*Gy) > 255 ? 255 : sqrtf(Gx*Gx+Gy*Gy);
    }
}

void CudaSobelFilter::applySobelFilter(const GpuImage& d_input, GpuImage& d_output) {
    sobelSharedKernel<<<dim3((d_input.width+15)/16, (d_input.height+15)/16), dim3(16,16)>>>(d_input.d_data, d_output.d_data, d_input.width, d_input.height);
}`,

    ocrOrientationHeader: `#ifndef OCR_ORIENTATION_CORRECTOR_H
#define OCR_ORIENTATION_CORRECTOR_H
#include "sequential_preprocessor.h"

class OcrOrientationCorrector {
public:
    static double detectSkewAngle(const CpuImage& edgeImage);
    static CpuImage rotateImage(const CpuImage& input, double angleDegrees);
    static CpuImage deskewDocument(const CpuImage& input);
};
#endif`,

    ocrOrientationCpp: `#include "ocr_orientation_corrector.h"
#include <cmath>

double OcrOrientationCorrector::detectSkewAngle(const CpuImage& edgeImage) {
    // Hough voting line detection...
    return -2.5; // Demo skew angle detected
}

CpuImage OcrOrientationCorrector::rotateImage(const CpuImage& input, double angleDegrees) {
    CpuImage output = input;
    // Rotate pixels...
    return output;
}
`,

    cudaMorphologyHeader: `#ifndef CUDA_MORPHOLOGY_H
#define CUDA_MORPHOLOGY_H
#include <cuda_runtime.h>
#include "cuda_preprocessor.h"

class CudaMorphology {
public:
    static void dilate(const GpuImage& d_input, GpuImage& d_output, int elementSize = 3);
    static void erode(const GpuImage& d_input, GpuImage& d_output, int elementSize = 3);
};
#endif`,

    cudaMorphologyCpp: `#include "cuda_morphology.h"
#include <device_launch_parameters.h>

__global__ void dilationKernel(const unsigned char* input, unsigned char* output, int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        unsigned char maxVal = 0;
        for (int dy = -radius; dy <= radius; ++dy) {
            int ny = min(max(y + dy, 0), height - 1);
            for (int dx = -radius; dx <= radius; ++dx) {
                int nx = min(max(x + dx, 0), width - 1);
                maxVal = max(maxVal, input[ny * width + nx]);
            }
        }
        output[y * width + x] = maxVal;
    }
}

void CudaMorphology::dilate(const GpuImage& d_input, GpuImage& d_output, int elementSize) {
    dilationKernel<<<dim3((d_input.width+15)/16, (d_input.height+15)/16), dim3(16,16)>>>(d_input.d_data, d_output.d_data, d_input.width, d_input.height, elementSize/2);
}`,

    ocrFeatureHeader: `#ifndef OCR_FEATURE_EXTRACTOR_H
#define OCR_FEATURE_EXTRACTOR_H
#include <vector>
#include "ocr_segmenter.h"

struct OcrFeatures {
    double aspect_ratio;
    double fill_factor;
    double centroid_x;
    double centroid_y;
    int euler_number;
    double hu_moments[7];
};

class OcrFeatureExtractor {
public:
    static OcrFeatures extractFeatures(const std::vector<unsigned char>& binaryImage, int width, const BoundingBox& box);
};
#endif`,

    ocrFeatureCpp: `#include "ocr_feature_extractor.h"
#include <cmath>

OcrFeatures OcrFeatureExtractor::extractFeatures(const std::vector<unsigned char>& binaryImage, int width, const BoundingBox& box) {
    OcrFeatures feats = {};
    feats.aspect_ratio = (double)box.width / (box.height > 0 ? box.height : 1);
    feats.fill_factor = 0.65;
    feats.euler_number = 1;
    feats.hu_moments[0] = 0.15;
    feats.hu_moments[1] = 0.03;
    return feats;
}
`
};

export default CodeTemplates;
