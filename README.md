# Parallel Image Pre-Processing for High-Speed OCR
### Gazi University - Computer Engineering Department Course Project (May 2026)

**Team Members:**
- Hüseyin Çınar (201180005)
- Ferhat Bozkurt (201180050)

---

## Project Overview

This repository contains the complete implementation and simulation dashboard for the project **"Parallel Image Pre-Processing (Adaptive Binarization and Noise Reduction) for High-Speed Optical Character Recognition (OCR)"**. 

The goal of the project is to address the processing bottlenecks of CPU-based sequential image pre-processing. By utilizing CUDA's SIMT architecture, dynamic shared memory tiles, and 2D Parallel Prefix Sum (Integral Images) operations, binarization and filtering tasks are accelerated by orders of magnitude.

### Features & Implementation Scope

1. **Interactive Image Sandbox**:
   - Real-time client-side image processing.
   - Adjust sliding window sizes ($W$), Sauvola $k$ parameters, and noise reduction filters (Gaussian/Median).
   - Dynamic comparison slider for side-by-side (Original vs. Processed) inspection.
   - Self-contained sample document generators (Noisy Text, Old Manuscript, Faded Receipt) that work locally without CORS.
   
2. **CUDA Thread Simulator**:
   - Visual representation of SIMT block decomposition on input images.
   - Choose thread block configurations ($8\times8$, $16\times16$, $32\times32$) and watch grid mapping adapt.
   - Zoom in on a single 16x16 shared memory block showing boundary halo pixels.
   - Interactive thread inspect tool displaying local/global indexes, shared memory values, and local mathematical outputs.

3. **Prefix Sum (Scan) Visualizer**:
   - Step-by-step interactive 5x5 matrix illustrating the row scan and column scan operations.
   - Demonstrates the construction of 2D Integral Images.
   - Highlights cell boundaries showing how constant time $O(1)$ sub-window summation works.

4. **Performance Benchmarking Suite**:
   - Simulated benchmark compiler and environment simulator.
   - Outputs detailed timing metrics for single-threaded CPU, multi-threaded CPU (OpenMP), and parallel GPU (CUDA) across HD, FHD, 4K, and 8K resolutions.
   - Interactive graphs rendering real-time execution times and speedups.

5. **C++ & CUDA Source Code Tab**:
   - Dynamic, syntax-highlighted source code editor in the dashboard fetching files in real-time from the backend repository structure.
   - Quick code copier and automation script generator (`generate_project_files.sh`).

6. **Academic Report & PDF Export**:
   - Properly formatted academic document containing problem description, formulas, and references.
   - Built-in PDF print template formatting for quick downloads.

---

## Codebase Structure

The project contains a complete, production-ready C++ and CUDA compilation tree:
*   `CMakeLists.txt` - CMake build system manifest.
*   `main.cu` - Main harness containing performance measurements, GPU warmup cycles, and file I/O using OpenCV.
*   `cuda_preprocessor.cu` / `cuda_preprocessor.h` - Parallel implementation of Grayscale conversion, Shared Memory Median Filtering with halo region loading, and Sauvola/Niblack binarization.
*   `cuda_otsu_binarizer.cu` / `cuda_otsu_binarizer.h` - Parallel global Otsu Binarizer executing shared memory block histograms with atomic addition updates.
*   `cuda_sobel_filter.cu` / `cuda_sobel_filter.h` - Parallel GPU Sobel edge detector employing shared memory 2D tiles with halo boundary pixel loading.
*   `cuda_morphology.cu` / `cuda_morphology.h` - Parallel GPU morphological operators (Dilation/Erosion) using custom rectangular neighborhood grids.
*   `parallel_scan.h` - Parallel 2D Prefix Sum (Integral Image) builders implementing Kogge-Stone and Blelloch (work-efficient) scan algorithms.
*   `sequential_preprocessor.cpp` / `sequential_preprocessor.h` - Sequential CPU implementations for baseline comparison.
*   `ocr_segmenter.cpp` / `ocr_segmenter.h` - Character segmentation layout engine computing horizontal and vertical projection profiles to locate text rows and character boxes.
*   `ocr_orientation_corrector.cpp` / `ocr_orientation_corrector.h` - Skew orientation deskewing engine finding document rotation angle using Hough Transform and performing 2D bilinear interpolation rotation.
*   `ocr_feature_extractor.cpp` / `ocr_feature_extractor.h` - Topological and moment-based feature extractor computing Hu Moments and Euler Number metrics for segmented characters.
*   `cuda_ocr_classifier.cu` / `cuda_ocr_classifier.h` - Parallel GPU character classifier scaling and matching segmented boxes against templates using SAD metric reduction.
*   `ocr_templates.h` - Font bitmap dictionary generating synthetic characters for GPU templates.
*   `ocr_postprocessor.cpp` / `ocr_postprocessor.h` - Spellchecker engine querying academic vocabulary in metric spaces using a BK-Tree (Burkhard-Keller) edit-distance pruner.
*   `run_benchmarks.py` - Python benchmark runner generating document images and drawing speedup charts using matplotlib.
*   `utils.cpp` / `utils.h` - Performance timing counters (`CudaTimer`, `PerformanceTimer`), CSV export utilities, and image validation check buffers.
*   `build.sh` - Automatic build utility checking for `cmake`, `nvcc`, and `OpenCV`.

---

## How to Run

### 1. Interactive Web Interface (Simulated Engine)
Since macOS (Apple Silicon) does not support NVIDIA CUDA natively, you can run the entire interactive dashboard locally in your browser:
```bash
# Start a local HTTP server
python3 -m http.server 8123
```
Now navigate to: [http://localhost:8123](http://localhost:8123)

### 2. CUDA Backend Compilation (On NVIDIA GPU Systems)
On an NVIDIA Linux/Windows workstation with CUDA Toolkit and OpenCV installed:
```bash
# Set execution permissions and run the build script
chmod +x build.sh
./build.sh

# Run the compiled binary
./build/ocr_preprocessor path/to/document.png 15 0.2
```
This runs the parallel preprocessor on your GPU, compares the output pixel-by-pixel with the CPU reference, outputs execution speedup values, segments characters, and exports timing metrics to `speedup_report.csv`.
