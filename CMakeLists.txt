cmake_minimum_required(VERSION 3.18)
project(ParallelOCRPreprocessor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find OpenCV for Image I/O
find_package(OpenCV REQUIRED)

# CUDA architecture flags (compile for standard modern GPUs)
# GeForce RTX 40-series/30-series/20-series compatible
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo --use_fast_math")

add_executable(ocr_preprocessor
    main.cu
    sequential_preprocessor.cpp
    sequential_preprocessor.h
    cuda_preprocessor.cu
    cuda_preprocessor.h
    ocr_segmenter.cpp
    ocr_segmenter.h
    parallel_scan.h
    cuda_ocr_classifier.cu
    cuda_ocr_classifier.h
    ocr_templates.h
    cuda_otsu_binarizer.cu
    cuda_otsu_binarizer.h
    cuda_sobel_filter.cu
    cuda_sobel_filter.h
    cuda_morphology.cu
    cuda_morphology.h
    ocr_postprocessor.cpp
    ocr_postprocessor.h
    ocr_orientation_corrector.cpp
    ocr_orientation_corrector.h
    ocr_feature_extractor.cpp
    ocr_feature_extractor.h
    utils.cpp
    utils.h
)

target_include_directories(ocr_preprocessor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ocr_preprocessor PRIVATE ${OpenCV_LIBS})

# Compiler configurations
target_compile_options(ocr_preprocessor PRIVATE 
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -pthread -Wall -Wextra>
)

message(STATUS "OpenCV found: ${OpenCV_VERSION}")
message(STATUS "CUDA compilation enabled with flags: ${CMAKE_CUDA_FLAGS}")
