#!/bin/bash

# Gazi University Parallel OCR Preprocessing Build Automation Script
# Hüseyin Çınar - 201180005 & Ferhat Bozkurt - 201180050

# Renk tanımlamaları
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0;m' # Renk Yok

echo -e "${BLUE}=====================================================================${NC}"
echo -e "${BLUE}    Gazi University - Parallel OCR Image Preprocessing Build Tool    ${NC}"
echo -e "${BLUE}=====================================================================${NC}"

# Bağımlılık kontrolü
check_dependency() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${YELLOW}[UYARI]: $1 bulunamadı.${NC}"
        return 1
    else
        echo -e "${GREEN}[OK]: $1 kuruludur.${NC} ($(which $1))"
        return 0
    fi
}

echo -e "\n${BLUE}[1/3] Donanım ve Derleyici Kontrolleri...${NC}"
check_dependency "cmake"
HAS_CMAKE=$?

check_dependency "nvcc"
HAS_NVCC=$?

# OpenCV kontrolü (pkg-config kullanarak veya brew)
if check_dependency "pkg-config"; then
    if pkg-config --exists opencv4; then
        echo -e "${GREEN}[OK]: OpenCV 4 kuruludur.${NC}"
        HAS_OPENCV=0
    else
        echo -e "${YELLOW}[UYARI]: OpenCV 4 bulunamadı.${NC}"
        HAS_OPENCV=1
    fi
else
    HAS_OPENCV=1
fi

echo -e "\n${BLUE}[2/3] Derleme Dizinleri Kurulumu...${NC}"
mkdir -p build
cd build

if [ $HAS_CMAKE -eq 0 ] && [ $HAS_NVCC -eq 0 ] && [ $HAS_OPENCV -eq 0 ]; then
    echo -e "${GREEN}[OK]: Tüm bağımlılıklar sağlandı. CMake yapılandırması başlatılıyor...${NC}"
    cmake ..
    if [ $? -eq 0 ]; then
        echo -e "\n${BLUE}[3/3] Derleme (Compilation) Başlatılıyor...${NC}"
        make -j$(sysctl -n hw.ncpu || nproc)
        if [ $? -eq 0 ]; then
            echo -e "\n${GREEN}=====================================================================${NC}"
            echo -e "${GREEN}  Derleme Başarılı! './build/ocr_preprocessor' çalıştırılabilir.   ${NC}"
            echo -e "${GREEN}=====================================================================${NC}"
        else
            echo -e "${RED}[HATA]: Derleme başarısız oldu.${NC}"
        fi
    else
        echo -e "${RED}[HATA]: CMake yapılandırma hatası.${NC}"
    fi
else
    echo -e "\n${YELLOW}=====================================================================${NC}"
    echo -e "${YELLOW}                 EKSİK BAĞIMLILIK UYARISI / BİLGİLENDİRME             ${NC}"
    echo -e "${YELLOW}=====================================================================${NC}"
    echo -e "Proje C++/CUDA ve OpenCV kullanmaktadır. Aygıtınızda CUDA bulunamadı."
    echo -e "Bu normaldir (Apple Silicon macOS üzerinde yerel CUDA bulunmaz; proje NVIDIA"
    echo -e "GPU içeren sunucu/PC sistemleri için derlenecek şekilde tasarlanmıştır)."
    echo -e ""
    echo -e "NVIDIA GPU'lu bir sunucuda veya Linux makinede derlemek için:"
    echo -e "  1. CUDA Toolkit yükleyin: sudo apt install nvidia-cuda-toolkit"
    echo -e "  2. OpenCV yükleyin:       sudo apt install libopencv-dev"
    echo -e "  3. Bu betiği çalıştırın:  ./build.sh"
    echo -e ""
    echo -e "Web arayüzündeki tüm binarizasyon ve simülasyon araçları 100% bağımsız"
    echo -e "ve istemci tarafında (JS Canvas üzerinde) kusursuz çalışmaktadır."
    echo -e "${YELLOW}=====================================================================${NC}"
fi
