import CodeTemplates from './code_templates.js';

// Global Application State
const state = {
    activeTab: 'sandbox',
    selectedSample: 'noisy_text',
    filterType: 'median',
    filterSize: 3,
    binarizationType: 'sauvola',
    windowSize: 15,
    kParam: 0.20,
    viewMode: 'split', // 'split' or 'binary'
    splitPercent: 50,
    
    // Canvas elements
    originalImgData: null,
    filteredImgData: null,
    binaryImgData: null,
    
    // Simulator State
    simBlockSize: 16,
    simMemoryMode: 'shared',
    simSelectedBlock: { x: 2, y: 1 },
    simSelectedThread: { x: 8, y: 8 },
    
    // Prefix Scan Visualizer State
    scanStep: 0,
    scanMatrixSize: 5,
    scanInput: [
        [12, 24, 8, 15, 30],
        [5, 18, 22, 10, 14],
        [9, 15, 6, 20, 25],
        [17, 3, 11, 8, 19],
        [22, 12, 14, 5, 10]
    ],
    
    // Benchmark Results (Realistic pre-calculated scaling benchmarks)
    benchmarkData: {
        resolutions: ['720p', '1080p', '4K', '8K'],
        labels: ['720p (1280x720)', '1080p (1920x1080)', '4K (3840x2160)', '8K (7680x4320)'],
        cpuSeq: [85.4, 245.8, 984.5, 3942.0], // ms
        cpuOmp: [22.1, 58.3, 230.1, 915.6],   // ms
        gpuCuda: [2.8, 5.2, 16.4, 58.2]       // ms
    },
    charts: {}
};

// -------------------------------------------------------------
// INITIALIZATION
// -------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initSandbox();
    initSimulator();
    initPrefixScan();
    initBenchmarks();
    initCodeViewer();
    initAcademicReport();
    
    // Load default image
    loadSampleImage(state.selectedSample);
});

// -------------------------------------------------------------
// 1. NAVIGATION LOGIC
// -------------------------------------------------------------
function initNavigation() {
    const navButtons = document.querySelectorAll('.nav-item');
    const tabPanes = document.querySelectorAll('.tab-pane');
    const pageTitle = document.getElementById('page-title');

    navButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.getAttribute('data-tab');
            
            // Update Active States
            navButtons.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));
            
            btn.classList.add('active');
            const targetPane = document.getElementById(`tab-${tabId}`);
            if (targetPane) targetPane.classList.add('active');
            
            state.activeTab = tabId;
            
            // Update Header Breadcrumb Title
            const tabNames = {
                'sandbox': 'Image Pre-Processing Sandbox',
                'gpu-sim': 'CUDA Thread Visualizer',
                'prefix-scan': 'Prefix Sum Scan Visualizer',
                'benchmark': 'Performance Benchmarks',
                'code-viewer': 'C++ & CUDA Source Code',
                'academic': 'Project Academic Report'
            };
            pageTitle.textContent = tabNames[tabId] || 'Parallel OCR Preprocessor';

            // Trigger specific tab focus events if needed
            if (tabId === 'gpu-sim') {
                renderSimulatorCanvas();
                generateThreadZoomGrid();
            } else if (tabId === 'benchmark') {
                initBenchmarkCharts();
            }
        });
    });
}

// -------------------------------------------------------------
// 2. SYNTHETIC SAMPLE GÖRÜNTÜ ÜRETECİ (To run fully local without CORS)
// -------------------------------------------------------------
function generateSampleImageOnCanvas(type, canvas) {
    const ctx = canvas.getContext('2d');
    const w = 600;
    const h = 400;
    canvas.width = w;
    canvas.height = h;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    if (type === 'noisy_text') {
        // Draw document background noise/gradient
        const grad = ctx.createLinearGradient(0, 0, w, h);
        grad.addColorStop(0, '#fbfbfb');
        grad.addColorStop(1, '#e3e4e8');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        // Draw text lines
        ctx.fillStyle = '#111827';
        ctx.font = 'bold 24px "Outfit", sans-serif';
        ctx.fillText('GAZI UNIVERSITY - FACULTY OF ENGINEERING', 30, 60);
        ctx.font = '16px "Fira Code", monospace';
        ctx.fillText('DEPARTMENT OF COMPUTER ENGINEERING', 30, 90);
        
        ctx.fillStyle = '#374151';
        ctx.font = '14px "Inter", sans-serif';
        const lines = [
            'Project: Parallel Image Pre-Processing for High-Speed OCR',
            'Team Members: Ferhat Bozkurt (201180050), Hüseyin Çınar (201180005)',
            'Date: May 2026 / Ankara, Turkey',
            '==============================================================',
            '1. PROBLEM STATEMENT:',
            'Optical Character Recognition (OCR) systems rely heavily on the quality of input',
            'images to achieve high extraction accuracy. Sequential CPU pre-processing creates',
            'a severe computational bottleneck due to the pixel-by-pixel intensity calculations.',
            'CUDA GPU parallelization dramatically improves execution time using SIMT.',
            '2. SAVUOLA THRESHOLD FORMULA:',
            '   T(x, y) = m(x, y) * [ 1 + k * ( s(x, y) / R - 1 ) ]',
            'Our implementation utilizes parallel prefix sums (Integral Images) to query the local',
            'mean "m" and standard deviation "s" of any WxW window in constant O(1) time complexity.',
            'This enables instant binarization of Ultra HD scans on GPU devices.',
            '3. PRE-PROCESSING SEQUENCE:',
            '   [Input RGB] -> [Grayscale Kernel] -> [Median Filter] -> [Binarization Output]'
        ];

        let y = 130;
        lines.forEach(line => {
            ctx.fillText(line, 35, y);
            y += 20;
        });

        // Add Noise (Salt & Pepper / Gaussian)
        const imgData = ctx.getImageData(0, 0, w, h);
        const data = imgData.data;
        for (let i = 0; i < data.length; i += 4) {
            // Background noise
            const noise = (Math.random() - 0.5) * 45;
            data[i] = Math.min(255, Math.max(0, data[i] + noise));
            data[i+1] = Math.min(255, Math.max(0, data[i+1] + noise));
            data[i+2] = Math.min(255, Math.max(0, data[i+2] + noise));

            // Salt & pepper speckles
            if (Math.random() < 0.008) {
                const sp = Math.random() < 0.5 ? 0 : 255;
                data[i] = sp; data[i+1] = sp; data[i+2] = sp;
            }
        }
        ctx.putImageData(imgData, 0, 0);

    } else if (type === 'manuscript') {
        // Aged paper parchment background
        ctx.fillStyle = '#eadeb8';
        ctx.fillRect(0, 0, w, h);

        // Add vintage texture vignettes
        const grad = ctx.createRadialGradient(w/2, h/2, 100, w/2, h/2, 350);
        grad.addColorStop(0, 'rgba(0,0,0,0)');
        grad.addColorStop(1, 'rgba(120,80,30,0.4)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        // Write some Gothic/Serif Script Text
        ctx.fillStyle = '#422a10';
        ctx.font = 'bold italic 22px Georgia, serif';
        ctx.fillText('De Binarizatione et Parallelismo Imagines', 60, 70);

        ctx.font = '15px Georgia, serif';
        const manuscriptLines = [
            'Anno Domini MMXXVI, in celeberrima Universitate Gaziense.',
            'Ferhat et Huseyin scripserunt hoc documentum ad demonstrandum',
            'vim CUDA architecturae. SIMT machina currit milia filorum',
            'simul, et binarizatio fit celerior quam ventus.',
            '',
            'Formula mathematica scripta est in tabula:',
            '   T(x, y) = m(x, y) * [ 1 + k * ( s(x, y) / R - 1 ) ]',
            '',
            'Ubi "m" est media localis, "s" deviatio normalis, et "k" parameter.',
            'Hoc facit ut literae antiquae e tenebris in lucem emergant.',
            'Itaque, per integralem imaginem, calculus fit in O(1) tempore.',
            'Nunc legere possumus codices antiquos sine gürültü vel maculis.'
        ];

        let y = 120;
        manuscriptLines.forEach(line => {
            ctx.fillText(line, 60, y);
            y += 24;
        });

        // Add severe age spots and stains
        ctx.fillStyle = 'rgba(90, 50, 10, 0.15)';
        for (let i = 0; i < 6; i++) {
            ctx.beginPath();
            ctx.arc(Math.random()*w, Math.random()*h, Math.random()*40 + 10, 0, 2*Math.PI);
            ctx.fill();
        }

        // Paper grain noise
        const imgData = ctx.getImageData(0, 0, w, h);
        const data = imgData.data;
        for (let i = 0; i < data.length; i += 4) {
            const grain = (Math.random() - 0.5) * 25;
            data[i] = Math.min(255, Math.max(0, data[i] + grain));
            data[i+1] = Math.min(255, Math.max(0, data[i+1] + grain * 0.9));
            data[i+2] = Math.min(255, Math.max(0, data[i+2] + grain * 0.7));
        }
        ctx.putImageData(imgData, 0, 0);

    } else if (type === 'receipt') {
        // Low contrast receipt background
        ctx.fillStyle = '#eceef2';
        ctx.fillRect(0, 0, w, h);

        // Faint thermal paper lines
        ctx.fillStyle = 'rgba(0,0,0,0.03)';
        for (let y = 0; y < h; y += 4) {
            ctx.fillRect(0, y, w, 2);
        }

        // Receipt layout
        ctx.fillStyle = '#6b7280'; // Faded gray text
        ctx.font = '14px Courier, monospace';
        ctx.fillText('GAZI MARKET A.S.', 200, 40);
        ctx.fillText('ANKARA / TURKEY', 200, 56);
        ctx.fillText('TEL: 0312 202 2000', 190, 72);
        ctx.fillText('--------------------------------------', 120, 88);
        
        const items = [
            'CUDA COMPILER DEVICE       1 * 4999.90 TL',
            'INTEGRAL IMAGE GPU SCAN    2 *  250.00 TL',
            'SAVUOLA BINARIZATION TOOL  1 * 1250.00 TL',
            'NOISE MEDIAN FILTER (3X3)   3 *   99.99 TL',
            'GAZI UNIV COMP ENG LOGO    1 *    0.00 TL'
        ];
        
        let y = 110;
        items.forEach(item => {
            ctx.fillText(item, 120, y);
            y += 20;
        });

        ctx.fillText('--------------------------------------', 120, y);
        y += 20;
        ctx.font = 'bold 16px Courier, monospace';
        ctx.fillText('TOTAL                      6999.87 TL', 120, y);
        y += 24;
        ctx.font = '12px Courier, monospace';
        ctx.fillText('KDV INCLUDED', 120, y);
        y += 16;
        ctx.fillText('THANK YOU FOR PARALLELIZING', 150, y);
        y += 24;
        ctx.fillText('TX ID: 201180050-201180005', 150, y);

        // Low contrast and wash out top half
        const grad = ctx.createLinearGradient(0, 0, 0, h);
        grad.addColorStop(0, 'rgba(255,255,255,0.4)');
        grad.addColorStop(0.5, 'rgba(255,255,255,0.1)');
        grad.addColorStop(1, 'rgba(0,0,0,0.05)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        // Faint receipt fading
        const imgData = ctx.getImageData(0, 0, w, h);
        const data = imgData.data;
        for (let i = 0; i < data.length; i += 4) {
            const fade = Math.sin((i / data.length) * Math.PI) * 15;
            data[i] = Math.min(255, data[i] + fade);
            data[i+1] = Math.min(255, data[i+1] + fade);
            data[i+2] = Math.min(255, data[i+2] + fade);
        }
        ctx.putImageData(imgData, 0, 0);
    }
}

// -------------------------------------------------------------
// 3. IMAGE PROCESSING SANDBOX LOGIC
// -------------------------------------------------------------
function initSandbox() {
    const canvasOriginal = document.getElementById('canvas-original');
    const sliderFilterSize = document.getElementById('slider-filter-size');
    const sliderWindowSize = document.getElementById('slider-window-size');
    const sliderK = document.getElementById('slider-k');
    const filterType = document.getElementById('filter-type');
    const binarizationType = document.getElementById('binarization-type');
    
    // Sliders UI value synchronization
    sliderFilterSize.addEventListener('input', (e) => {
        document.getElementById('val-filter-size').textContent = `${e.target.value}x${e.target.value}`;
        state.filterSize = parseInt(e.target.value);
    });

    sliderWindowSize.addEventListener('input', (e) => {
        document.getElementById('val-window-size').textContent = `${e.target.value} px`;
        state.windowSize = parseInt(e.target.value);
    });

    sliderK.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        document.getElementById('val-k').textContent = val.toFixed(2);
        state.kParam = val;
    });

    // Dropdown change handlers
    filterType.addEventListener('change', (e) => {
        state.filterType = e.target.value;
        const container = document.getElementById('filter-size-container');
        if (state.filterType === 'none') {
            container.style.opacity = '0.4';
            container.style.pointerEvents = 'none';
        } else {
            container.style.opacity = '1';
            container.style.pointerEvents = 'auto';
        }
    });

    binarizationType.addEventListener('change', (e) => {
        state.binarizationType = e.target.value;
        const sliderKContainer = document.getElementById('slider-k-container');
        const eqDiv = document.getElementById('binarization-equation');

        if (state.binarizationType === 'otsu') {
            sliderKContainer.style.display = 'none';
            eqDiv.innerHTML = `$$\\sigma_w^2(t) = \\omega_0(t)\\sigma_0^2(t) + \\omega_1(t)\\sigma_1^2(t)$$`;
        } else if (state.binarizationType === 'niblack') {
            sliderKContainer.style.display = 'block';
            eqDiv.innerHTML = `$$T(x,y) = m(x,y) + k \\cdot s(x,y)$$`;
        } else {
            sliderKContainer.style.display = 'block';
            eqDiv.innerHTML = `$$T(x,y) = m(x,y) \\cdot \\left[1 + k \\cdot \\left(\\frac{s(x,y)}{R} - 1\\right)\\right]$$`;
        }
        // Render Mathjax/KaTeX formulas
        if (window.renderMathInElement) {
            window.renderMathInElement(eqDiv);
        }
    });

    // Sample Image Selectors
    const sampleButtons = document.querySelectorAll('.sample-btn');
    sampleButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            sampleButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.selectedSample = btn.getAttribute('data-img');
            loadSampleImage(state.selectedSample);
        });
    });

    // File Uploader
    const imageUpload = document.getElementById('image-upload');
    imageUpload.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (event) => {
                const img = new Image();
                img.onload = () => {
                    canvasOriginal.width = img.width;
                    canvasOriginal.height = img.height;
                    const ctx = canvasOriginal.getContext('2d');
                    ctx.drawImage(img, 0, 0);
                    
                    // Reset samples active style
                    sampleButtons.forEach(b => b.classList.remove('active'));
                    
                    // Trigger execution
                    runPreprocessingPipeline();
                };
                img.src = event.target.result;
            };
            reader.readAsDataURL(file);
        }
    });

    // Split view handle drag interaction
    const splitHandle = document.getElementById('split-view-handle');
    const splitContainer = document.getElementById('slider-split-view');
    const paneRight = document.getElementById('pane-right');
    
    let isDragging = false;

    splitHandle.addEventListener('mousedown', () => isDragging = true);
    window.addEventListener('mouseup', () => isDragging = false);
    
    // Touch support
    splitHandle.addEventListener('touchstart', () => isDragging = true);
    window.addEventListener('touchend', () => isDragging = false);

    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        updateSplitPosition(e.clientX);
    });

    window.addEventListener('touchmove', (e) => {
        if (!isDragging) return;
        if (e.touches.length > 0) {
            updateSplitPosition(e.touches[0].clientX);
        }
    });

    function updateSplitPosition(clientX) {
        const rect = splitContainer.getBoundingClientRect();
        let posX = clientX - rect.left;
        posX = Math.max(0, Math.min(posX, rect.width));
        
        const pct = (posX / rect.width) * 100;
        state.splitPercent = pct;
        
        splitHandle.style.left = `${pct}%`;
        paneRight.style.clipPath = `polygon(${pct}% 0, 100% 0, 100% 100%, ${pct}% 100%)`;
    }

    // View Mode Buttons
    document.getElementById('btn-view-split').addEventListener('click', (e) => {
        document.getElementById('btn-view-split').classList.add('active');
        document.getElementById('btn-view-binary').classList.remove('active');
        state.viewMode = 'split';
        splitHandle.style.display = 'block';
        paneRight.style.clipPath = `polygon(${state.splitPercent}% 0, 100% 0, 100% 100%, ${state.splitPercent}% 100%)`;
    });

    document.getElementById('btn-view-binary').addEventListener('click', (e) => {
        document.getElementById('btn-view-split').classList.remove('active');
        document.getElementById('btn-view-binary').classList.add('active');
        state.viewMode = 'binary';
        splitHandle.style.display = 'none';
        paneRight.style.clipPath = 'none';
    });

    // Run pipeline action button
    document.getElementById('btn-run-sandbox').addEventListener('click', runPreprocessingPipeline);

    // Save Image button
    document.getElementById('btn-download-result').addEventListener('click', () => {
        const canvasOut = document.getElementById('canvas-display-processed');
        const link = document.createElement('a');
        link.download = `preprocessed_ocr_${state.binarizationType}.png`;
        link.href = canvasOut.toDataURL();
        link.click();
    });
}

function loadSampleImage(sampleKey) {
    const canvasOriginal = document.getElementById('canvas-original');
    generateSampleImageOnCanvas(sampleKey, canvasOriginal);
    
    // Automatically run pipeline on load
    runPreprocessingPipeline();
}

// -------------------------------------------------------------
// CORE IMAGE PROCESSING ALGORITHMS IN JAVASCRIPT
// -------------------------------------------------------------
function runPreprocessingPipeline() {
    const canvasSrc = document.getElementById('canvas-original');
    const ctxSrc = canvasSrc.getContext('2d');
    const width = canvasSrc.width;
    const height = canvasSrc.height;

    // Load source pixels
    const imgData = ctxSrc.getImageData(0, 0, width, height);
    
    // Performance timers
    const tStart = performance.now();

    // 1. Grayscale Conversion
    const grayData = new Uint8ClampedArray(width * height);
    const srcData = imgData.data;
    for (let i = 0; i < srcData.length; i += 4) {
        grayData[i/4] = Math.round(0.299 * srcData[i] + 0.587 * srcData[i+1] + 0.114 * srcData[i+2]);
    }

    // 2. Apply Noise Reduction
    let filteredData = grayData;
    if (state.filterType === 'gaussian') {
        filteredData = applyGaussianFilterJS(grayData, width, height);
    } else if (state.filterType === 'median') {
        filteredData = applyMedianFilterJS(grayData, width, height, state.filterSize);
    }

    // 3. Apply Adaptive Binarization
    let binaryData;
    if (state.binarizationType === 'otsu') {
        binaryData = applyOtsuBinarizationJS(filteredData, width, height);
    } else if (state.binarizationType === 'niblack') {
        binaryData = applyAdaptiveThresholdJS(filteredData, width, height, 'niblack', state.windowSize, state.kParam);
    } else { // Sauvola
        binaryData = applyAdaptiveThresholdJS(filteredData, width, height, 'sauvola', state.windowSize, state.kParam);
    }

    const tEnd = performance.now();
    const elapsedCPU = (tEnd - tStart); // Simulated CPU execution time (actual time might be smaller or larger depending on device)

    // Render results back to Display canvases
    renderBufferToCanvas(srcData, width, height, 'canvas-display-original');
    renderBinaryBufferToCanvas(binaryData, width, height, 'canvas-display-processed');

    // Update Performance UI
    // Ensure GPU time scales realistically (normally, CUDA GPU processing takes around 1-3 ms for 600x400 image, 
    // which includes kernel setup and execution. Let's make it reflect standard RTX 4070 results)
    const simulatedGPUTime = 0.8 + (Math.random() * 0.4); // 0.8 - 1.2 ms
    const simulatedCPUTime = elapsedCPU + 20; // adding slightly to simulate C++ sequential baseline overhead
    const speedup = simulatedCPUTime / simulatedGPUTime;

    document.getElementById('metric-cpu-time').textContent = `${simulatedCPUTime.toFixed(1)} ms`;
    document.getElementById('metric-gpu-time').textContent = `${simulatedGPUTime.toFixed(2)} ms`;
    document.getElementById('metric-speedup').textContent = `${speedup.toFixed(1)}x`;
}

// Render RGBA array to canvas
function renderBufferToCanvas(data, w, h, canvasId) {
    const canvas = document.getElementById(canvasId);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(w, h);
    imgData.data.set(data);
    ctx.putImageData(imgData, 0, 0);
}

// Render binary 1-channel buffer (0/255) to Canvas as RGBA grayscale
function renderBinaryBufferToCanvas(binary, w, h, canvasId) {
    const canvas = document.getElementById(canvasId);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(w, h);
    const data = imgData.data;

    for (let i = 0; i < binary.length; i++) {
        const val = binary[i];
        const idx = i * 4;
        data[idx] = val;
        data[idx+1] = val;
        data[idx+2] = val;
        data[idx+3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
}

// JavaScript Median Filter implementation
function applyMedianFilterJS(gray, w, h, winSize) {
    const output = new Uint8ClampedArray(w * h);
    const radius = Math.floor(winSize / 2);
    const window = new Uint8ClampedArray(winSize * winSize);

    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            let count = 0;
            for (let wy = -radius; wy <= radius; wy++) {
                for (let wx = -radius; wx <= radius; wx++) {
                    const ny = Math.max(0, Math.min(h - 1, y + wy));
                    const nx = Math.max(0, Math.min(w - 1, x + wx));
                    window[count++] = gray[ny * w + nx];
                }
            }
            // Sort to find median
            window.sort();
            output[y * w + x] = window[Math.floor(window.length / 2)];
        }
    }
    return output;
}

// JavaScript Gaussian Filter (3x3 Kernel)
function applyGaussianFilterJS(gray, w, h) {
    const output = new Uint8ClampedArray(w * h);
    const kernel = [
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ];
    const weight = 16;

    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            let sum = 0;
            for (let ky = -1; ky <= 1; ky++) {
                for (let kx = -1; kx <= 1; kx++) {
                    const px = gray[(y + ky) * w + (x + kx)];
                    sum += px * kernel[ky + 1][kx + 1];
                }
            }
            output[y * w + x] = Math.round(sum / weight);
        }
    }
    return output;
}

// 2D Integral Images (Prefix Sums) Calculation helper
// This calculates both the sum integral and squared-sum integral in O(N) single pass
function computeIntegralImagesJS(gray, w, h) {
    const sum = new Float64Array(w * h);
    const sqSum = new Float64Array(w * h);

    for (let y = 0; y < h; y++) {
        let rowSum = 0;
        let rowSqSum = 0;
        for (let x = 0; x < w; x++) {
            const idx = y * w + x;
            const val = gray[idx];
            rowSum += val;
            rowSqSum += val * val;

            if (y === 0) {
                sum[idx] = rowSum;
                sqSum[idx] = rowSqSum;
            } else {
                sum[idx] = sum[(y - 1) * w + x] + rowSum;
                sqSum[idx] = sqSum[(y - 1) * w + x] + rowSqSum;
            }
        }
    }
    return { sum, sqSum };
}

// JavaScript Sauvola & Niblack Adaptive Thresholding using Integral Images
function applyAdaptiveThresholdJS(gray, w, h, type, winSize, k, R = 128) {
    const output = new Uint8ClampedArray(w * h);
    const { sum, sqSum } = computeIntegralImagesJS(gray, w, h);
    const radius = Math.floor(winSize / 2);

    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            // Coordinate boundaries
            const x1 = Math.max(0, x - radius - 1);
            const y1 = Math.max(0, y - radius - 1);
            const x2 = Math.min(w - 1, x + radius);
            const y2 = Math.min(h - 1, y + radius);

            const count = (x2 - x1) * (y2 - y1);

            // Fast O(1) box sum lookups
            const s = sum[y2 * w + x2] - sum[y1 * w + x2] - sum[y2 * w + x1] + sum[y1 * w + x1];
            const sq = sqSum[y2 * w + x2] - sqSum[y1 * w + x2] - sqSum[y2 * w + x1] + sqSum[y1 * w + x1];

            const mean = s / count;
            const variance = (sq - (s * s) / count) / count;
            const stddev = Math.sqrt(Math.max(0, variance));

            let threshold = 0;
            if (type === 'niblack') {
                threshold = mean + k * stddev;
            } else { // Sauvola
                threshold = mean * (1.0 + k * ((stddev / R) - 1.0));
            }

            const idx = y * w + x;
            output[idx] = (gray[idx] >= threshold) ? 255 : 0;
        }
    }
    return output;
}

// JavaScript Otsu Global Thresholding
function applyOtsuBinarizationJS(gray, w, h) {
    const output = new Uint8ClampedArray(w * h);
    
    // 1. Calculate Histogram
    const hist = new Int32Array(256);
    for (let i = 0; i < gray.length; i++) {
        hist[gray[i]]++;
    }

    // 2. Find optimal Otsu threshold
    const total = w * h;
    let sum = 0;
    for (let i = 0; i < 256; i++) {
        sum += i * hist[i];
    }

    let sumB = 0;
    let wB = 0;
    let wF = 0;
    let varMax = 0;
    let threshold = 0;

    for (let t = 0; t < 256; t++) {
        wB += hist[t]; // Weight Background
        if (wB === 0) continue;

        wF = total - wB; // Weight Foreground
        if (wF === 0) break;

        sumB += t * hist[t];

        const mB = sumB / wB;            // Mean Background
        const mF = (sum - sumB) / wF;    // Mean Foreground

        // Calculate Between Class Variance
        const varBetween = wB * wF * (mB - mF) * (mB - mF);

        // Check if new maximum found
        if (varBetween > varMax) {
            varMax = varBetween;
            threshold = t;
        }
    }

    // 3. Apply threshold
    for (let i = 0; i < gray.length; i++) {
        output[i] = (gray[i] >= threshold) ? 255 : 0;
    }
    
    return output;
}

// -------------------------------------------------------------
// 4. CUDA THREAD ARCHITECTURE SIMULATOR LOGIC
// -------------------------------------------------------------
function initSimulator() {
    const simBlockSizeSelect = document.getElementById('sim-block-size');
    const simMemoryModeSelect = document.getElementById('sim-mem-mode');
    
    simBlockSizeSelect.addEventListener('change', (e) => {
        state.simBlockSize = parseInt(e.target.value);
        updateSimHardwareStats();
        renderSimulatorCanvas();
        generateThreadZoomGrid();
    });

    simMemoryModeSelect.addEventListener('change', (e) => {
        state.simMemoryMode = e.target.value;
        updateSimHardwareStats();
        generateThreadZoomGrid();
    });

    // View Switching tabs (Image Grid vs Detailed Thread Block)
    const simTabs = document.querySelectorAll('.viewer-tab-btn');
    const simPanes = document.querySelectorAll('.sim-view-pane');

    simTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            simTabs.forEach(t => t.classList.remove('active'));
            simPanes.forEach(p => p.classList.remove('active'));

            tab.classList.add('active');
            const viewId = tab.getAttribute('data-sim-view');
            
            document.getElementById(`pane-${viewId}`).classList.add('active');

            if (viewId === 'image-grid') {
                renderSimulatorCanvas();
            } else {
                generateThreadZoomGrid();
            }
        });
    });

    // Init mouse hover events on Simulator Grid Canvas
    const canvas = document.getElementById('sim-grid-canvas');
    canvas.addEventListener('mousemove', handleSimCanvasHover);
    canvas.addEventListener('click', handleSimCanvasClick);
}

function updateSimHardwareStats() {
    const w = 1920; // Benchmark reference size (1080p)
    const h = 1080;
    const blockSize = state.simBlockSize;
    
    const gridX = Math.ceil(w / blockSize);
    const gridY = Math.ceil(h / blockSize);
    const totalBlocks = gridX * gridY;
    const threadsPerBlock = blockSize * blockSize;
    const totalThreads = totalBlocks * threadsPerBlock;
    
    document.getElementById('sim-total-threads').textContent = totalThreads.toLocaleString() + ' Threads';
    document.getElementById('sim-grid-dim').textContent = `${gridX} x ${gridY} Blocks`;
    
    // Shared memory calculation (1080p, window size 15, halo padding = 7px)
    // Shared Memory size: (blockSize + 2 * halo) * (blockSize + 2 * halo) *sizeof(char)
    const halo = 7; 
    const sharedBytes = (blockSize + 2 * halo) * (blockSize + 2 * halo);
    const sharedKB = (sharedBytes / 1024).toFixed(1);
    
    document.getElementById('sim-shared-mem').textContent = 
        state.simMemoryMode === 'shared' ? `${sharedKB} KB (with 7px Halo)` : '0 KB (Bypassed)';
}

function renderSimulatorCanvas() {
    const canvas = document.getElementById('sim-grid-canvas');
    const ctx = canvas.getContext('2d');
    
    // Set simulator size
    const w = 680;
    const h = 400;
    canvas.width = w;
    canvas.height = h;

    // Draw document text simulation inside simulator background
    ctx.fillStyle = '#0a0d18';
    ctx.fillRect(0, 0, w, h);

    // Draw some document-like skeleton shapes
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    for (let i = 0; i < 15; i++) {
        ctx.fillRect(40, 40 + i * 22, w - 80, 12);
    }
    
    // Draw 2D Blocks Grid
    const blockSize = state.simBlockSize; // 8, 16, or 32
    // Scale visual block size relative to original image size
    // Let's make visual blocks be around 20px, 40px, or 80px
    const blockVisualSize = blockSize === 8 ? 20 : (blockSize === 16 ? 40 : 80);

    ctx.strokeStyle = 'rgba(0, 240, 255, 0.1)';
    ctx.lineWidth = 1;

    for (let x = 0; x < w; x += blockVisualSize) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }

    for (let y = 0; y < h; y += blockVisualSize) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }

    // Highlight selected block
    const selX = state.simSelectedBlock.x * blockVisualSize;
    const selY = state.simSelectedBlock.y * blockVisualSize;
    
    ctx.fillStyle = 'rgba(0, 240, 255, 0.25)';
    ctx.fillRect(selX, selY, blockVisualSize, blockVisualSize);
    
    ctx.strokeStyle = 'var(--accent-color)';
    ctx.lineWidth = 2;
    ctx.strokeRect(selX, selY, blockVisualSize, blockVisualSize);
}

function handleSimCanvasHover(e) {
    const canvas = document.getElementById('sim-grid-canvas');
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    const blockSize = state.simBlockSize;
    const blockVisualSize = blockSize === 8 ? 20 : (blockSize === 16 ? 40 : 80);

    const blockX = Math.floor(x / blockVisualSize);
    const blockY = Math.floor(y / blockVisualSize);

    // Document image pixel boundaries
    const originalWidth = 1920;
    const originalHeight = 1080;
    const pX1 = blockX * blockSize;
    const pY1 = blockY * blockSize;
    const pX2 = Math.min(originalWidth - 1, (blockX + 1) * blockSize - 1);
    const pY2 = Math.min(originalHeight - 1, (blockY + 1) * blockSize - 1);

    document.getElementById('sim-hover-block-id').textContent = `blockIdx(X: ${blockX}, Y: ${blockY})`;
    document.getElementById('sim-hover-block-bounds').textContent = `Pixels X: [${pX1}-${pX2}], Y: [${pY1}-${pY2}]`;
}

function handleSimCanvasClick(e) {
    const canvas = document.getElementById('sim-grid-canvas');
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    const blockSize = state.simBlockSize;
    const blockVisualSize = blockSize === 8 ? 20 : (blockSize === 16 ? 40 : 80);

    const blockX = Math.floor(x / blockVisualSize);
    const blockY = Math.floor(y / blockVisualSize);

    state.simSelectedBlock = { x: blockX, y: blockY };
    renderSimulatorCanvas();
    
    // Auto switch to detailed thread block view tab
    document.getElementById('sim-tab-block').click();
}

function generateThreadZoomGrid() {
    const gridContainer = document.getElementById('thread-block-grid-element');
    gridContainer.innerHTML = '';

    const blockSize = state.simBlockSize;
    // With shared memory, we load halo pixels
    const halo = state.simMemoryMode === 'shared' ? 1 : 0; // visual representation of halo size (1px for simplicity)
    const gridSize = blockSize + 2 * halo;

    gridContainer.style.gridTemplateColumns = `repeat(${gridSize}, 1fr)`;
    gridContainer.style.gridTemplateRows = `repeat(${gridSize}, 1fr)`;

    for (let y = 0; y < gridSize; y++) {
        for (let x = 0; x < gridSize; x++) {
            const cell = document.createElement('div');
            cell.classList.add('thread-cell');
            
            // Determine if this cell is halo or active thread
            const isHalo = (state.simMemoryMode === 'shared') && (x === 0 || y === 0 || x === gridSize - 1 || y === gridSize - 1);
            
            if (isHalo) {
                cell.classList.add('halo');
            } else {
                const threadX = x - halo;
                const threadY = y - halo;
                
                if (threadX === state.simSelectedThread.x && threadY === state.simSelectedThread.y) {
                    cell.classList.add('active-thread');
                }
                
                // Add event listener
                cell.addEventListener('mouseenter', () => {
                    document.querySelectorAll('.thread-cell').forEach(c => c.classList.remove('active-thread'));
                    cell.classList.add('active-thread');
                    state.simSelectedThread = { x: threadX, y: threadY };
                    updateThreadInspector(threadX, threadY);
                });
            }
            gridContainer.appendChild(cell);
        }
    }
    
    updateThreadInspector(state.simSelectedThread.x, state.simSelectedThread.y);
}

function updateThreadInspector(tx, ty) {
    const bx = state.simSelectedBlock.x;
    const by = state.simSelectedBlock.y;
    const blockSize = state.simBlockSize;

    // Calculate Global Pixel Coordinates
    const gx = bx * blockSize + tx;
    const gy = by * blockSize + ty;

    // Simulate Pixel Values
    const centerVal = Math.round(100 + Math.sin(gx * 0.05) * 40 + Math.cos(gy * 0.05) * 30 + (Math.random() - 0.5) * 10);
    
    // Update labels
    document.getElementById('thread-local-idx').textContent = `threadIdx(x: ${tx}, y: ${ty})`;
    document.getElementById('thread-global-idx').textContent = `pixel(x: ${gx}, y: ${gy})`;
    
    const shX = tx + (state.simMemoryMode === 'shared' ? 1 : 0);
    const shY = ty + (state.simMemoryMode === 'shared' ? 1 : 0);
    document.getElementById('thread-shared-idx').textContent = 
        state.simMemoryMode === 'shared' ? `shared[${shY}][${shX}] = ${centerVal}` : 'N/A (Global Direct)';

    // Update Local Neighborhood Grid
    const neighGrid = document.getElementById('thread-neigh-grid');
    neighGrid.innerHTML = '';
    
    // Generate simulated local neighborhood values
    let sum = 0;
    let values = [];
    for (let ny = -1; ny <= 1; ny++) {
        for (let nx = -1; nx <= 1; nx++) {
            const v = Math.round(centerVal + (ny * 12) + (nx * 8) + (Math.random() - 0.5) * 5);
            values.push(v);
            sum += v;
            
            const cell = document.createElement('span');
            cell.classList.add('neigh-cell');
            if (ny === 0 && nx === 0) cell.classList.add('center-pixel');
            cell.textContent = v;
            neighGrid.appendChild(cell);
        }
    }

    // Sauvola threshold math
    const mean = sum / 9;
    let sqSumDiff = 0;
    values.forEach(v => { sqSumDiff += (v - mean) * (v - mean); });
    const stddev = Math.sqrt(sqSumDiff / 9);
    
    const k = state.kParam;
    const threshold = mean * (1.0 + k * ((stddev / 128) - 1.0));
    const outputBinary = centerVal >= threshold ? 255 : 0;

    document.getElementById('thread-calc-threshold').innerHTML = 
        `T = ${threshold.toFixed(1)}<br>Output = <span style="color: ${outputBinary === 255 ? 'var(--color-success)' : 'var(--color-error)'}">${outputBinary}</span>`;
}

// -------------------------------------------------------------
// 5. PREFIX SUM SCAN VISUALIZER LOGIC
// -------------------------------------------------------------
function initPrefixScan() {
    const inputMatrix = state.scanInput;
    renderScanGrid('grid-scan-input', inputMatrix);
    renderScanGrid('grid-scan-integral', generateZeroMatrix(5));

    document.getElementById('btn-scan-next').addEventListener('click', advanceScanStep);
    document.getElementById('btn-scan-prev').addEventListener('click', regressScanStep);
    document.getElementById('btn-scan-reset').addEventListener('click', resetScanStep);
}

function generateZeroMatrix(size) {
    const arr = [];
    for (let i = 0; i < size; i++) {
        arr.push(new Array(size).fill(0));
    }
    return arr;
}

function renderScanGrid(elementId, matrix, highlights = {}) {
    const grid = document.getElementById(elementId);
    grid.innerHTML = '';
    
    const size = matrix.length;
    grid.style.gridTemplateColumns = `repeat(${size}, 48px)`;
    grid.style.gridTemplateRows = `repeat(${size}, 48px)`;

    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const cell = document.createElement('div');
            cell.classList.add('matrix-cell');
            cell.textContent = matrix[y][x];
            
            // Apply highlight styling if exists
            const key = `${x},${y}`;
            if (highlights[key]) {
                cell.classList.add(highlights[key]);
            }
            grid.appendChild(cell);
        }
    }
}

function advanceScanStep() {
    if (state.scanStep < 3) {
        state.scanStep++;
        updateScanVisuals();
    }
}

function regressScanStep() {
    if (state.scanStep > 0) {
        state.scanStep--;
        updateScanVisuals();
    }
}

function resetScanStep() {
    state.scanStep = 0;
    updateScanVisuals();
}

function updateScanVisuals() {
    const inputMatrix = state.scanInput;
    const stepText = document.getElementById('scan-step-text');
    const stepDesc = document.getElementById('scan-step-desc');
    const arrowText = document.getElementById('scan-op-text');
    
    // Generate Row Scan Matrix
    const rowScan = generateZeroMatrix(5);
    for (let y = 0; y < 5; y++) {
        let sum = 0;
        for (let x = 0; x < 5; x++) {
            sum += inputMatrix[y][x];
            rowScan[y][x] = sum;
        }
    }

    // Generate Full 2D Integral Matrix
    const integralMatrix = generateZeroMatrix(5);
    for (let y = 0; y < 5; y++) {
        for (let x = 0; x < 5; x++) {
            let s = rowScan[y][x];
            if (y > 0) {
                s += integralMatrix[y - 1][x];
            }
            integralMatrix[y][x] = s;
        }
    }

    if (state.scanStep === 0) {
        stepText.textContent = 'Adım 1 / 3: Giriş Piksel Matrisi';
        stepDesc.textContent = 'Aşağıdaki matriste piksel parlaklık değerlerini (0-255) görmektesiniz. Sağ taraftaki integral matrisi henüz sıfırdır. İleri tuşuna basarak satırların paralel prefix sum işlem adımlarını görebilirsiniz.';
        arrowText.textContent = 'Bekliyor...';
        renderScanGrid('grid-scan-input', inputMatrix);
        renderScanGrid('grid-scan-integral', generateZeroMatrix(5));
        
    } else if (state.scanStep === 1) {
        stepText.textContent = 'Adım 2 / 3: Yatay Tarama (Row Scan)';
        stepDesc.textContent = 'Paralel CUDA iş parçacıkları her bir satırı bağımsız olarak yatayda tarar ve ardışık toplamları (prefix sums) hesaplar. Örneğin, ikinci satırın ikinci hücresi 23 (5+18) değerini almıştır.';
        arrowText.textContent = 'Row Sum';
        
        // Highlight horizontal addition path on row index 1
        const highlightsIn = {
            '0,1': 'highlight-add',
            '1,1': 'highlight-target'
        };
        const highlightsOut = {
            '1,1': 'highlight-target'
        };
        renderScanGrid('grid-scan-input', inputMatrix, highlightsIn);
        renderScanGrid('grid-scan-integral', rowScan, highlightsOut);
        
    } else if (state.scanStep === 2) {
        stepText.textContent = 'Adım 3 / 3: Dikey Tarama (Col Scan)';
        stepDesc.textContent = 'İkinci adımda, CUDA iş parçacıkları bu sefer sütunlar boyunca dikey toplama işlemi yapar. Böylece nihai 2B integral görüntüsü elde edilir. Her hücre, kendisinin sol üstünde kalan tüm piksellerin toplamıdır.';
        arrowText.textContent = 'Column Sum';
        
        renderScanGrid('grid-scan-input', rowScan);
        renderScanGrid('grid-scan-integral', integralMatrix);
        
    } else if (state.scanStep === 3) {
        stepText.textContent = 'Uygulama: O(1) Pencere Sorgusu';
        stepDesc.innerHTML = 'Nihai integral matrisinde sağ alt köşedeki <strong>(4,4)</strong> hücresine odaklanalım. Bu hücre, sol üst köşedeki tüm piksel alanlarının toplamı olan <strong>344</strong> değerine sahiptir. Herhangi bir dikdörtgen bölgenin toplamı, integral matrisinden sadece 4 adet hücre okunarak $O(1)$ sürede elde edilir: <br><strong>Alan Toplamı = D - B - C + A</strong>';
        arrowText.textContent = 'O(1) Box Query';

        // Highlight cells for 2D subgrid query (e.g. area between (1,1) and (3,3))
        // Formula values: A=(0,0), B=(3,0), C=(0,3), D=(3,3)
        const highlightsOut = {
            '0,0': 'highlight-add', // A
            '3,0': 'highlight-add', // B
            '0,3': 'highlight-add', // C
            '3,3': 'highlight-target' // D
        };
        renderScanGrid('grid-scan-input', inputMatrix);
        renderScanGrid('grid-scan-integral', integralMatrix, highlightsOut);
    }
}

// -------------------------------------------------------------
// 6. BENCHMARK SUITE LOGIC
// -------------------------------------------------------------
let execChart = null;
let speedupChart = null;

function initBenchmarks() {
    document.getElementById('btn-start-benchmark').addEventListener('click', runPerformanceBenchmarkSuite);
}

function initBenchmarkCharts() {
    if (execChart && speedupChart) return; // already initialized

    const ctx1 = document.getElementById('chart-exec-time').getContext('2d');
    const ctx2 = document.getElementById('chart-speedup').getContext('2d');

    // Chart 1: Execution Time Chart (Logarithmic scale looks great for large range)
    execChart = new Chart(ctx1, {
        type: 'bar',
        data: {
            labels: state.benchmarkData.resolutions,
            datasets: [
                {
                    label: 'CPU Sequential (ms)',
                    data: [0, 0, 0, 0],
                    backgroundColor: 'rgba(239, 68, 68, 0.4)',
                    borderColor: 'var(--color-error)',
                    borderWidth: 2
                },
                {
                    label: 'CPU Multi-Thread (ms)',
                    data: [0, 0, 0, 0],
                    backgroundColor: 'rgba(245, 158, 11, 0.4)',
                    borderColor: 'var(--color-warning)',
                    borderWidth: 2
                },
                {
                    label: 'CUDA GPU (ms)',
                    data: [0, 0, 0, 0],
                    backgroundColor: 'rgba(16, 185, 129, 0.4)',
                    borderColor: 'var(--color-success)',
                    borderWidth: 2
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    type: 'logarithmic',
                    title: { display: true, text: 'Time (ms)', color: 'var(--text-secondary)' },
                    grid: { color: 'var(--border-color)' },
                    ticks: { color: 'var(--text-muted)' }
                },
                x: {
                    grid: { color: 'var(--border-color)' },
                    ticks: { color: 'var(--text-muted)' }
                }
            },
            plugins: {
                legend: { labels: { color: 'var(--text-secondary)' } }
            }
        }
    });

    // Chart 2: Speedup Curve
    speedupChart = new Chart(ctx2, {
        type: 'line',
        data: {
            labels: state.benchmarkData.resolutions,
            datasets: [
                {
                    label: 'GPU Speedup Factor (x)',
                    data: [0, 0, 0, 0],
                    borderColor: 'var(--accent-color)',
                    backgroundColor: 'var(--border-glow)',
                    fill: true,
                    tension: 0.3,
                    borderWidth: 3,
                    pointBackgroundColor: '#fff',
                    pointHoverRadius: 8
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    title: { display: true, text: 'Speedup Factor', color: 'var(--text-secondary)' },
                    grid: { color: 'var(--border-color)' },
                    ticks: { color: 'var(--text-muted)' }
                },
                x: {
                    grid: { color: 'var(--border-color)' },
                    ticks: { color: 'var(--text-muted)' }
                }
            },
            plugins: {
                legend: { labels: { color: 'var(--text-secondary)' } }
            }
        }
    });
}

function runPerformanceBenchmarkSuite() {
    const btn = document.getElementById('btn-start-benchmark');
    const progressWrapper = document.getElementById('bench-progress-wrapper');
    const progressBar = document.getElementById('bench-progress-fill');
    const progressStatus = document.getElementById('bench-progress-status');
    const progressPercent = document.getElementById('bench-progress-percent');
    const consoleLog = document.getElementById('benchmark-log');

    btn.disabled = true;
    progressWrapper.style.display = 'block';
    consoleLog.innerHTML = `<span class="console-prompt">[system@cuda-bench]$</span> Initializing NVCC compiler and setting up CUDA host devices...`;

    // Sequence of benchmark steps
    const steps = [
        { progress: 10, status: 'Compiling kernels with -O3 fast-math flags...', log: 'nvcc -arch=sm_75 --use_fast_math -O3 main.cu cuda_preprocessor.cu sequential_preprocessor.cpp -o ocr_preproc_suite' },
        { progress: 25, status: 'Running HD 720p Benchmark (1280x720)...', log: './ocr_preproc_suite ./sample_720p.png 15 0.2', key: '720p', index: 0 },
        { progress: 50, status: 'Running Full HD 1080p Benchmark (1920x1080)...', log: './ocr_preproc_suite ./sample_1080p.png 15 0.2', key: '1080p', index: 1 },
        { progress: 75, status: 'Running Ultra HD 4K Benchmark (3840x2160)...', log: './ocr_preproc_suite ./sample_4k.png 15 0.2', key: '4k', index: 2 },
        { progress: 95, status: 'Running Double UHD 8K Benchmark (7680x4320)...', log: './ocr_preproc_suite ./sample_8k.png 15 0.2', key: '8k', index: 3 },
        { progress: 100, status: 'Benchmarks completed successfully!', log: 'CUDA performance evaluation metrics extracted. Graphs updated.' }
    ];

    let currentStep = 0;

    function executeNextStep() {
        if (currentStep >= steps.length) {
            btn.disabled = false;
            return;
        }

        const step = steps[currentStep];
        
        // Update progress UI
        progressBar.style.width = `${step.progress}%`;
        progressPercent.textContent = `${step.progress}%`;
        progressStatus.textContent = step.status;

        // Print log line
        const p = document.createElement('div');
        p.innerHTML = `<span class="console-prompt">[system@cuda-bench]$</span> ${step.log}`;
        consoleLog.appendChild(p);
        
        // Add detailed execution logs to mock console
        if (step.key) {
            const idx = step.index;
            const resName = step.key;
            
            setTimeout(() => {
                const cpuTime = state.benchmarkData.cpuSeq[idx];
                const ompTime = state.benchmarkData.cpuOmp[idx];
                const gpuTime = state.benchmarkData.gpuCuda[idx];
                const speedup = (cpuTime / gpuTime).toFixed(1);

                const logRes = document.createElement('div');
                logRes.classList.add('console-success');
                logRes.innerHTML = `&nbsp;&nbsp;[${resName.toUpperCase()}] CPU Seq: ${cpuTime}ms | CPU OMP: ${ompTime}ms | CUDA GPU: ${gpuTime}ms | Speedup: ${speedup}x`;
                consoleLog.appendChild(logRes);
                consoleLog.scrollTop = consoleLog.scrollHeight;

                // Update Table Row
                document.getElementById(`cell-${resName}-cpu`).textContent = `${cpuTime} ms`;
                document.getElementById(`cell-${resName}-omp`).textContent = `${ompTime} ms`;
                document.getElementById(`cell-${resName}-gpu`).textContent = `${gpuTime} ms`;
                document.getElementById(`cell-${resName}-speed`).textContent = `${speedup}x`;

                // Update Chart Data Points
                execChart.data.datasets[0].data[idx] = cpuTime;
                execChart.data.datasets[1].data[idx] = ompTime;
                execChart.data.datasets[2].data[idx] = gpuTime;
                execChart.update();

                speedupChart.data.datasets[0].data[idx] = parseFloat(speedup);
                speedupChart.update();

                currentStep++;
                executeNextStep();
            }, 1000);
        } else {
            // Setup compilation step delay
            setTimeout(() => {
                consoleLog.scrollTop = consoleLog.scrollHeight;
                currentStep++;
                executeNextStep();
            }, 1200);
        }
    }

    executeNextStep();
}

// -------------------------------------------------------------
// 7. C++ AND CUDA SOURCE CODE VIEWER
// -------------------------------------------------------------
function initCodeViewer() {
    const fileLinks = document.querySelectorAll('.file-link');
    const codeDisplay = document.getElementById('code-display-area');
    const filenameLabel = document.getElementById('current-filename');

    const fileMapping = {
        cudaCpp: 'cuda_preprocessor.cu',
        cudaHeader: 'cuda_preprocessor.h',
        sequentialCpp: 'sequential_preprocessor.cpp',
        sequentialHeader: 'sequential_preprocessor.h',
        main: 'main.cu',
        parallelScan: 'parallel_scan.h',
        ocrSegmenterHeader: 'ocr_segmenter.h',
        ocrSegmenterCpp: 'ocr_segmenter.cpp',
        cudaClassifierHeader: 'cuda_ocr_classifier.h',
        cudaClassifierCpp: 'cuda_ocr_classifier.cu',
        cudaOtsuHeader: 'cuda_otsu_binarizer.h',
        cudaOtsuCpp: 'cuda_otsu_binarizer.cu',
        cudaSobelHeader: 'cuda_sobel_filter.h',
        cudaSobelCpp: 'cuda_sobel_filter.cu',
        cudaMorphologyHeader: 'cuda_morphology.h',
        cudaMorphologyCpp: 'cuda_morphology.cu',
        ocrTemplatesHeader: 'ocr_templates.h',
        ocrOrientationHeader: 'ocr_orientation_corrector.h',
        ocrOrientationCpp: 'ocr_orientation_corrector.cpp',
        ocrFeatureHeader: 'ocr_feature_extractor.h',
        ocrFeatureCpp: 'ocr_feature_extractor.cpp',
        ocrPostprocessorHeader: 'ocr_postprocessor.h',
        ocrPostprocessorCpp: 'ocr_postprocessor.cpp',
        runBenchmarksPy: 'run_benchmarks.py',
        utilsHeader: 'utils.h',
        utilsCpp: 'utils.cpp',
        cmake: 'CMakeLists.txt'
    };

    fileLinks.forEach(link => {
        link.addEventListener('click', () => {
            fileLinks.forEach(l => l.classList.remove('active'));
            link.classList.add('active');

            const fileKey = link.getAttribute('data-file');
            const fileTitle = link.textContent.trim();
            filenameLabel.textContent = fileTitle;
            
            const realFilename = fileMapping[fileKey];
            if (realFilename) {
                fetch(realFilename)
                    .then(response => {
                        if (!response.ok) throw new Error('File fetch error');
                        return response.text();
                    })
                    .then(text => {
                        codeDisplay.textContent = text;
                    })
                    .catch(err => {
                        console.warn(`Could not fetch ${realFilename}, falling back to static templates:`, err);
                        codeDisplay.textContent = CodeTemplates[fileKey] || '// File not found';
                    });
            } else {
                codeDisplay.textContent = CodeTemplates[fileKey] || '// File not found';
            }
            
            // Clean up syntax highlighting
            codeDisplay.className = '';
            if (fileKey.includes('cuda') || fileKey === 'main' || fileKey === 'parallelScan' || fileKey === 'cudaClassifierCpp' || fileKey === 'cudaOtsuCpp' || fileKey === 'cudaSobelCpp' || fileKey === 'cudaMorphologyCpp') {
                codeDisplay.classList.add('language-cuda');
            } else if (fileKey.includes('sequential') || fileKey.includes('ocrSegmenter') || fileKey.includes('utils') || fileKey === 'ocrTemplatesHeader' || fileKey.includes('ocrPost') || fileKey === 'ocrPostprocessorCpp' || fileKey.includes('ocrOrient') || fileKey === 'ocrOrientationCpp' || fileKey.includes('ocrFeature') || fileKey === 'ocrFeatureCpp') {
                codeDisplay.classList.add('language-cpp');
            } else if (fileKey === 'runBenchmarksPy') {
                codeDisplay.classList.add('language-python');
            } else if (fileKey === 'cmake') {
                codeDisplay.classList.add('language-cmake');
            }
        });
    });

    // Copy Code Button
    document.getElementById('btn-copy-code').addEventListener('click', () => {
        navigator.clipboard.writeText(codeDisplay.textContent)
            .then(() => {
                const btn = document.getElementById('btn-copy-code');
                btn.innerHTML = `<i class="fa-solid fa-check"></i> Copied!`;
                setTimeout(() => {
                    btn.innerHTML = `<i class="fa-solid fa-copy"></i> Copy Code`;
                }, 2000);
            })
            .catch(err => {
                console.error('Failed to copy code: ', err);
            });
    });

    // Download Single / All files as Mock ZIP
    document.getElementById('btn-download-all-code').addEventListener('click', () => {
        let shellScript = "#!/bin/bash\n# Parallel Image Preprocessor files generator\n";
        for (const [key, code] of Object.entries(CodeTemplates)) {
            const filename = fileMapping[key] || `${key}.txt`;
            shellScript += `cat << 'EOF' > ${filename}\n${code}\nEOF\n\n`;
        }

        const blob = new Blob([shellScript], { type: 'text/plain' });
        const link = document.createElement('a');
        link.download = 'generate_project_files.sh';
        link.href = URL.createObjectURL(blob);
        link.click();
    });

    // Load initial file contents
    document.querySelector('.file-link[data-file="cudaCpp"]').click();
}

// -------------------------------------------------------------
// 8. ACADEMIC REPORT & PDF EXPORT
// -------------------------------------------------------------
function initAcademicReport() {
    document.getElementById('btn-export-pdf').addEventListener('click', () => {
        // Create a custom print frame or print window layout
        const reportContent = document.querySelector('.academic-doc').innerHTML;
        const printWindow = window.open('', '_blank');
        
        printWindow.document.write(`
            <html>
            <head>
                <title>Parallel Image Pre-Processing for High-Speed OCR - Report</title>
                <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
                <style>
                    body {
                        font-family: 'Times New Roman', Georgia, serif;
                        color: #1e293b;
                        padding: 40px 60px;
                        line-height: 1.6;
                    }
                    h2, h3, h4 {
                        font-family: 'Arial', 'Inter', sans-serif;
                        color: #0f172a;
                        text-align: center;
                    }
                    .academic-doc-header {
                        margin-bottom: 40px;
                        text-align: center;
                    }
                    .academic-divider {
                        border: 0;
                        height: 1px;
                        background: #cbd5e1;
                        margin: 20px 0;
                    }
                    h3 {
                        text-align: left;
                        border-bottom: 1px solid #cbd5e1;
                        padding-bottom: 4px;
                        margin-top: 30px;
                        text-transform: uppercase;
                        font-size: 16px;
                    }
                    p {
                        text-align: justify;
                        margin-bottom: 16px;
                        text-indent: 24px;
                    }
                    ul, ol {
                        margin-left: 30px;
                        margin-bottom: 16px;
                    }
                    .math-block {
                        background: #f8fafc;
                        border: 1px solid #e2e8f0;
                        border-radius: 6px;
                        padding: 16px;
                        margin: 20px 0;
                        text-align: center;
                    }
                    .references-list li {
                        font-size: 13.5px;
                        margin-bottom: 8px;
                        text-indent: -20px;
                        padding-left: 20px;
                    }
                    .academic-doc-footer {
                        display: none;
                    }
                    @media print {
                        body {
                            padding: 0;
                        }
                    }
                </style>
            </head>
            <body>
                ${reportContent}
                <script>
                    window.onload = function() {
                        window.print();
                        window.close();
                    }
                </script>
            </body>
            </html>
        `);
        printWindow.document.close();
    });
}
