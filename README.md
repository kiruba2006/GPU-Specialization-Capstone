# GPU-Accelerated Image Processing Using CUDA

## 1. Project Overview

This project demonstrates GPU-accelerated image processing using NVIDIA CUDA.

It performs two image processing operations:
- RGB to Grayscale Conversion
- Sobel Edge Detection

The project processes multiple images in a single execution and compares CPU and GPU execution times.

## 2. Objectives

- Understand CUDA kernel programming.
- Perform image processing using GPU parallelism.
- Process multiple images in one execution.
- Compare CPU and GPU performance.
- Understand CUDA memory transfers and kernel execution.

## 3. Technologies Used

- C++
- NVIDIA CUDA C++
- Google Colab
- Python
- Pillow
- Matplotlib

## 4. Hardware and Environment

- GPU: NVIDIA Tesla T4
- CUDA Toolkit: 13.0
- Compiler: NVCC
- Programming Language: C++ with CUDA

## 5. Dataset

The project uses four real-world input images:

1. Dog
2. Landscape
3. Flower
4. City

The input images are converted into PPM format before CUDA processing.

## 6. CUDA Kernels

### Grayscale Kernel

The grayscale kernel converts RGB pixels into grayscale values using:

Gray = 0.299R + 0.587G + 0.114B

### Sobel Kernel

The Sobel kernel detects image edges using horizontal and vertical gradients.

It calculates the edge magnitude from the two gradients.

## 7. CPU and GPU Comparison

The project implements grayscale conversion and Sobel edge detection on both CPU and GPU.

CUDA events are used to measure GPU execution time.

CPU and GPU outputs are compared to validate correctness.

## 8. Project Execution

### Compile the CUDA program

```bash
nvcc -O2 -std=c++17 main.cu -o image_processor
```

### Run the program

```bash
./image_processor ppm_images output_images
```

### Run using the shell script

```bash
chmod +x run.sh
./run.sh
```

The program processes all PPM images in the input directory and generates grayscale and Sobel edge-detected images.

## 9. Performance Analysis

The project records CPU and GPU execution times for each input image.

Performance measurements are stored in `results/performance.csv` and visualized using a performance comparison graph.

The GPU execution time includes CUDA processing and memory transfer overhead. Actual performance depends on image dimensions and hardware.

## 10. Output Files

- `output_images/grayscale/` – Grayscale images.
- `output_images/edges/` – Sobel edge-detected images.
- `results/performance.csv` – CPU and GPU timing results.
- `results/execution.log` – Program execution details.
- `results/performance_graph.png` – Performance comparison graph.
- `results/correctness_validation.txt` – CPU and GPU correctness results.

## 11. Conclusion

This project demonstrates GPU-based image processing using NVIDIA CUDA.

It implements RGB-to-grayscale conversion and Sobel edge detection using CUDA kernels. Multiple images are processed in a single execution, and CPU and GPU results are compared for correctness and performance.

Through this project, we gained practical experience in CUDA programming, GPU memory management, parallel processing, performance measurement, and correctness validation.

Future improvements may include processing larger datasets, optimizing CUDA kernels, and exploring additional image processing techniques.
