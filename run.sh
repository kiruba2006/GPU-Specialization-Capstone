#!/bin/bash

set -e

cd "$(dirname "$0")"

echo "===================================="
echo "GPU IMAGE PROCESSING USING CUDA"
echo "===================================="

echo "Compiling CUDA program..."
make

echo "Starting image processing..."
./image_processor ppm_images output_images

echo "===================================="
echo "PROJECT EXECUTION COMPLETED!"
echo "===================================="
