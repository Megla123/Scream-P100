#!/bin/bash
# Build engine-casc3 for Tesla P100 (sm_60). Requires CUDA 12 toolkit (nvcc).
set -e
cd "$(dirname "$0")"
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
ARCH="${ARCH:-sm_60}"
"$NVCC" -O3 -std=c++17 -arch=$ARCH -ccbin "$CXX" -I. \
    -o casc3 casc3.cu -lcudart 2>&1 | tail -20
echo "built: engine-casc3/casc3"
