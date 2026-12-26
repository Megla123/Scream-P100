#!/bin/bash
# engine-nh/build.sh: builds engine-nh/nh for two Tesla P100 (sm_60). nvcc from CUDA (default /opt/cuda-12.9), host g++-13.
# The serving protocol (nh --serve) is Scream's, from engine-m5n/src (q4e_serve.cpp / .hpp).
set -e
D=$(cd "$(dirname "$0")" && pwd)
CUDA=${CUDA:-/opt/cuda-12.9}; export PATH=$CUDA/bin:$PATH
CXX=${CXX:-g++-13}; ARCH=${ARCH:-sm_60}
nvcc -O3 -std=c++17 -arch=$ARCH -ccbin $CXX -lineinfo -Xcompiler -fopenmp -lgomp -I"$D/../engine-m5n/src" -o "$D/nh.new" \
    "$D/src/nh.cu" "$D/src/gguf_min.cpp" "$D/../engine-m5n/src/q4e_serve.cpp" -lpthread
mv "$D/nh.new" "$D/nh"
echo "built $D/nh"
