#!/usr/bin/env bash
# engine-nemochonk/build.sh — build the P100-native NemoChonk engine (scream-nc) in engine-nemochonk/build.
# Uses the local CUDA 12.9 toolkit + g++-14 when present; override with CUDA=/path or CXX_=/path.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)

CUDA=${CUDA:-$HOME/Projects/Strata-build/cuda-12.9.2-glibc244}
if [ -x "$CUDA/bin/nvcc" ]; then
  export CUDACXX="$CUDA/bin/nvcc"
  export CUDAToolkit_ROOT="$CUDA"
  export PATH="$CUDA/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
CXX=${CXX_:-g++-14}
CXX_COMPILER=${CXX_COMPILER:-g++-14}
BUILD=${BUILD:-$HERE/build}
ARCH=${ARCH:-60}
JOBS=${JOBS:-8}

cmake -S "$HERE" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX_COMPILER" \
  -DCUDAToolkit_ROOT="$CUDA"
cmake --build "$BUILD" -j "$JOBS" "$@"
echo "scream-nc build done: $BUILD/scream-nc"
