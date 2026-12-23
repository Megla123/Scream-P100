#!/usr/bin/env bash
# engine-nemochonk/build.sh — build the P100-native NemoChonk engine (scream-nc).
#
#   bash engine-nemochonk/build.sh [cmake --build args...]
#
# Nothing is hard-coded to one machine: the CUDA toolkit, host compiler and
# generator are discovered, and every one of them can be overridden:
#
#   CUDA=/path/to/cuda      CUDA toolkit root (else nvcc on PATH, /usr/local/cuda*)
#   CUDACXX=/path/to/nvcc   CUDA compiler (else $CUDA/bin/nvcc or nvcc on PATH)
#   CXX_=clang++ / CXX=...  host C++ compiler (else g++, c++, clang++)
#   CUDAHOSTCXX=...         compiler nvcc uses for host code (default: $CXX)
#   CMAKE_GENERATOR=...     Ninja if available, else "Unix Makefiles"
#   ARCH=60                 CUDA architectures (default sm_60 for Tesla P100)
#   BUILD=dir  JOBS=N       build directory / parallel jobs
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

# --- CUDA toolkit -----------------------------------------------------------------
CUDA=${CUDA:-${CUDA_HOME:-${CUDA_PATH:-}}}
if [ -z "${CUDACXX:-}" ]; then
  if [ -n "$CUDA" ] && [ -x "$CUDA/bin/nvcc" ]; then
    CUDACXX="$CUDA/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    CUDACXX=$(command -v nvcc)
  else
    for d in /usr/local/cuda /usr/local/cuda-12 /usr/local/cuda-12.* /opt/cuda; do
      if [ -x "$d/bin/nvcc" ]; then CUDACXX="$d/bin/nvcc"; CUDA="$d"; break; fi
    done
  fi
fi
if [ -z "${CUDACXX:-}" ] || [ ! -x "$CUDACXX" ]; then
  echo "build.sh: nvcc not found; set CUDA=/path/to/cuda or CUDACXX=/path/to/nvcc" >&2
  exit 1
fi
if [ -z "${CUDA:-}" ]; then CUDA=$(cd "$(dirname "$CUDACXX")/.." && pwd); fi
export PATH="$CUDA/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDACXX CUDAToolkit_ROOT="$CUDA"

# --- host compiler ----------------------------------------------------------------
if [ -z "${CXX:-}" ]; then
  for c in "${CXX_:-}" g++ c++ clang++; do
    if [ -n "$c" ] && command -v "$c" >/dev/null 2>&1; then CXX="$c"; break; fi
  done
fi
if [ -z "${CXX:-}" ]; then
  echo "build.sh: no C++ compiler found; set CXX=g++ (or CXX_=...)" >&2
  exit 1
fi
CUDAHOSTCXX=${CUDAHOSTCXX:-$CXX}

# --- generator --------------------------------------------------------------------
if [ -z "${CMAKE_GENERATOR:-}" ]; then
  if command -v ninja >/dev/null 2>&1; then CMAKE_GENERATOR=Ninja; else CMAKE_GENERATOR="Unix Makefiles"; fi
fi

BUILD=${BUILD:-$HERE/build}
ARCH=${ARCH:-60}
JOBS=${JOBS:-8}
command -v cmake >/dev/null 2>&1 || { echo "build.sh: cmake not found" >&2; exit 1; }

echo "build.sh: nvcc=$CUDACXX  cuda=$CUDA  cxx=$CXX  generator=$CMAKE_GENERATOR  arch=$ARCH"
cmake -S "$HERE" -B "$BUILD" -G "$CMAKE_GENERATOR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCUDAToolkit_ROOT="$CUDA"
cmake --build "$BUILD" -j "$JOBS" "$@"
echo "scream-nc build done: $BUILD/scream-nc"
