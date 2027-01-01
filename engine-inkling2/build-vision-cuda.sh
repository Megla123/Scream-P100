#!/bin/bash
# Build only the CUDA projector helper from the llama.cpp source prepared by build.sh.
set -euo pipefail
cd "$(dirname "$0")"
H=$(pwd)
LB="$H/build/llama.cpp"
OUT="$H/build/llama-vision-cuda"
if [ -n "${CUDA:-}" ]; then
  export PATH=$CUDA/bin:$PATH
  if [ -z "${NVCC:-}" ] && [ -z "${CUDACXX:-}" ] && [ ! -x "$CUDA/bin/nvcc" ]; then
    echo "build-vision-cuda: CUDA=$CUDA has no bin/nvcc (set CUDA to a CUDA 12.x toolkit root, or NVCC/CUDACXX)" >&2
    exit 1
  fi
fi
NVCC=${NVCC:-${CUDACXX:-$(command -v nvcc || true)}}
if [ -n "$NVCC" ] && [ ! -x "$NVCC" ]; then NVCC=$(command -v "$NVCC" 2>/dev/null || true); fi
[ -n "$NVCC" ] && [ -x "$NVCC" ] || { echo "no nvcc (set CUDA=<toolkit root>, NVCC or CUDACXX)" >&2; exit 1; }
NVCC=$(readlink -f "$NVCC")
# CUDA 12.0-12.3 accept gcc <= 12, 12.4-12.7 <= 13: pick the newest g++ the toolkit accepts (or honour HOST_CXX)
if [ -z "${HOST_CXX:-}" ]; then
  CUDA_VER=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
  case "$CUDA_VER" in
    12.[0-3]*) gcc_max=12 ;;
    12.[4-7]*) gcc_max=13 ;;
    *) gcc_max=14 ;;
  esac
  for c in g++-$gcc_max g++-$((gcc_max - 1)) g++-$((gcc_max - 2)) g++; do
    if command -v "$c" >/dev/null 2>&1 && [ "$("$c" -dumpversion | cut -d. -f1)" -le "$gcc_max" ]; then
      HOST_CXX=$(command -v "$c"); break
    fi
  done
fi
[ -n "${HOST_CXX:-}" ] || { echo "no host C++ compiler the CUDA toolkit accepts; set HOST_CXX" >&2; exit 1; }

[ -f "$LB/CMakeLists.txt" ] || { echo "Run build.sh first to prepare the pinned llama.cpp source." >&2; exit 2; }
. "$H/../scripts/toolchain.sh"
cuda_arch=${INK2_VISION_CUDA_ARCHITECTURES:-60;61}; cuda_arch=${cuda_arch%%;*}; cuda_arch=${cuda_arch%%-*}
[[ $cuda_arch =~ ^[0-9]+$ ]] || cuda_arch=60
cuda_flags=${CUDAFLAGS:-}
probe_split_flags "$cuda_flags" || { echo "build-vision-cuda: CUDAFLAGS is not a valid flag string (unbalanced quote)" >&2; exit 1; }
if probe_cuda_toolchain_cmake "$NVCC" "$HOST_CXX" "sm_$cuda_arch" ${PROBE_FLAGS[@]+"${PROBE_FLAGS[@]}"}; then
  if [ "$CUDA_COMPAT_MODE" = fallback ]; then
    cuda_flags="${cuda_flags:+$cuda_flags }$CUDA_COMPAT_CMAKE_FLAGS"
    echo "build-vision-cuda: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h (glibc C23 math vs CUDA headers)"
  else
    echo "build-vision-cuda: CUDA toolchain probe: default CUDA flags work"
  fi
else
  echo "build-vision-cuda: CUDA toolchain probe failed (default and glibc compatibility flags; see the output above)" >&2
  exit 1
fi
CUDAFLAGS="$cuda_flags" cmake -S "$LB" -B "$OUT" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$HOST_CXX" -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_ARCHITECTURES="${INK2_VISION_CUDA_ARCHITECTURES:-60;61}" \
  -DCMAKE_CUDA_FLAGS="$cuda_flags" \
  -DGGML_NATIVE="${INK2_VISION_NATIVE_CPU:-OFF}" \
  -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF
cmake --build "$OUT" --target mtmd -j "${INK2_VISION_BUILD_JOBS:-1}"
"$HOST_CXX" -O2 -std=c++17 -I"$LB/include" -I"$LB/ggml/include" -I"$LB/tools/mtmd" \
  -o "$H/build/ink2_vis_cuda" "$H/src/ink2_vis.cpp" \
  -L"$OUT/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$OUT/bin"
