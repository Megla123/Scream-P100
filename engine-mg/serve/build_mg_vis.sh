#!/bin/bash
# Build serve/mg_vis (CPU) and serve/mg_vis-gpu (CUDA sm_60) from mg_vis.cpp.
# mg_vis-gpu needs the llama-cuda60 build with GGML_CUDA_FORCE_CUBLAS=ON:
# on Pascal ggml's MMQ/vec_dot paths accumulate quantized matmuls in fp16,
# whose 65504 ceiling overflows this projector's q8_0 FFN down-projection
# (values to ~1.8e5) -> Inf, then NaN rows after the final norm. cuBLAS in
# F32 (mg_vis sets GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 when --gpu) is correct
# and only ~15-30% slower. Do not rebuild llama-cuda60 without the flag.
# llama.cpp: the CPU build (MG_VIS_LLAMA, default ../engine-m5n/build/llama.cpp)
# must be b4db4ebf8 or newer (the Glimmer projector, ggml-org/llama.cpp#35153);
# b8cf501a3 is too old and stops with 'unknown projector type: muse-glimmer-1.5'.
# 7e9975545 tested.
set -e
cd "$(dirname "$0")/.."   # engine-mg/
LC="${MG_VIS_LLAMA_CUDA60:-$PWD/build/llama-cuda60}"
if [ -d "$LC/build" ]; then
    if [ -n "${CUDA:-}" ]; then
        export PATH=$CUDA/bin:$PATH
        if [ -z "${NVCC:-}" ] && [ -z "${CUDACXX:-}" ] && [ ! -x "$CUDA/bin/nvcc" ]; then
            echo "build_mg_vis.sh: CUDA=$CUDA has no bin/nvcc (set CUDA to a CUDA 12.x toolkit root, or NVCC)" >&2
            exit 1
        fi
    fi
    . "$PWD/../scripts/toolchain.sh"
    nvcc_bin=${NVCC:-${CUDACXX:-$(command -v nvcc || true)}}
    if [ -n "$nvcc_bin" ] && [ ! -x "$nvcc_bin" ]; then nvcc_bin=$(command -v "$nvcc_bin" 2>/dev/null || true); fi
    [ -n "$nvcc_bin" ] && [ -x "$nvcc_bin" ] || { echo "build_mg_vis.sh: no nvcc (set CUDA=<toolkit root> or NVCC)" >&2; exit 1; }
    nvcc_bin=$(readlink -f "$nvcc_bin")
    host_cxx=${CUDAHOSTCXX:-${CXX:-g++}}
    if [[ $host_cxx != */* ]]; then host_cxx=$(command -v "$host_cxx" 2>/dev/null || true); fi
    [ -n "$host_cxx" ] && [ -x "$host_cxx" ] || { echo "build_mg_vis.sh: no host C++ compiler (set CXX or CUDAHOSTCXX)" >&2; exit 1; }
    cuda_flags=${CUDAFLAGS:-}
    probe_split_flags "$cuda_flags" || { echo "build_mg_vis.sh: CUDAFLAGS is not a valid flag string (unbalanced quote)" >&2; exit 1; }
    if probe_cuda_toolchain_cmake "$nvcc_bin" "$host_cxx" sm_60 ${PROBE_FLAGS[@]+"${PROBE_FLAGS[@]}"}; then
        if [ "$CUDA_COMPAT_MODE" = fallback ]; then
            cuda_flags="${cuda_flags:+$cuda_flags }$CUDA_COMPAT_CMAKE_FLAGS"
            echo "build_mg_vis.sh: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h (glibc C23 math vs CUDA headers)"
        else
            echo "build_mg_vis.sh: CUDA toolchain probe: default CUDA flags work"
        fi
    else
        echo "build_mg_vis.sh: CUDA toolchain probe failed (default and glibc compatibility flags; see the output above)" >&2
        exit 1
    fi
    CUDAFLAGS="$cuda_flags" cmake -S "$LC" -B "$LC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
        -DGGML_CUDA_FORCE_CUBLAS=ON -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$nvcc_bin" -DCMAKE_CUDA_HOST_COMPILER="$host_cxx" \
        -DCMAKE_CUDA_FLAGS="$cuda_flags" >/dev/null
    nice -n 10 make -C "$LC/build" -j4 mtmd llama
fi
L="${MG_VIS_LLAMA:-$PWD/../engine-m5n/build/llama.cpp}"
g++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
    -o serve/mg_vis serve/mg_vis.cpp \
    -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
if [ -d "$LC/build" ]; then
    L="$LC"
    g++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
        -o serve/mg_vis-gpu serve/mg_vis.cpp \
        -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
    echo "built serve/mg_vis and serve/mg_vis-gpu"
else
    echo "no $LC/build: skipping mg_vis-gpu (CPU mg_vis only)"
fi
