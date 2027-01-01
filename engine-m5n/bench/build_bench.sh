#!/bin/bash
# build_bench.sh SRC.cu OUT [KERNELS]: a kernel bench built as the engine is: sassfix.py behind ptxas for KERNELS (none: plain nvcc)
set -eu
S=$(readlink -f "$1"); O=$(readlink -m "$2"); N=${3:-}; D=$(cd "$(dirname "$0")/.." && pwd); FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
W=$(mktemp -d "${TMPDIR:-/tmp}/bb.XXXXXX"); trap 'rm -rf "$W"' EXIT
. "$D/../scripts/toolchain.sh"
if [ -n "${CUDA:-}" ]; then NVCC=${NVCC:-$CUDA/bin/nvcc}; export PATH=$CUDA/bin:$PATH; fi
HOST_CXX=${CXX:-g++-13}
if [[ $HOST_CXX != */* ]]; then HOST_CXX=$(command -v "$HOST_CXX" 2>/dev/null || echo "$HOST_CXX"); fi
NVCC_BIN=${NVCC:-${CUDACXX:-nvcc}}
if [[ $NVCC_BIN != */* ]]; then NVCC_BIN=$(command -v "$NVCC_BIN" 2>/dev/null || true); fi
[ -n "$NVCC_BIN" ] && [ -x "$NVCC_BIN" ] || { echo "build_bench: no nvcc (set CUDA=<toolkit root> or NVCC)" >&2; exit 1; }
NVCC_BIN=$(readlink -f "$NVCC_BIN")
NV=("$NVCC_BIN" -O3 -std=c++17 -arch=sm_60 -ccbin "$HOST_CXX" -diag-suppress 177 -Xptxas -v)
if probe_cuda_toolchain "$NVCC_BIN" "$HOST_CXX" sm_60; then
  NVC=("${NV[@]}")
  if [ "$CUDA_COMPAT_MODE" = fallback ]; then
    NVC+=("${CUDA_COMPAT_FLAGS[@]}")
    echo "build_bench: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h (glibc C23 math vs CUDA headers)"
  else
    echo "build_bench: CUDA toolchain probe: default CUDA flags work"
  fi
else
  echo "build_bench: CUDA toolchain probe failed (default and glibc compatibility flags; see the output above)" >&2
  exit 1
fi
cd "$W"
if [ -z "$N" ]; then "${NVC[@]}" -c -o m.o "$S" 2> v.txt; else
  "${NVC[@]}" --keep --keep-dir "$W" --dryrun -c -o "$W/m.o" "$S" 2>&1 | sed -n 's/^#\$ //p' > steps.sh
  awk -v fix="$FIX" -v names="$N" '
    /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
    { print $0 " || exit 1" }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print "python3 \"" fix "\" \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
  ' steps.sh > steps2.sh
  SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash steps2.sh 2> v.txt || { tail -5 v.txt; exit 1; }
fi
"$NVCC_BIN" -arch=sm_60 -ccbin "$HOST_CXX" -o "$O" m.o -lcublas
awk '/Compiling entry function|Function properties/ { n = $0 } /Used [0-9]+ registers/ { match(n, /k_[a-zA-Z0-9_]+/); print substr(n, RSTART, 46) ": " $0 }' v.txt | sed 's/ptxas info *://' | grep -E "${SHOW:-.}" || true
