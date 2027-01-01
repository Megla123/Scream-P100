#!/bin/bash
# build.sh [--p5000] [OUT] : build engine-mg (Muse Glimmer 1.5 on two P100s, two Quadro P5000s with --p5000, or ARCH=sm_37 for Tesla K80) with nvcc.
#   bash engine-mg/build.sh                 # sm_60, engine-mg/mg (the P100 build, unchanged)
#   bash engine-mg/build.sh --p5000         # sm_61 (MG_ARCH=61, MG_P5000=1, f32 paths), engine-mg/build-p5000/mg
#   ARCH=sm_37 bash engine-mg/build.sh      # sm_37 (Tesla K80, CUDA 11.8 + g++-11)
# Guarded like q4e's gradi.sh: no build under 30 GiB free RAM, and nvcc stops when MemAvailable falls under 20 GiB.
# After ptxas, tools/sassfix.py takes the register bank conflicts out of the hot kernels (the same instructions, other register numbers; read
# back and compared): nvcc's own steps (--dryrun) with one more between ptxas and fatbinary. MG_SASSFIX=0: plain nvcc; sassfix is
# Pascal-specific and skipped for every ARCH other than sm_60 / sm_61.
# Only reading's product and attention: +4 % reading at 185 W (22 Dec 2026); the writing kernels gained nothing.
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/mg}; else OUT=${1:-$D/mg}; fi
ARCH=${ARCH:-sm_60}
if [ "$P5000" = 1 ]; then ARCH=sm_61; ARCHDEF=(-DMG_ARCH=61 -DMG_P5000=1); else
  [[ "$ARCH" =~ ^sm_[0-9]+$ ]] || { echo "build: ARCH=$ARCH: expected sm_<cc> (e.g. sm_60, sm_61, sm_37)"; exit 1; }
  ARCHDEF=(-DMG_ARCH=${ARCH#sm_})
fi
mkdir -p "$(dirname "$OUT")"
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 30 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
NVCC=${NVCC:-${CUDA:+$CUDA/bin/}nvcc}
if [ -z "${CXX:-}" ]; then
  case "$ARCH" in
    sm_35|sm_37) CXX=$(command -v g++-11 || command -v g++-10 || command -v g++ || echo g++-11) ;;
    *) CXX=g++-13 ;;
  esac
fi
PY=${PY:-python3}
W=$(mktemp -d "${TMPDIR:-/tmp}/mgbuild.XXXXXX"); trap 'rm -rf "$W"' EXIT
NV=("$NVCC" -O3 -std=c++17 -arch="$ARCH" "${ARCHDEF[@]}" -ccbin "$CXX" -diag-suppress 177 -I"$D/src" -I"$D/../engine/src")
[ "$ARCH" != sm_60 ] && NV+=(-Wno-deprecated-gpu-targets)
# The CUDA translation unit gets a toolchain probe first (scripts/toolchain.sh: the shared probe and compatibility
# header):
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     and CPU-affinity declarations the engines use, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
. "$D/../scripts/toolchain.sh"
if probe_cuda_toolchain "${NV[0]}" "$CXX" "$ARCH" "${NV[@]:1}"; then
  NVC=("${NV[@]}")
  if [ "$CUDA_COMPAT_MODE" = fallback ]; then
    NVC+=("${CUDA_COMPAT_FLAGS[@]}")
    echo "build: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h (glibc C23 math vs CUDA headers)"
  else
    echo "build: CUDA toolchain probe: default CUDA flags work"
  fi
else
  echo "build: CUDA toolchain probe failed with default flags and with the glibc compatibility flags" >&2
  exit 1
fi
steps() {
  set -e
  "$CXX" -O3 -std=c++17 -I"$D/src" -c "$D/src/gguf_min.cpp" -o "$W/gguf.o"
  "$CXX" -O3 -std=c++17 -I"$D/src" -c "$D/src/q4e_serve.cpp" -o "$W/serve.o"
  "${NVC[@]}" -c "$D/../engine/src/elastic.cpp" -o "$W/elastic.o"   # MG_VRAM_ELASTIC (nvcc: its own CUDA's headers)
  if [ "${MG_SASSFIX:-1}" = 0 ] || { [ "$ARCH" != sm_60 ] && [ "$ARCH" != sm_61 ]; }; then
    "${NVC[@]}" -c -o "$W/mg.o" "$D/src/mg.cu"
  else
    mkdir -p "$W/k"; cd "$W/k"
    "${NVC[@]}" --keep --keep-dir "$W/k" --dryrun -c -o "$W/mg.o" "$D/src/mg.cu" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
    awk -v py="$PY" -v fix="$D/tools/sassfix.py" -v names="${MG_SASSFIX_KERNELS:-DenseKTILb1,DenseKC,k_gemm3,k_fa}" '
      /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
      { print $0 " || exit 1" }
      /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print py " " fix " \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
    ' "$W/steps.sh" > "$W/steps2.sh"
    grep -q sassfix "$W/steps2.sh" || { echo "error: no ptxas step found for sassfix"; exit 1; }
    SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash "$W/steps2.sh"
  fi
  "$NVCC" -ccbin "$CXX" -o "$OUT.new" "$W/mg.o" "$W/gguf.o" "$W/serve.o" "$W/elastic.o" -lcublas -lcuda
}
(steps > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 20 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 1
done
wait $P || echo "build: failed, see $OUT.log"
grep -iE "error|warning|CHECK" "$OUT.log" | head -30
grep "^sassfix.*HFMA2" "$OUT.log" | awk '{a += $(NF-2); b += $NF; n++} END {if (n) print "sassfix: " n " kernels, bank conflicts " a " -> " b}'
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT"
