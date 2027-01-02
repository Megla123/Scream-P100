#!/usr/bin/env bash
# engine-q4e/build.sh [--p5000 | --v100]: q4e, our own engine for Qwen4-35B-A3B on two Tesla P100s (or P5000 / V100). CUDA files (src/q4e.cu with its headers, and
# smaller ones) and plain C++ files; no CMake, no third-party code in the engine. Beside it build/q4e_vis, the small program that decodes
# pictures for the engine's encoder (with third_party/stb/stb_image.h, public domain).
#
#   bash engine-q4e/build.sh                          # nvcc from PATH, host compiler according to the toolkit
#   CUDA=/usr/local/cuda-12.4 bash engine-q4e/build.sh
#   BENCH=1 bash engine-q4e/build.sh                  # also the chunked-read bench (build/pf_bench)
#   bash engine-q4e/build.sh --v100                   # two Tesla V100 (sm_70, HMMA.884 Tensor Cores, 80 SMs), build-v100/q4e
#   bash engine-q4e/build.sh --p5000                  # two Quadro P5000 (sm_61), build-p5000/q4e
#   F16=1 bash engine-q4e/build.sh --p5000            # comparison build: the P100's f16 prompt path on sm_61, build-f16/
#   KV_INT8=1 bash engine-q4e/build.sh                # int8 K/V build (-DQ4E_KV_INT8=1), build-int8/q4e; the default f16
#                                                     # build is unchanged (no int8 kernels or runtime branches in it)
#   ARCH=sm_52 CUBLAS=1 bash engine-q4e/build.sh      # f32 builds only: the read's dense products through cuBLAS when
#                                                     # Q4E_PF_CUBLAS=1 is set (not the same bits; docs/Q4E.md, M40 section)
#   CUDA=/usr/local/cuda-11.8 ARCH=sm_37 bash engine-q4e/build.sh   # one Tesla K80, two GPUs (Kepler sm_37; CUDA 11.8)
#
# --p5000: the same sources for two Quadro P5000 (sm_61, docs/Q4E.md#two-quadro-p5000-16-gb) into build-p5000/. GP104's FP16
# arithmetic runs at 1/64 of f32, so the prompt path's tiles and products are f32 there (k_gemm32); the decode windows were f32
# already. The P100 build (default, sm_60) is unchanged. CUDA 12.x: CUDA 12.0 cannot build q4e's host code with the profiles'
# compiler, and scripts/toolchain.sh picks g++-12 / 13 / 14 by the toolkit's version.
#
# The P100 build (sm_60) runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the
# read's product k_gemm3 (the same instructions, other register numbers; read back and compared). +2.5 % reading at 125 W, a few minutes
# more the first time (the plans are kept in ~/.cache/sassfix). Behind it engine-mg/tools/sassperm.py exchanges the numbers of whole
# registers in the same kernels for the conflicts that are left (Q4E_SASSPERM=0: without). Q4E_SASSFIX=0, or no python3: plain nvcc.
#
# Output: engine-q4e/build/q4e (--p5000: engine-q4e/build-p5000/q4e; KV_INT8=1: build-int8/q4e, or build-p5000-int8/q4e).
# src/q4e.cu is one large translation unit (every window size
# has its own kernels and graphs): it compiles in 6-10 minutes on one core and takes ~3 GB of RAM. Never build beside a loaded
# engine on a machine that is short of RAM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
say() { echo "q4e build: $*"; }
die() { echo "q4e build: $*" >&2; exit 1; }
P5000=0
V100=0
case "${1:-}" in
  --p5000) P5000=1 ;;
  --v100) V100=1 ;;
  "") ;;
  *) die "unknown option '$1' (--p5000 or --v100)" ;;
esac
ARCH=${ARCH:-sm_60}
if [ "$P5000" = 1 ]; then
  [ "$ARCH" = sm_60 ] || [ "$ARCH" = sm_61 ] || die "ARCH=$ARCH: sm_60 or sm_61"
  ARCH=sm_61
fi
if [ "$V100" = 1 ]; then
  [ "$ARCH" = sm_60 ] || [ "$ARCH" = sm_70 ] || die "ARCH=$ARCH: sm_70 for --v100"
  ARCH=sm_70
elif [ "$ARCH" = sm_70 ]; then
  V100=1
fi
QARCH=60
[ "$ARCH" = sm_61 ] && QARCH=61
[ "$ARCH" = sm_70 ] && QARCH=70
F16=${F16:-0}
if [ "$F16" = 1 ] && [ "$P5000" != 1 ]; then die "F16=1 is the P5000 comparison build: add --p5000"; fi
KV_INT8=${KV_INT8:-0}
case "$KV_INT8" in 0|1) ;; *) die "KV_INT8 must be 0 or 1" ;; esac
[ "$KV_INT8" = 0 ] || [ "$V100" = 0 ] || die "KV_INT8=1: nobody has run it on a V100 yet, leave it out with --v100"
case "$KV_INT8 $ARCH" in "1 sm_35"|"1 sm_37") die "KV_INT8=1: nobody has run it on a Kepler card yet, leave it out with ARCH=$ARCH" ;; esac
# KV_INT8 owns Q4E_KV_INT8: Q4E_NVFLAGS and nvcc's environment flags must not set it. Flags that include
# another file (-include FILE, --options-file FILE) are trusted operator input and are not inspected.
reject_kv_int8() {   # $1: variable name, $2: its value
  if [[ " $2 " =~ Q4E_KV_INT8(=|[^A-Za-z0-9_]) ]]; then
    die "$1: leave Q4E_KV_INT8 out (use KV_INT8=0|1)"
  fi
}
reject_kv_int8 Q4E_NVFLAGS "${Q4E_NVFLAGS:-}"
reject_kv_int8 NVCC_PREPEND_FLAGS "${NVCC_PREPEND_FLAGS:-}"
reject_kv_int8 NVCC_APPEND_FLAGS "${NVCC_APPEND_FLAGS:-}"
. "$ROOT/scripts/toolchain.sh"
pick_toolchain
say "nvcc $CUDA_VER ($NVCC), host compiler $("$HOSTCXX" -dumpfullversion 2>/dev/null || echo '?') ($HOSTCXX), $ARCH"

if [ -n "${B:-}" ]; then
  B="${B%/}"
elif [ "$P5000" = 1 ]; then
  if [ "$F16" = 1 ]; then B="$HERE/build-f16"; else B="$HERE/build-p5000"; fi
elif [ "$V100" = 1 ]; then
  B="$HERE/build-v100"
else
  B="$HERE/build"
fi
# KV_INT8=1 writes its own directory: the suffix is added to the default name or a preset B, once (a B already ending in
# -int8 is kept as given; the default build's directory is never shared with int8 objects)
if [ "$KV_INT8" = 1 ] && [ "${B%-int8}" = "$B" ]; then B="${B}-int8"; fi
mkdir -p "$B"
# ARCH=sm_61: Titan Xp and other GP102 cards (Q4E_TITAN: docs/Q4E.md, "Titan Xp"); Q4E_NVFLAGS: more nvcc flags.
# --p5000 is the P5000 path instead (Q4E_F32): sm_61 without Q4E_TITAN.
# --v100 / ARCH=sm_70: Tesla V100 (Volta, HMMA.884 Tensor Cores, 80 SMs, native fast FP16 + DFlash 2).
# ARCH=sm_52: Tesla M40 (Maxwell, no f16 arithmetic): the same f32 prompt path as the Titan build, src/q4e_sm52.cuh's __hfma2
TITAN=()
if [ "$ARCH" = sm_61 ] && [ "$P5000" = 0 ]; then TITAN=(-DQ4E_TITAN); fi
if [ "$ARCH" = sm_52 ]; then TITAN=(-DQ4E_TITAN -Wno-deprecated-gpu-targets); fi
# ARCH=sm_35 / sm_37: Quadro K6000 (Kepler sm_35) / Tesla K80 (Kepler sm_37): the same f32 prompt path as sm_52
# (Q4E_TITAN); CUDA 11.8 emulates no f16 arithmetic on Kepler, so src/q4e_sm52.cuh supplies all four ops.
if [ "$ARCH" = sm_35 ] || [ "$ARCH" = sm_37 ]; then TITAN=(-DQ4E_TITAN -Wno-deprecated-gpu-targets); fi
if [ "$ARCH" = sm_37 ]; then TITAN+=(-DQ4E_K80); fi
NV=("$NVCC" -O3 -std=c++17 -arch=$ARCH -DQ4E_ARCH=$QARCH -ccbin "$HOSTCXX" -diag-suppress 177 "${TITAN[@]}")
# explicit P5000 / V100 guards for card-specific code paths
[ "$P5000" = 1 ] && NV+=(-DQ4E_P5000=1)
[ "$V100" = 1 ] && NV+=(-DQ4E_V100=1)
# CUBLAS=1 (off unless set): src/q4e_pf_read.cuh's Q4E_PF_CUBLAS path, linked with cuBLAS; the Q4E_TITAN f32 builds only
LIBS=()
if [ "${CUBLAS:-0}" = 1 ]; then
  [ ${#TITAN[@]} -gt 0 ] || die "CUBLAS=1 is for the f32 prompt path only (ARCH=sm_52, sm_35, sm_37, or sm_61 without --p5000)"
  NV+=(-DQ4E_PF_CUBLAS)
  LIBS=(-lcublas)
  say "CUBLAS=1: the read's dense products through cuBLAS when Q4E_PF_CUBLAS=1 is set at run time"
fi
if [ "$F16" = 1 ]; then NV+=(-DQ4E_F16=1); say "the P100's f16 prompt path (comparison only)"; fi
if [ "$KV_INT8" = 1 ]; then
  NV+=(-DQ4E_KV_INT8=1)
  say "KV_INT8=1: K/V as Q8_0 blocks of 32 (272 bytes a row, own build)"
fi
# The CUDA translation units get a toolchain probe first (scripts/toolchain.sh: the shared probe and compatibility
# header; Q4E_NVFLAGS are optional extra CUDA-side flags):
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     declarations libstdc++'s <mutex>/<condition_variable> use, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
# Host files (gguf_min.cpp, q4e_serve.cpp) always keep the plain NV flags; they need normal GNU declarations.
PROBE_EXTRA=("${NV[@]:1}")
[ -n "${Q4E_NVFLAGS:-}" ] && PROBE_EXTRA+=(${Q4E_NVFLAGS})
probe_log="$B/.q4e_toolchain_probe.log"
if probe_cuda_toolchain_log "$probe_log" "$NVCC" "$HOSTCXX" "$ARCH" "${PROBE_EXTRA[@]}"; then
  NVC=("${NV[@]}")
  [ -n "${Q4E_NVFLAGS:-}" ] && NVC+=(${Q4E_NVFLAGS})
  if [ "$CUDA_COMPAT_MODE" = fallback ]; then
    NVC+=("${CUDA_COMPAT_FLAGS[@]}")
    say "CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h${Q4E_NVFLAGS:+ + Q4E_NVFLAGS} (glibc C23 math vs CUDA headers)"
  else
    say "CUDA toolchain probe: default CUDA flags${Q4E_NVFLAGS:+ + Q4E_NVFLAGS} work"
  fi
else
  if [ -f "$probe_log" ]; then
    die "CUDA toolchain probe failed with default flags and with the glibc compatibility flags (log: $probe_log)"
  else
    die "CUDA toolchain probe failed with default flags and with the glibc compatibility flags (see the output above)"
  fi
fi
# the host files beside the long CUDA compile
"${NV[@]}" -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
NOD2=()   # the DFlash 2 drafter (Q4E_DFLASH2) multiplies in f16: P100 (sm_60) and V100 (sm_70) builds
[ "$ARCH" = sm_60 ] || [ "$ARCH" = sm_70 ] || NOD2=(-DQ4E_NO_D2)
"${NVC[@]}" "${NOD2[@]}" -c -o "$B/q4e_d2.o" "$HERE/src/q4e_d2.cu" &
P3=$!
"${NVC[@]}" ${LEAP_FLAGS:-} -c -o "$B/q4e_leap.o" "$HERE/src/q4e_leap.cu" &
P4=$!
"${NVC[@]}" -c -o "$B/q4e_long.o" "$HERE/src/q4e_long.cu" &
P5=$!
"${NVC[@]}" -c -o "$B/q4e_head.o" "$HERE/src/q4e_head.cu" &
P6=$!
"${NVC[@]}" -c -o "$B/q4e_vit.o" "$HERE/src/q4e_vit.cu" &
P7=$!
"$HOSTCXX" -O3 -std=c++17 -pthread -I "$HERE/third_party" -o "$B/q4e_vis" "$HERE/src/q4e_vis.cpp" &
P8=$!
FIX="$ROOT/engine-mg/tools/sassfix.py"
if [ "$ARCH" = sm_60 ] && [ "${Q4E_SASSFIX:-1}" != 0 ] && [ -f "$FIX" ] && command -v python3 > /dev/null; then
  say "compiling src/q4e.cu, then its registers (12-20 minutes the first time)"
  K="$B/keep"; rm -rf "${K:?}"; mkdir -p "$K"
  # nvcc's own steps with one more behind ptxas
  (cd "$K" && "${NVC[@]}" --keep --keep-dir "$K" --dryrun -c -o "$B/q4e.o" "$HERE/src/q4e.cu" 2>&1 | sed -n 's/^#\$ //p' > steps.sh)
  PERM="$ROOT/engine-mg/tools/sassperm.py"; [ "${Q4E_SASSPERM:-1}" != 0 ] && [ -f "$PERM" ] || PERM=""
  awk -v fix="$FIX" -v names="${Q4E_SASSFIX_KERNELS:-k_gemm3}" -v perm="$PERM" -v pnames="${Q4E_SASSPERM_KERNELS:-k_gemm3}" '
    /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
    { print $0 " || exit 1" }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print "python3 \"" fix "\" \"" c "\" \"" c ".fix\" " names " && " (perm == "" ? "mv \"" c ".fix\" \"" c "\"" : "python3 \"" perm "\" \"" c ".fix\" \"" c "\" " pnames " " pnames) " || exit 1" } }
  ' "$K/steps.sh" > "$K/steps2.sh"
  grep -q sassfix "$K/steps2.sh" || die "no ptxas step found for sassfix (Q4E_SASSFIX=0 builds without it)"
  (cd "$K" && PATH="$(dirname "$NVCC"):$PATH" SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" nice -n 5 bash steps2.sh > "$B/q4e.log" 2>&1) ||
    { tail -5 "$B/q4e.log" >&2; die "src/q4e.cu did not compile ($B/q4e.log; Q4E_SASSFIX=0 builds without the register step)"; }
  say "$(grep '^sassfix' "$B/q4e.log" | awk '{a += $(NF-2); b += $NF; n++} END {print "sassfix: " n " kernels, bank conflicts " a " -> " b}')"
  rm -rf "${K:?}"
else
  say "compiling src/q4e.cu (6-10 minutes)"
  nice -n 5 "${NVC[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
fi
wait "$P1" || die "src/gguf_min.cpp did not compile"
wait "$P2" || die "src/q4e_serve.cpp did not compile"
wait "$P3" || die "src/q4e_d2.cu did not compile"
wait "$P4" || die "src/q4e_leap.cu did not compile"
wait "$P5" || die "src/q4e_long.cu did not compile"
wait "$P6" || die "src/q4e_head.cu did not compile"
wait "$P7" || die "src/q4e_vit.cu did not compile"
wait "$P8" || die "src/q4e_vis.cpp did not compile"
"${NVC[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "$B/q4e_leap.o" "$B/q4e_long.o" "$B/q4e_head.o" "$B/q4e_vit.o" "${LIBS[@]}"
say "done: $B/q4e, $B/q4e_vis"

if [ "${BENCH:-0}" = 1 ]; then
  say "compiling bench/pf_bench.cu (the chunked read against the windows; MAXPOS 40960 for its 36k read)"
  nice -n 5 "${NVC[@]}" -DQ4E_MAXPOS=40960 -o "$B/pf_bench" "$HERE/bench/pf_bench.cu" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "$B/q4e_leap.o" "$B/q4e_long.o" "$B/q4e_head.o" "$B/q4e_vit.o" "${LIBS[@]}"
  say "done: $B/pf_bench"
fi
