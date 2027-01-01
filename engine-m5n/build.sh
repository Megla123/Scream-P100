#!/bin/bash
# build.sh [--p5000] [OUT] : build engine-m5n (Mistral 5 Nano on two P100s, or on two Quadro P5000s with --p5000) with nvcc.
#   bash engine-m5n/build.sh                # sm_60, engine-m5n/m5n (the P100 build, unchanged)
#   ARCH=sm_61 bash engine-m5n/build.sh     # Titan Xp and other GP102 / GP104 cards (README.md, "Other cards")
#   AVX2=1 bash engine-m5n/build.sh         # the processors' experts (M5N_CPU) in AVX2, 0: in AVX-512; unset: what this machine has (the same bits)
#   bash engine-m5n/build.sh --p5000        # sm_61 (M5N_ARCH=61, M5N_P5000=1), engine-m5n/build-p5000/m5n
# The engine knows what it was built for: only an sm_60 build reads prompts in FP16 by default (serve/run_server.sh).
# The m5n kernels already compute in f32 throughout (f16 only for K/V storage, cublasSgemm for the dense prompt GEMMs); the
# P5000 build adds the target arch, the output directory and the explicit -DM5N_P5000=1 guard for its opt-in DP4A path.
# Guarded like q4e's gradi.sh: no build under 30 GiB free RAM, and nvcc stops when MemAvailable falls under 20 GiB.
#
# The sm_60 build runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the FP16
# read's products (the same instructions, other register numbers; read back and compared), so the results keep every bit. A few minutes
# more the first time (the plans are kept in ~/.cache/sassfix). sassperm.py behind it renumbers
# registers over a whole kernel where sassfix.py finds no free ones, and sets reuse flags ptxas left out. M5N_SASSFIX=0, or no python3: plain nvcc. SASSFIX=FILE: the tool's place.
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/m5n}; else OUT=${1:-$D/m5n}; fi
if [ "$P5000" = 1 ]; then ARCH=sm_61; fi
P5000_DEF=; if [ "$P5000" = 1 ]; then P5000_DEF=-DM5N_P5000=1; fi
mkdir -p "$(dirname "$OUT")"
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 30 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
ARCH=${ARCH:-sm_60}
[[ "$ARCH" =~ ^sm_[0-9]+$ ]] || { echo "build: ARCH=$ARCH: sm_60 (the default), sm_61, or sm_35/sm_37"; exit 1; }
NVCC=${NVCC:-${CUDA:+$CUDA/bin/}nvcc}
if [ -z "${CXX:-}" ]; then
  case "$ARCH" in
    sm_35|sm_37) CXX=$(command -v g++-11 || command -v g++-10 || command -v g++ || echo g++-11) ;;
    *) CXX=g++-13 ;;
  esac
fi
PY=${PY:-python3}
FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
if [ "$ARCH" != sm_60 ] || [ "${M5N_SASSFIX:-1}" = 0 ] || [ ! -f "$FIX" ] || ! command -v "$PY" > /dev/null; then FIX=; fi
if [ -z "${AVX2:-}" ]; then AVX2=0; for f in avx512f avx512bw avx512dq avx512vl; do grep -qw "$f" /proc/cpuinfo || AVX2=1; done; fi
CPU_DEF=; if [ "$AVX2" = 1 ]; then CPU_DEF=-DM5N_AVX2; fi
KEPLER_FLAGS=(); case "$ARCH" in sm_35|sm_37) KEPLER_FLAGS=(-Wno-deprecated-gpu-targets) ;; esac
W=$(mktemp -d "${TMPDIR:-/tmp}/m5nbuild.XXXXXX"); trap 'rm -rf "$W"' EXIT
NV=("$NVCC" -O3 -std=c++17 -arch="$ARCH" -DM5N_ARCH="${ARCH#sm_}" $P5000_DEF "${KEPLER_FLAGS[@]}" -ccbin "$CXX" -diag-suppress 177 -lineinfo ${M5N_NVFLAGS:-})
# The CUDA translation unit gets a toolchain probe first (scripts/toolchain.sh: the shared probe and compatibility
# header; M5N_NVFLAGS are optional extra CUDA-side flags):
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     and CPU-affinity declarations this engine uses, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
# Host files (gguf_min.cpp, q4e_serve.cpp) always keep the plain NV flags; they need normal GNU declarations.
. "$D/../scripts/toolchain.sh"
if probe_cuda_toolchain "${NV[0]}" "$CXX" "$ARCH" "${NV[@]:1}"; then
  NVC=("${NV[@]}")
  if [ "$CUDA_COMPAT_MODE" = fallback ]; then
    NVC+=("${CUDA_COMPAT_FLAGS[@]}")
    echo "build: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h${M5N_NVFLAGS:+ + M5N_NVFLAGS} (glibc C23 math vs CUDA headers)"
  else
    echo "build: CUDA toolchain probe: default CUDA flags${M5N_NVFLAGS:+ + M5N_NVFLAGS} work"
  fi
else
  echo "build: CUDA toolchain probe failed with default flags and with the glibc compatibility flags" >&2
  exit 1
fi
steps() {
  set -e
  if [ -z "$FIX" ]; then
    "${NVC[@]}" -c -o "$W/m5n.o" "$D/src/m5n.cu"
  else   # nvcc's own steps with one more behind ptxas
    mkdir -p "$W/k"; cd "$W/k"
    "${NVC[@]}" --keep --keep-dir "$W/k" --dryrun -c -o "$W/m5n.o" "$D/src/m5n.cu" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
    awk -v py="$PY" -v fix="$FIX" -v perm="$(dirname "$FIX")/sassperm.py" -v pnames="${M5N_SASSPERM_KERNELS:-k_hg3,k_moe_up64,k_moe_half2}" -v rnames="${M5N_REUSE_KERNELS:-k_hg3,k_moe_up64,k_moe_half2,k_moe_dns}" -v names="${M5N_SASSFIX_KERNELS:-k_hgc,k_hg3,k_moe_up64,k_moe_half2,k_hgs,k_up_few,k_dn_few}" '
      /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
      { print $0 " || exit 1" }
      /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print py " \"" fix "\" \"" c "\" \"" c ".fix\" " names " && " py " \"" perm "\" \"" c ".fix\" \"" c "\" " pnames " \"" rnames "\" || exit 1" } }
    ' "$W/steps.sh" > "$W/steps2.sh"
    grep -q "$FIX" "$W/steps2.sh" || { echo "error: no ptxas step found for sassfix (M5N_SASSFIX=0 builds without it)"; exit 1; }
    SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash "$W/steps2.sh"
  fi
  "${NV[@]}" -c -o "$W/gguf_min.o" "$D/src/gguf_min.cpp"
  "${NV[@]}" -c -o "$W/q4e_serve.o" "$D/src/q4e_serve.cpp"
  "$CXX" -O3 -std=c++17 -Wall $CPU_DEF -c -o "$W/m5n_cpu.o" "$D/src/m5n_cpu.cpp"   # (M5N_CPU: the file asks for AVX-512 or AVX2 itself, and the engine looks at the processor before it uses it)
  "$NVCC" -arch="$ARCH" "${KEPLER_FLAGS[@]}" -ccbin "$CXX" -o "$OUT.new" "$W/m5n.o" "$W/gguf_min.o" "$W/q4e_serve.o" "$W/m5n_cpu.o" -lcublas
}
rm -f "$OUT.new"
(renice -n 5 $BASHPID > /dev/null; steps > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 20 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 2
done
wait $P || echo "build: failed, see $OUT.log"
grep -iE "error|warning|CHECK" "$OUT.log" | head -30
grep "^sassfix.*HFMA2" "$OUT.log" | awk '{a += $(NF-2); b += $NF; n++} END {if (n) print "sassfix: " n " kernels, bank conflicts " a " -> " b}'
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT ($ARCH)"
