# toolchain.sh: sourced by build.sh, setup.sh and the other CUDA build scripts (build.sh and setup.sh define say and die). pick_toolchain sets NVCC, CUDA_VER and
# HOSTCXX from the environment (CUDA=<toolkit root>, HOSTCXX=<compiler>) and stops with a plain message when the toolkit is
# not CUDA 12.x (CUDA 13 dropped sm_60; 11.8 only for the ARCH=sm_35 / ARCH=sm_37 Kepler builds) or the host compiler is
# newer than that toolkit accepts.
pick_toolchain() {
  if [ -n "${CUDA:-}" ]; then
    NVCC=$CUDA/bin/nvcc
    export PATH=$CUDA/bin:$PATH
  else
    NVCC=$(command -v nvcc || true)
  fi
  [ -n "$NVCC" ] && [ -x "$NVCC" ] || die "no nvcc (install CUDA 12.x, or set CUDA=<toolkit root>)"
  CUDA_VER=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
  case "$CUDA_VER" in
    12.*) ;;
    11.8)
      # Kepler port: 11.8 is the last toolkit that compiles Kepler; accepted only for ARCH=sm_35 or ARCH=sm_37.
      case "${ARCH:-}" in
        sm_35|sm_37) ;;
        *) die "CUDA $CUDA_VER: a 12.x toolkit is needed (CUDA 13 has no sm_60); 11.8 is accepted only for the Kepler builds (ARCH=sm_35 or ARCH=sm_37)" ;;
      esac
      ;;
    *) die "CUDA $CUDA_VER: a 12.x toolkit is needed (CUDA 13 has no sm_60); ours is 12.4.131" ;;
  esac
  # nvcc refuses a newer gcc than its release supports: 11.x up to gcc 11; 12.0-12.3 up to gcc 12, 12.4-12.7 up to 13, 12.8 and later up to 14
  local gcc_major cuda_minor gcc_max id c
  if [ "${CUDA_VER#11.}" != "$CUDA_VER" ]; then
    gcc_max=11
  else
    cuda_minor=${CUDA_VER#12.}
    gcc_max=12
    [ "$cuda_minor" -ge 4 ] && gcc_max=13
    [ "$cuda_minor" -ge 8 ] && gcc_max=14
  fi
  if [ -z "${HOSTCXX:-}" ]; then
    for c in g++-$gcc_max g++-$((gcc_max - 1)) g++-$((gcc_max - 2)) g++; do
      HOSTCXX=$(command -v "$c" || true)
      [ -n "$HOSTCXX" ] && break
    done
  fi
  [ -n "$HOSTCXX" ] && [ -x "$(command -v "$HOSTCXX")" ] || die "no host C++ compiler CUDA $CUDA_VER accepts (gcc $gcc_max at most; install g++-$gcc_max, or set HOSTCXX)"
  HOSTCXX=$(command -v "$HOSTCXX")
  gcc_major=$("$HOSTCXX" -dumpversion | cut -d. -f1)
  id=$("$HOSTCXX" --version 2>/dev/null || true)
  if [[ "$id" != *clang* ]] && [ "$gcc_major" -gt "$gcc_max" ]; then
    die "$HOSTCXX is gcc $gcc_major, CUDA $CUDA_VER takes gcc $gcc_max at most: install g++-$gcc_max and set HOSTCXX=g++-$gcc_max"
  fi
  command -v cmake >/dev/null || die "no cmake (3.22 or newer)"
  command -v git >/dev/null || die "no git"
}

# probe_cuda_toolchain NVCC HOSTCXX ARCH [extra nvcc flag arguments]: compiles
# scripts/cuda_toolchain_probe.cu first with the given flags (the caller's defaults). Only if that fails
# (glibc 2.41 + CUDA 12.8's cospi/sinpi clash, #110) does it retry with -U_GNU_SOURCE -D_DEFAULT_SOURCE
# -D_POSIX_C_SOURCE=200809L and scripts/glibc_cuda_compat.h. Sets CUDA_COMPAT_FLAGS to the extra nvcc
# flags (empty on unaffected toolchains), CUDA_COMPAT_CMAKE_FLAGS to the same flags as one string for
# -DCMAKE_CUDA_FLAGS=, and CUDA_COMPAT_MODE to default or fallback. Returns 1, after printing the probe
# log or the setup error, when both fail. probe_cuda_toolchain_log LOGPATH NVCC HOSTCXX ARCH [flags] is
# the same, and copies a failed probe log to LOGPATH (removing an old file there at the start); the log
# path is an argument, never an environment variable. probe_cuda_toolchain_cmake NVCC HOSTCXX ARCH
# [flags] is for CMake callers: it also refuses a fallback whose header path cannot be carried in
# CMAKE_CUDA_FLAGS (a newline, carriage return or '$': CMake's compiler test and Make disagree on it).
# Callers print their own build: prefix and die on 1. Callers pass their extra nvcc flags (the engine
# scripts' fixed flags, or the words of the CMake callers' ${CUDAFLAGS}, split with probe_split_flags)
# after ARCH, so the fallback flags are appended after them exactly as they are in the real compile
# command.
#
# CUDA_COMPAT_CMAKE_FLAGS: the header path is double-quoted when it has characters outside
# [A-Za-z0-9_./+:=@%,-] (so Make and the shell keep (), ;, &, globs, quotes and spaces literal); inside
# the quotes backslash, double quote and backtick are escaped (a '$' path is refused by
# probe_cuda_toolchain_cmake).
_probe_toolchain_restore_signals() {   # OLD_INT OLD_TERM OLD_HUP (trap -p output, or empty)
  if [ -n "$1" ]; then eval "$1"; else trap - INT; fi
  if [ -n "$2" ]; then eval "$2"; else trap - TERM; fi
  if [ -n "$3" ]; then eval "$3"; else trap - HUP; fi
}
probe_cuda_toolchain() { _probe_cuda_toolchain_run "" 0 "$@"; }
probe_cuda_toolchain_cmake() { _probe_cuda_toolchain_run "" 1 "$@"; }
probe_cuda_toolchain_log() { local logpath=$1; shift; _probe_cuda_toolchain_run "$logpath" 0 "$@"; }
_probe_cuda_toolchain_run() {   # LOGPATH NEED_CMAKE NVCC HOSTCXX ARCH [extra nvcc flags...]
  local logpath=$1 need_cmake=$2 nvcc=$3 hostcxx=$4 arch=$5; shift 5
  local dir scripts_dir src obj log
  scripts_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  if [ -n "$logpath" ]; then rm -f -- "$logpath" 2>/dev/null || true; fi
  dir=$(mktemp -d "${TMPDIR:-/tmp}/cuda-toolchain-probe.XXXXXX") || {
    echo "CUDA toolchain probe: cannot create a temporary directory under ${TMPDIR:-/tmp}" >&2
    return 1
  }
  local old_int old_term old_hup
  old_int=$(trap -p INT); old_term=$(trap -p TERM); old_hup=$(trap -p HUP)
  trap 'rm -rf "$dir"; _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"; exit 130' INT
  trap 'rm -rf "$dir"; _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"; exit 143' TERM
  trap 'rm -rf "$dir"; _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"; exit 129' HUP
  src=$dir/probe.cu
  obj=$dir/probe.o
  log=$dir/probe.log
  cp "$scripts_dir/cuda_toolchain_probe.cu" "$src" || {
    echo "CUDA toolchain probe: cannot read $scripts_dir/cuda_toolchain_probe.cu (is it in the checkout?)" >&2
    rm -rf "$dir"
    _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"
    return 1
  }
  local base=("$nvcc" -O3 -std=c++17 -arch="$arch" -ccbin "$hostcxx" "$@")
  if "${base[@]}" -c -o "$obj" "$src" > "$log" 2>&1; then
    CUDA_COMPAT_FLAGS=()
    CUDA_COMPAT_CMAKE_FLAGS=
    CUDA_COMPAT_MODE=default
    rm -rf "$dir"
    _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"
    return 0
  fi
  printf '\n--- retrying with the glibc/CUDA compatibility flags ---\n' >> "$log"
  local header=$scripts_dir/glibc_cuda_compat.h
  local base_flags=(-U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L)
  local fallback=("${base_flags[@]}" -include "$header")
  if "${base[@]}" "${fallback[@]}" -c -o "$obj" "$src" >> "$log" 2>&1; then
    CUDA_COMPAT_FLAGS=("${fallback[@]}")
    if [ "$need_cmake" = 1 ]; then
      case $header in
        *$'\n'*|*$'\r'*|*'$'*)
          echo "CUDA toolchain probe: cannot pass the compatibility header path in CMAKE_CUDA_FLAGS (it contains a newline, carriage return or '\$'): $header" >&2
          echo "CUDA toolchain probe: move the checkout to a path without those characters" >&2
          rm -rf "$dir"
          _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"
          return 1
          ;;
      esac
    fi
    local quoted=$header
    if [[ $quoted == *[!A-Za-z0-9_./+:=@%,-]* ]]; then
      quoted=${quoted//\\/\\\\}
      quoted=${quoted//\"/\\\"}
      quoted=${quoted//\`/\\\`}
      quoted="\"$quoted\""
    fi
    CUDA_COMPAT_CMAKE_FLAGS="${base_flags[*]} -include $quoted"
    CUDA_COMPAT_MODE=fallback
    rm -rf "$dir"
    _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"
    return 0
  fi
  if [ -n "$logpath" ]; then cp -- "$log" "$logpath" 2>/dev/null || true; fi
  cat "$log" >&2
  rm -rf "$dir"
  _probe_toolchain_restore_signals "$old_int" "$old_term" "$old_hup"
  return 1
}

# probe_split_flags STRING: splits a flag string (the CMake callers' ${CUDAFLAGS}) into the array
# PROBE_FLAGS with POSIX shell word rules: whitespace (space, tab, newline) separates words; single
# quotes are literal; double quotes keep everything literal except \ before $ ` " \ (those lose the
# backslash) and backslash-newline (removed); outside quotes a backslash escapes the next character and
# backslash-newline is removed. Nothing is expanded or executed (unlike CMake's Make+shell handling of
# CMAKE_CUDA_FLAGS). Returns 1, with a message on stderr, on an unterminated quote.
probe_split_flags() {
  local LC_ALL=C
  local s=$1 cur= have= q= c nx i n=${#1} out=()
  for ((i = 0; i < n; i++)); do
    c=${s:i:1}
    if [ -n "$q" ]; then
      if [ "$c" = "$q" ]; then
        q=; have=1
      elif [ "$q" = '"' ] && [ "$c" = '\' ] && [ $((i + 1)) -lt $n ]; then
        nx=${s:i+1:1}
        case $nx in
          '$'|'`'|'"'|'\') i=$((i + 1)); cur+=$nx; have=1 ;;
          $'\n') i=$((i + 1)) ;;
          *) cur+=$c; have=1 ;;
        esac
      else
        cur+=$c; have=1
      fi
    else
      case $c in
        ' '|$'\t'|$'\n')
          if [ -n "$have" ]; then out+=("$cur"); cur=; have=; fi ;;
        '"'|"'") q=$c; have=1 ;;
        '\')
          if [ $((i + 1)) -lt $n ]; then
            nx=${s:i+1:1}
            if [ "$nx" = $'\n' ]; then i=$((i + 1)); else i=$((i + 1)); cur+=$nx; have=1; fi
          else
            cur+=$c; have=1
          fi ;;
        *) cur+=$c; have=1 ;;
      esac
    fi
  done
  if [ -n "$q" ]; then
    echo "CUDAFLAGS: unterminated $q quote in: $s" >&2
    PROBE_FLAGS=()
    return 1
  fi
  if [ -n "$have" ]; then out+=("$cur"); fi
  PROBE_FLAGS=("${out[@]}")
  return 0
}
