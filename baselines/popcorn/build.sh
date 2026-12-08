#!/usr/bin/env bash
# Build the Popcorn baseline (HicrestLaboratory/Popcorn at a pinned commit) and
# our driver for it, .popcorn/bin/popcorn_bench. Everything goes into .popcorn/
# (gitignored, not synced by scripts/gpu7.sh); `rm -rf .popcorn` undoes it.
#
#   baselines/popcorn/build.sh                 # needs a CUDA 12.9 or 12.2 toolkit
#   baselines/popcorn/build.sh --fetch-cuda    # download CUDA 12.9.1 into .popcorn/
#   scripts/gpu7.sh baselines/popcorn/build.sh --fetch-cuda
#
# Popcorn must NOT be built with CUDA 12.4 (gpu7's system toolkit): its authors
# report that the cuSPARSE SpMV fails with an illegal memory access from the
# second iteration on. See baselines/popcorn/README.md for every requirement.
#
# Environment:
#   POPCORN_CUDA   toolkit to use (default: first of .popcorn/cuda-12.9,
#                  /usr/local/cuda-12.9, /usr/local/cuda-12.2)
#   POPCORN_ARCH   CUDA architecture (default: from nvidia-smi, else 86 = A6000)
#   POPCORN_CXX    host compiler, GCC <= 14 (default: newest g++-14..11, g++)
#   JOBS           parallel compile jobs (default 8)
# Options:
#   --fetch-cuda   download CUDA 12.9.1 (about 3 GB of archives) if none found
#   --no-smoke     skip the final test run (it needs a GPU)
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD

POPCORN_URL=https://github.com/HicrestLaboratory/Popcorn.git
POPCORN_COMMIT=78dc203c3c67935187f939257bf710aba8420b05   # main, 2026-10-02
SHORT=${POPCORN_COMMIT:0:7}
WORK=$ROOT/.popcorn
CUDA_VERSION=12.9.1
CUDA_PKGS="cuda_nvcc cuda_cudart cuda_cccl cuda_nvtx cuda_nvrtc cuda_profiler_api
           libcublas libcusparse libcusolver libcurand libnvjitlink"

FETCH=0 SMOKE=1
for arg in "$@"; do
  case $arg in
    --fetch-cuda) FETCH=1 ;;
    --no-smoke) SMOKE=0 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $arg (see --help)" >&2; exit 1 ;;
  esac
done

die() { echo "build.sh: $*" >&2; exit 1; }
# A newer cmake from `pip install --user cmake` wins over an old system one.
if [ -x "$HOME/.local/bin/cmake" ]; then PATH=$HOME/.local/bin:$PATH; fi
vge() { python3 -c 'import sys; v=lambda s: tuple(int(x) for x in s.split(".")[:2]); sys.exit(v(sys.argv[1]) < v(sys.argv[2]))' "$1" "$2"; }
for tool in curl tar git python3 cmake; do
  command -v "$tool" >/dev/null || die "$tool not found"
done
CMAKE_V=$(cmake --version | sed -n '1s/[^0-9]*\([0-9.]*\).*/\1/p')
vge "$CMAKE_V" 3.24 || die "cmake $CMAKE_V is too old; Popcorn needs >= 3.24 (pip install --user cmake)"
mkdir -p "$WORK"

# --- CUDA toolkit ------------------------------------------------------------
fetch_cuda() {
  local dest=$1 base=https://developer.download.nvidia.com/compute/cuda/redist
  local dl=$dest/.download manifest=redistrib_$CUDA_VERSION.json rel sha file
  mkdir -p "$dl"
  curl -fsSL "$base/$manifest" -o "$dl/$manifest"
  for pkg in $CUDA_PKGS; do
    read -r rel sha < <(python3 -c 'import json, sys
e = json.load(open(sys.argv[1]))[sys.argv[2]]["linux-x86_64"]
print(e["relative_path"], e["sha256"])' "$dl/$manifest" "$pkg")
    file=$dl/$(basename "$rel")
    if [ ! -f "$file" ]; then
      echo "downloading $pkg"
      curl -fL --progress-bar "$base/$rel" -o "$file.part" && mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c --quiet || die "checksum mismatch: $file"
    tar -xJf "$file" -C "$dest" --strip-components=1
  done
  ln -sfn lib "$dest/lib64"  # nvcc.profile looks for lib64/; the archives ship lib/
  rm -rf "$dl"
}

CUDA=${POPCORN_CUDA:-}
if [ -z "$CUDA" ]; then
  for c in "$WORK/cuda-12.9" /usr/local/cuda-12.9 /usr/local/cuda-12.2; do
    if [ -x "$c/bin/nvcc" ]; then CUDA=$c; break; fi
  done
fi
if [ -z "$CUDA" ]; then
  [ "$FETCH" = 1 ] || die "no CUDA 12.9/12.2 toolkit found; rerun with --fetch-cuda or set POPCORN_CUDA"
  CUDA=$WORK/cuda-12.9
  fetch_cuda "$CUDA"
fi
[ -x "$CUDA/bin/nvcc" ] || die "$CUDA/bin/nvcc not found"
CUDA_V=$("$CUDA/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')
case $CUDA_V in
  12.4) [ "${POPCORN_ALLOW_CUDA124:-0}" = 1 ] ||
          die "CUDA 12.4 is known to break Popcorn (cuSPARSE SpMV illegal memory access); use 12.9: --fetch-cuda" ;;
  12.2|12.9) ;;
  *) echo "warning: CUDA $CUDA_V is untested by Popcorn's authors (tested: 12.2, 12.9)" >&2 ;;
esac
for h in cublas_v2.h cusparse.h cusolverDn.h curand.h; do
  [ -f "$CUDA/include/$h" ] || die "$CUDA lacks $h (Popcorn needs cuBLAS, cuSPARSE, cuSOLVER, cuRAND)"
done

# glibc >= 2.41 declares rsqrt/sinpi/cospi noexcept, which CUDA 12.x headers
# contradict. Patch our own copy only; never a system toolkit.
GLIBC_V=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
MF=$CUDA/include/crt/math_functions.h
if vge "$GLIBC_V" 2.41 && ! grep -q 'rsqrt(double x) noexcept' "$MF"; then
  case $CUDA in
    "$WORK"/*)
      sed -i.orig -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(rsqrtf?|sinpif?|cospif?)\((double|float) x\));/\1 noexcept (true);/' "$MF"
      [ "$(grep -c -E '(rsqrtf?|sinpif?|cospif?)\((double|float) x\) noexcept \(true\);' "$MF")" = 6 ] ||
        die "patching $MF for glibc $GLIBC_V failed" ;;
    *) die "glibc $GLIBC_V needs a patched $MF; use --fetch-cuda for a private copy" ;;
  esac
fi

# --- host compiler and architecture -----------------------------------------
CXX=${POPCORN_CXX:-}
if [ -z "$CXX" ]; then
  for c in g++-14 g++-13 g++-12 g++-11 g++; do
    if command -v "$c" >/dev/null && [ "$("$c" -dumpversion | cut -d. -f1)" -le 14 ]; then
      CXX=$(command -v "$c"); break
    fi
  done
fi
[ -n "$CXX" ] || die "no g++ <= 14 found (CUDA 12.9 supports GCC up to 14); set POPCORN_CXX"
ARCH=${POPCORN_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ' || true)}
ARCH=${ARCH:-86}

# --- Popcorn source at the pinned commit -------------------------------------
SRC=$WORK/src-$SHORT
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$POPCORN_COMMIT" ]; then
  rm -rf "$SRC"
  git init -q "$SRC"
  git -C "$SRC" fetch -q --depth 1 "$POPCORN_URL" "$POPCORN_COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
fi

# --- build -------------------------------------------------------------------
BUILD=$WORK/build-$SHORT
echo "Popcorn $SHORT | CUDA $CUDA_V ($CUDA) | $("$CXX" -dumpfullversion -dumpversion | head -1) $CXX | sm_$ARCH"
# Configuring downloads the RAFT 24.08, RMM, CCCL and CUTLASS headers (CPM,
# from GitHub), so it runs only for a new build directory or new settings.
# Libraries: lib/ in the --fetch-cuda copy, lib64/ in a system install
# (/usr/local/cuda-12.9 on gpu7 has no lib/).
CUDA_LIB=$CUDA/lib64
[ -e "$CUDA_LIB/libcudart.so" ] || CUDA_LIB=$CUDA/lib
CONFIG=(-DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA"
  -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX"
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_RPATH="$CUDA_LIB")
if [ ! -f "$BUILD/CMakeCache.txt" ] || [ "$(cat "$BUILD/.configured" 2>/dev/null)" != "${CONFIG[*]}" ]; then
  cmake -S "$SRC" -B "$BUILD" "${CONFIG[@]}" > "$WORK/configure.log" 2>&1 ||
    { tail -30 "$WORK/configure.log"; die "configure failed (full log: $WORK/configure.log)"; }
  echo "${CONFIG[*]}" > "$BUILD/.configured"
fi
cmake --build "$BUILD" --target popcorn -j"${JOBS:-8}" > "$WORK/build.log" 2>&1 ||
  { grep -m 10 -E 'error' "$WORK/build.log" || tail -30 "$WORK/build.log"; die "build failed (full log: $WORK/build.log)"; }

# The driver; the rpath lets it run without LD_LIBRARY_PATH.
mkdir -p "$WORK/bin"
"$CXX" -O2 -std=c++17 -DPOPCORN_COMMIT="\"$SHORT\"" \
  -I "$SRC/src" -I "$ROOT/src" -I "$CUDA/include" \
  baselines/popcorn/popcorn_bench.cpp src/data.cpp \
  -L"$BUILD/src" -lpopcorn -L"$CUDA_LIB" -lcudart -pthread \
  -Wl,--disable-new-dtags,-rpath,"$BUILD/src:$CUDA_LIB" -o "$WORK/bin/popcorn_bench"
echo "built $WORK/bin/popcorn_bench"

# --- smoke test: Popcorn must reproduce kkm's objective -----------------------
if [ "$SMOKE" = 0 ] || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "smoke test skipped"
  exit 0
fi
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
ARGS="--synthetic 5000 50 --k 10 --budget-gb 4"
for s in popcorn popcorn_flash; do
  # LD_LIBRARY_PATH would override the RUNPATH (README, caveat 0)
  env -u LD_LIBRARY_PATH "$WORK/bin/popcorn_bench" $ARGS --strategy $s --json "$T/$s.json" > "$T/$s.log" 2>&1 ||
    { cat "$T/$s.log"; die "smoke test: $s failed"; }
done
if [ -x bin/kkm ]; then
  bin/kkm $ARGS --strategy inmem --json "$T/kkm.json" > /dev/null
  python3 - "$T" <<'EOF'
import json, sys
t = sys.argv[1]
ref = json.load(open(f"{t}/kkm.json"))["objective"][-1]
for s, tol in (("popcorn", 1e-5), ("popcorn_flash", None)):
    rep = json.load(open(f"{t}/{s}.json"))
    rel = abs(rep["objective"][-1] - ref) / abs(ref)
    print(f"smoke {s:14s} {rep['precision']}: objective rel diff vs kkm {rel:.2e}, "
          f"{rep['iter_ms_mean']:.3f} ms/iter, peak {rep['device_peak'] / 2**20:.0f} MiB")
    if tol is not None and rel > tol:
        sys.exit(f"smoke test: {s} disagrees with kkm ({rel:.2e} > {tol:g})")
EOF
else
  echo "smoke test ran Popcorn only (no bin/kkm to compare with; run make first)"
fi
