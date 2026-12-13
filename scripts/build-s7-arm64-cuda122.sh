#!/usr/bin/env bash
# build-s7-arm64-cuda122.sh - S7 NInfer-all (2026-12-13.2 + S1-S6 Orin sm_87 kernels,
# MoE decode_down T>=tokens fix, Ubuntu 20.04 zstd PkgConfig fallback, and CUDA 12.2 compat)
# for NVIDIA Orin, sm_87, CUDA 12.2 runtime on a CUDA 12.1 Tegra driver, glibc 2.31.
#
# Run as root inside nvidia/cuda:12.2.2-devel-ubuntu20.04 on a NATIVE aarch64 host (no QEMU):
#
#   docker run --rm -it \
#       -v "$PWD:/io" \
#       -v "$PWD/work:/work" \
#       nvidia/cuda:12.2.2-devel-ubuntu20.04 \
#       bash /io/scripts/build-s7-arm64-cuda122.sh
#
# Outputs:
#   - $IO_DIR/out/ninfer-orin-sm87-cuda122/ (bin/ + lib/)
#   - $IO_DIR/out/ninfer-multicall.s7
#   - $IO_DIR/out/ninfer-orin-sm87-cuda122-s7.tar.gz (+ .sha256)
set -euo pipefail

log()  { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -z "${IO_DIR:-}" ]]; then
    if [[ -f "$SCRIPT_DIR/BASE_COMMIT.txt" ]]; then
        IO_DIR="$SCRIPT_DIR"
    elif [[ -f "$REPO_ROOT/BASE_COMMIT.txt" ]]; then
        IO_DIR="$REPO_ROOT"
    else
        IO_DIR="$SCRIPT_DIR"
    fi
fi
PATCH="${PATCH:-$IO_DIR/patches/s7-orin-sm87.patch}"
BASE_FILE="${BASE_FILE:-$IO_DIR/BASE_COMMIT.txt}"
WORK_DIR="${WORK_DIR:-/work}"
MEDIA_DIR="${MEDIA_DIR:-$WORK_DIR/media-sources}"
HOST_GCC="${HOST_GCC:-12}"
NINFER_BUILD_TESTS="${NINFER_BUILD_TESTS:-0}"
SKIP_APT="${SKIP_APT:-0}"
MOE_UP_MIN_BLOCKS="${MOE_UP_MIN_BLOCKS:-6}"
MOE_DOWN_MIN_BLOCKS="${MOE_DOWN_MIN_BLOCKS:-5}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
NVCC="$CUDA_HOME/bin/nvcc"

OUT_ROOT="$IO_DIR/out"
OUT_NAME="ninfer-orin-sm87-cuda122"
OUT_DIR="$OUT_ROOT/$OUT_NAME"
ARCHIVE_NAME="${OUT_NAME}-s7.tar.gz"
SRC="$WORK_DIR/ninfer-all-s7"
BUILD="$WORK_DIR/build-sm87-s7"

# ------------------------------------------------------------------------------------------------
log "0. Preconditions (S7 Orin sm_87 + CUDA 12.2)"
[[ "$(uname -m)" == "aarch64" ]] || die "native aarch64 required (got $(uname -m)); do not cross-build or emulate"
[[ -f "$PATCH" ]] || die "missing $PATCH"
[[ -f "$BASE_FILE" ]] || die "missing $BASE_FILE"
[[ -x "$NVCC" ]] || die "missing $NVCC: use nvidia/cuda:12.2.2-devel-ubuntu20.04"
"$NVCC" --version | grep -q "release 12.2" || die "nvcc is not CUDA 12.2: $("$NVCC" --version | tail -1)"
. /etc/os-release
[[ "${VERSION_ID:-}" == "20.04" ]] || warn "expected Ubuntu 20.04 (glibc 2.31), got ${PRETTY_NAME:-unknown}"
ldd --version | head -1
BASE_URL="$(sed -n 's/^repo_url=//p' "$BASE_FILE")"
BASE_SHA="$(sed -n 's/^commit=//p' "$BASE_FILE")"
[[ -n "$BASE_URL" && ${#BASE_SHA} -eq 40 ]] || die "BASE_COMMIT.txt must carry repo_url= and a 40-hex commit="
if [[ -z "${JOBS:-}" ]]; then
    mem_gib=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
    JOBS=$(( mem_gib / 3 )); (( JOBS < 1 )) && JOBS=1
    (( JOBS > $(nproc) )) && JOBS=$(nproc)
fi
echo "base: $BASE_URL @ $BASE_SHA   jobs: $JOBS   host gcc: $HOST_GCC"
echo "io: $IO_DIR   patch: $PATCH   out: $OUT_DIR"
echo "patch-06 knobs: NINFER_MOE_UP_NARROW_MIN_BLOCKS=$MOE_UP_MIN_BLOCKS NINFER_MOE_DOWN_NARROW_MIN_BLOCKS=$MOE_DOWN_MIN_BLOCKS"

# ------------------------------------------------------------------------------------------------
if [[ "$SKIP_APT" != "1" ]]; then
    log "1. Toolchain (g++-$HOST_GCC from ubuntu-toolchain-r/test, CMake >= 3.28, meson, ninja)"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends ca-certificates gnupg software-properties-common \
        git ninja-build pkg-config zlib1g-dev libzstd-dev make python3-pip xz-utils bzip2 file binutils \
        patchelf curl >/dev/null
    add-apt-repository -y ppa:ubuntu-toolchain-r/test >/dev/null
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "gcc-$HOST_GCC" "g++-$HOST_GCC" >/dev/null
    python3 -m pip install -q --upgrade pip
    python3 -m pip install -q 'cmake>=3.28,<4' 'meson>=1.0'
    hash -r
elif ! dpkg -s libzstd-dev >/dev/null 2>&1; then
    log "1b. Installing missing libzstd-dev (required by upstream #652)"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends libzstd-dev >/dev/null
fi
CC="$(command -v "gcc-$HOST_GCC")"  || die "gcc-$HOST_GCC not found"
CXX="$(command -v "g++-$HOST_GCC")" || die "g++-$HOST_GCC not found"
"$CXX" --version | head -1
cmake --version | head -1
cmake_ver="$(cmake --version | head -1 | awk '{print $3}')"
[[ "$(printf '%s\n3.28\n' "$cmake_ver" | sort -V | head -1)" == "3.28" ]] || die "CMake >= 3.28 required"

# ------------------------------------------------------------------------------------------------
log "2. Pinned upstream + S7 unified patch"
mkdir -p "$WORK_DIR" "$OUT_ROOT"
if [[ ! -d "$SRC/.git" ]]; then
    if [[ -d "$IO_DIR/ninfer-all/.git" ]]; then
        log "   cloning from local mirror $IO_DIR/ninfer-all"
        git clone --no-hardlinks "$IO_DIR/ninfer-all" "$SRC"
    else
        git clone --filter=blob:none "$BASE_URL" "$SRC"
    fi
fi
git -C "$SRC" fetch -q origin "$BASE_SHA" 2>/dev/null || true
git -C "$SRC" checkout -q --force "$BASE_SHA"
git -C "$SRC" clean -fdq
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$BASE_SHA" ]] || die "checkout did not reach $BASE_SHA"
git -C "$SRC" apply --check "$PATCH" || die "S7 patch does not apply cleanly to $BASE_SHA"
git -C "$SRC" apply "$PATCH"
git -C "$SRC" -c user.name=port -c user.email=port@localhost commit -qam "S7 Orin sm_87 + CUDA 12.2 + MoE decode_down T>=tokens fix" \
    --no-verify
git -C "$SRC" --no-pager log --oneline -2

# ------------------------------------------------------------------------------------------------
log "3. Pinned media sources (SHA-256 checked by CMake)"
bash "$SRC/scripts/fetch-media-sources.sh" "$MEDIA_DIR"

# ------------------------------------------------------------------------------------------------
log "4. Configure: CMAKE_CUDA_ARCHITECTURES=87 (sm_87 SASS only, no PTX), CUDA 12.2, g++-$HOST_GCC"
LINK_FLAGS="-static-libstdc++ -static-libgcc -Wl,--enable-new-dtags"
CUDA_ORIN_FLAGS="-DNINFER_MOE_UP_NARROW_MIN_BLOCKS=${MOE_UP_MIN_BLOCKS} -DNINFER_MOE_DOWN_NARROW_MIN_BLOCKS=${MOE_DOWN_MIN_BLOCKS}"
cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DNINFER_CUDA_PTX=OFF \
    -DCMAKE_CUDA_FLAGS="$CUDA_ORIN_FLAGS" \
    -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
    -DNINFER_MEDIA_SOURCES_DIR="$MEDIA_DIR" \
    -DNINFER_BUILD_APPS=ON -DNINFER_MULTICALL=ON \
    -DBUILD_TESTING="$([[ "$NINFER_BUILD_TESTS" == 1 ]] && echo ON || echo OFF)" \
    -DCMAKE_EXE_LINKER_FLAGS="$LINK_FLAGS" -DCMAKE_SHARED_LINKER_FLAGS="$LINK_FLAGS" \
    -DCMAKE_SKIP_BUILD_RPATH=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib' -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF
grep -q 'code=\[sm_87\]' "$BUILD/compile_commands.json" || die "nvcc is not generating sm_87 SASS"
if grep -q 'compute_87,code=\[compute_87\|code=compute_' "$BUILD/compile_commands.json"; then
    die "a compile command embeds PTX; the CUDA 12.1 driver cannot JIT CUDA 12.2 PTX"
fi
grep -q "NINFER_MOE_UP_NARROW_MIN_BLOCKS=${MOE_UP_MIN_BLOCKS}" "$BUILD/compile_commands.json" || \
    die "patch 06 UP occupancy macro missing from compile_commands.json"
grep -q "NINFER_MOE_DOWN_NARROW_MIN_BLOCKS=${MOE_DOWN_MIN_BLOCKS}" "$BUILD/compile_commands.json" || \
    die "patch 06 DOWN occupancy macro missing from compile_commands.json"

# ------------------------------------------------------------------------------------------------
log "5. Build (ninfer-multicall: ninfer, ninfer-serve, ninfer-calibrate, ninfer-perplexity, ninfer-ngram-profile)"
targets=(ninfer-multicall)
[[ "$NINFER_BUILD_TESTS" == 1 ]] && targets=(all)
time cmake --build "$BUILD" -j "$JOBS" --target "${targets[@]}"

# ------------------------------------------------------------------------------------------------
log "6. Stage $OUT_DIR"
rm -rf "$OUT_DIR"; mkdir -p "$OUT_DIR/bin" "$OUT_DIR/lib"
MULTI="$(find "$BUILD/apps" -maxdepth 2 -type f -name ninfer-multicall | head -1)"
[[ -n "$MULTI" ]] || die "ninfer-multicall was not built"
cp -a "$MULTI" "$OUT_DIR/bin/"
cp -a "$MULTI" "$OUT_ROOT/ninfer-multicall.s7"
for name in ninfer ninfer-serve ninfer-calibrate ninfer-perplexity ninfer-ngram-profile; do
    ln -sf ninfer-multicall "$OUT_DIR/bin/$name"
done
CUDA_LIB="$CUDA_HOME/targets/sbsa-linux/lib"
[[ -d "$CUDA_LIB" ]] || CUDA_LIB="$CUDA_HOME/lib64"
for soname in $(readelf -d "$OUT_DIR/bin/ninfer-multicall" | sed -n 's/.*Shared library: \[\(lib\(cudart\|cublas\|cublasLt\|nvJitLink\|nvrtc\)[^]]*\)\].*/\1/p'); do
    real="$(readlink -f "$CUDA_LIB/$soname")"
    [[ -f "$real" ]] || die "cannot find $soname under $CUDA_LIB"
    cp -a "$real" "$OUT_DIR/lib/"
    ln -sf "$(basename "$real")" "$OUT_DIR/lib/$soname"
done
if [[ -e "$CUDA_LIB/libcublasLt.so.12" && ! -e "$OUT_DIR/lib/libcublasLt.so.12" ]]; then
    real="$(readlink -f "$CUDA_LIB/libcublasLt.so.12")"
    cp -a "$real" "$OUT_DIR/lib/"; ln -sf "$(basename "$real")" "$OUT_DIR/lib/libcublasLt.so.12"
fi
cp "$SRC/LICENSE" "$OUT_DIR/" 2>/dev/null || true
cp "$PATCH" "$BASE_FILE" "$OUT_DIR/"
ls -la "$OUT_DIR/bin" "$OUT_DIR/lib" "$OUT_ROOT/ninfer-multicall.s7"

# ------------------------------------------------------------------------------------------------
log "7. Verify: machine code, PTX, RUNPATH, NEEDED, symbol versions"
BIN="$OUT_DIR/bin/ninfer-multicall"
fail=0
file "$BIN"
elf_list="$("$CUDA_HOME/bin/cuobjdump" --list-elf "$BIN" 2>/dev/null || true)"
ptx_list="$("$CUDA_HOME/bin/cuobjdump" --list-ptx "$BIN" 2>/dev/null || true)"
n_elf=$(grep -c '\.cubin' <<<"$elf_list" || true)
n_sm87=$(grep -c 'sm_87' <<<"$elf_list" || true)
n_ptx=$(grep -c '\.ptx' <<<"$ptx_list" || true)
echo "cuobjdump: $n_elf cubins, $n_sm87 of them sm_87, $n_ptx PTX entries"
(( n_elf > 0 )) || { echo "FAIL: no device code"; fail=1; }
(( n_elf == n_sm87 )) || { echo "FAIL: cubins for other architectures:"; grep -v sm_87 <<<"$elf_list" | head; fail=1; }
(( n_ptx == 0 )) || { echo "FAIL: PTX present (would JIT on the 12.1 driver)"; head <<<"$ptx_list"; fail=1; }

runpath="$(readelf -d "$BIN" | sed -n 's/.*(RUNPATH).*\[\(.*\)\]/\1/p')"
rpath="$(readelf -d "$BIN" | sed -n 's/.*(RPATH).*\[\(.*\)\]/\1/p')"
echo "RUNPATH=[$runpath] RPATH=[$rpath]"
[[ "$runpath" == '$ORIGIN/../lib' ]] || { echo "FAIL: RUNPATH must be \$ORIGIN/../lib"; fail=1; }
[[ -z "$rpath" ]] || { echo "FAIL: legacy RPATH present"; fail=1; }

needed="$(readelf -d "$BIN" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')"
echo "NEEDED:"; sed 's/^/  /' <<<"$needed"
grep -qx 'libcuda.so.1' <<<"$needed" || warn "libcuda.so.1 not NEEDED directly (it may be dlopened by cudart)"
grep -q 'libstdc++' <<<"$needed" && { echo "FAIL: libstdc++.so is NEEDED (static link expected)"; fail=1; }
[[ -e "$OUT_DIR/lib/libcuda.so.1" ]] && { echo "FAIL: libcuda.so.1 must not be bundled"; fail=1; }

ver_max() {
    { readelf -V --wide "$1" 2>/dev/null | grep -o "${2}_[0-9][0-9.]*" || true; } | sed "s/${2}_//" | sort -uV | tail -1
}
check_versions() {
    local f="$1" g gx cx
    g="$(ver_max "$f" GLIBC)"; gx="$(ver_max "$f" GLIBCXX)"; cx="$(ver_max "$f" CXXABI)"
    printf '  %-34s GLIBC_%s  GLIBCXX_%s  CXXABI_%s\n' "$(basename "$f")" "${g:--}" "${gx:--}" "${cx:--}"
    if [[ -n "$g" && "$(printf '%s\n2.31\n' "$g" | sort -V | tail -1)" != "2.31" ]]; then
        echo "  FAIL: $(basename "$f") needs GLIBC_$g > 2.31"; fail=1
    elif [[ "$g" == "2.31" ]]; then
        warn "$(basename "$f") uses GLIBC_2.31 symbols (fine on glibc 2.31)"
    fi
    if [[ -n "$gx" && "$(printf '%s\n3.4.26\n' "$gx" | sort -V | tail -1)" != "3.4.26" ]]; then
        echo "  FAIL: $(basename "$f") needs GLIBCXX_$gx > 3.4.26"; fail=1
    fi
    if [[ -n "$cx" && "$(printf '%s\n1.3.12\n' "$cx" | sort -V | tail -1)" != "1.3.12" ]]; then
        echo "  FAIL: $(basename "$f") needs CXXABI_$cx > 1.3.12"; fail=1
    fi
}
echo "symbol-version ceilings (target: GLIBC <= 2.31, GLIBCXX <= 3.4.26, CXXABI <= 1.3.12):"
check_versions "$BIN"
for lib in "$OUT_DIR"/lib/*.so.*; do [[ -L "$lib" ]] || check_versions "$lib"; done
echo "dynamic resolution inside this container (libcuda from the stub dir is expected here):"
LD_LIBRARY_PATH="$CUDA_HOME/lib64/stubs" ldd "$BIN" | sed 's/^/  /' || true
(( fail == 0 )) || die "verification failed; see FAIL lines above"
echo "verification passed"

# ------------------------------------------------------------------------------------------------
log "8. Package"
tar -C "$OUT_ROOT" -czf "$OUT_ROOT/$ARCHIVE_NAME" "$OUT_NAME"
sha256sum "$OUT_ROOT/$ARCHIVE_NAME" "$OUT_ROOT/ninfer-multicall.s7" | tee "$OUT_ROOT/$ARCHIVE_NAME.sha256"
log "done: $OUT_ROOT/ninfer-multicall.s7 and $OUT_ROOT/$ARCHIVE_NAME"
