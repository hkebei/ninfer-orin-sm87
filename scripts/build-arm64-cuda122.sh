#!/usr/bin/env bash
# build-arm64-cuda122.sh - NInfer-all (Qwen4-35B-A3B) for NVIDIA Orin, sm_87, CUDA 12.2 runtime
# on a CUDA 12.1 Tegra driver, glibc 2.31.
#
# Run as root inside nvidia/cuda:12.2.2-devel-ubuntu20.04 on a NATIVE aarch64 host (no QEMU):
#
#   # From repository root (persisting ./work preserves incremental Ninja/CMake cache):
#   docker run --rm -it -v "$PWD:/io" -v "$PWD/work:/work" \
#       nvidia/cuda:12.2.2-devel-ubuntu20.04 \
#       bash /io/scripts/build-arm64-cuda122.sh
#
#   # Legacy flat layout (patch + BASE_COMMIT.txt + script in the same directory):
#   docker run --rm -it -v "$PWD:/io" -v "$PWD/work:/work" \
#       nvidia/cuda:12.2.2-devel-ubuntu20.04 \
#       bash /io/build-arm64-cuda122.sh
#
# Automatically locates patches/ninfer-port-sm87-cuda122.patch (or flat
# ninfer-port-sm87-cuda122.patch) and BASE_COMMIT.txt.
# Output: $IO_DIR/ninfer-orin-sm87-cuda122/ (bin/ + lib/) and a .tar.gz archive + .sha256.
#
# Environment knobs (all optional):
#   IO_DIR=/io              repository root or flat directory for inputs/outputs
#   PATCH=<path>            override patch path (default: auto-detected)
#   BASE_FILE=<path>        override BASE_COMMIT.txt path (default: auto-detected)
#   WORK_DIR=/work          clone + build tree (needs ~25 GB free; mount a host volume to cache)
#   JOBS=<n>                parallel compile jobs (default: min(nproc, MemTotal/3 GiB))
#   HOST_GCC=12             host compiler major: 12 (default) or 11; CUDA 12.2 accepts <= 12
#   NINFER_BUILD_TESTS=0    1 also builds the CTest suite (much longer, more disk)
#   SKIP_APT=0              1 skips the apt/pip toolchain step (already provisioned image)
#
# The steps: toolchain -> clone pinned upstream -> apply patch -> fetch pinned media sources ->
# configure (sm_87 only, no PTX, static libstdc++, RUNPATH $ORIGIN/../lib) -> build -> stage
# bin/ + lib/ (libcudart/libcublas 12.2 bundled, libcuda.so.1 left to the system) -> verify with
# cuobjdump and readelf -> package. Conversion commands are printed at the end (they need no GPU).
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

if [[ -z "${PATCH:-}" ]]; then
    if [[ -f "$IO_DIR/patches/ninfer-port-sm87-cuda122.patch" ]]; then
        PATCH="$IO_DIR/patches/ninfer-port-sm87-cuda122.patch"
    elif [[ -f "$IO_DIR/ninfer-port-sm87-cuda122.patch" ]]; then
        PATCH="$IO_DIR/ninfer-port-sm87-cuda122.patch"
    else
        PATCH="$REPO_ROOT/patches/ninfer-port-sm87-cuda122.patch"
    fi
fi

if [[ -z "${BASE_FILE:-}" ]]; then
    if [[ -f "$IO_DIR/BASE_COMMIT.txt" ]]; then
        BASE_FILE="$IO_DIR/BASE_COMMIT.txt"
    else
        BASE_FILE="$REPO_ROOT/BASE_COMMIT.txt"
    fi
fi

WORK_DIR="${WORK_DIR:-/work}"
HOST_GCC="${HOST_GCC:-12}"
NINFER_BUILD_TESTS="${NINFER_BUILD_TESTS:-0}"
SKIP_APT="${SKIP_APT:-0}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
NVCC="$CUDA_HOME/bin/nvcc"
OUT_NAME="ninfer-orin-sm87-cuda122"
OUT_DIR="$IO_DIR/$OUT_NAME"
SRC="$WORK_DIR/ninfer-all"
BUILD="$WORK_DIR/build-sm87"

# ------------------------------------------------------------------------------------------------
log "0. Preconditions"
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
echo "io: $IO_DIR   patch: $PATCH"

# ------------------------------------------------------------------------------------------------
if [[ "$SKIP_APT" != "1" ]]; then
    log "1. Toolchain (g++-$HOST_GCC from ubuntu-toolchain-r/test, CMake >= 3.28, meson, ninja)"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends ca-certificates gnupg software-properties-common \
        git ninja-build pkg-config zlib1g-dev make python3-pip xz-utils bzip2 file binutils \
        patchelf curl >/dev/null
    add-apt-repository -y ppa:ubuntu-toolchain-r/test >/dev/null
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "gcc-$HOST_GCC" "g++-$HOST_GCC" >/dev/null
    python3 -m pip install -q --upgrade pip
    python3 -m pip install -q 'cmake>=3.28,<4' 'meson>=1.0'
    hash -r
fi
CC="$(command -v "gcc-$HOST_GCC")"  || die "gcc-$HOST_GCC not found"
CXX="$(command -v "g++-$HOST_GCC")" || die "g++-$HOST_GCC not found"
"$CXX" --version | head -1
cmake --version | head -1
cmake_ver="$(cmake --version | head -1 | awk '{print $3}')"
[[ "$(printf '%s\n3.28\n' "$cmake_ver" | sort -V | head -1)" == "3.28" ]] || die "CMake >= 3.28 required"

# ------------------------------------------------------------------------------------------------
log "2. Pinned upstream + port patch"
mkdir -p "$WORK_DIR"
if [[ ! -d "$SRC/.git" ]]; then
    git clone --filter=blob:none "$BASE_URL" "$SRC"
fi
git -C "$SRC" fetch -q origin "$BASE_SHA" || true
git -C "$SRC" checkout -q --force "$BASE_SHA"
git -C "$SRC" clean -fdq
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$BASE_SHA" ]] || die "checkout did not reach $BASE_SHA"
git -C "$SRC" apply --check "$PATCH" || die "patch does not apply to $BASE_SHA"
git -C "$SRC" apply "$PATCH"
git -C "$SRC" -c user.name=port -c user.email=port@localhost commit -qam "sm_87 + CUDA 12.2 port" \
    --no-verify
git -C "$SRC" --no-pager log --oneline -2

# ------------------------------------------------------------------------------------------------
log "3. Pinned media sources (FFmpeg 9.0.2, dav1d 1.5.4, Mbed TLS 4.3.0; SHA-256 checked by CMake)"
MEDIA="$WORK_DIR/media-sources"
bash "$SRC/scripts/fetch-media-sources.sh" "$MEDIA"

# ------------------------------------------------------------------------------------------------
log "4. Configure: CMAKE_CUDA_ARCHITECTURES=87 (sm_87 SASS only), CUDA 12.2, g++-$HOST_GCC"
# -static-libstdc++/-static-libgcc keep GLIBCXX/CXXABI/GCC_ symbol versions out of the binaries
# (target ceiling GLIBCXX_3.4.26); --enable-new-dtags writes RUNPATH (not RPATH) so the bundled
# CUDA 12.2 user-space libraries in ../lib are found and LD_LIBRARY_PATH can still override them.
# libcuda.so.1 resolves from the Tegra driver on the board; it is never bundled.
LINK_FLAGS="-static-libstdc++ -static-libgcc -Wl,--enable-new-dtags"
cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DCMAKE_CUDA_FLAGS="-DNINFER_MOE_UP_NARROW_MIN_BLOCKS=6 -DNINFER_MOE_DOWN_NARROW_MIN_BLOCKS=5" \
    -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
    -DNINFER_MEDIA_SOURCES_DIR="$MEDIA" \
    -DNINFER_BUILD_APPS=ON -DNINFER_MULTICALL=ON \
    -DBUILD_TESTING="$([[ "$NINFER_BUILD_TESTS" == 1 ]] && echo ON || echo OFF)" \
    -DCMAKE_EXE_LINKER_FLAGS="$LINK_FLAGS" -DCMAKE_SHARED_LINKER_FLAGS="$LINK_FLAGS" \
    -DCMAKE_SKIP_BUILD_RPATH=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib' -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF
grep -q 'code=\[sm_87\]' "$BUILD/compile_commands.json" || die "nvcc is not generating sm_87 SASS"
if grep -q 'compute_87,code=\[compute_87\|code=compute_' "$BUILD/compile_commands.json"; then
    die "a compile command embeds PTX; the CUDA 12.1 driver cannot JIT CUDA 12.2 PTX"
fi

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
for name in ninfer ninfer-serve ninfer-calibrate ninfer-perplexity ninfer-ngram-profile; do
    ln -sf ninfer-multicall "$OUT_DIR/bin/$name"
done
CUDA_LIB="$CUDA_HOME/targets/sbsa-linux/lib"
[[ -d "$CUDA_LIB" ]] || CUDA_LIB="$CUDA_HOME/lib64"
# Bundle exactly the CUDA user-space libraries the binary needs (SONAME symlink + real file).
# NOTE: On Tegra Orin, replace lib/libcublas*.so.12 and lib/libcudart.so.12 with Tegra-native
# CUDA 12.2 libraries (targets/aarch64-linux/lib) to avoid SBSA cublasCreate failed (3).
for soname in $(readelf -d "$OUT_DIR/bin/ninfer-multicall" | sed -n 's/.*Shared library: \[\(lib\(cudart\|cublas\|cublasLt\|nvJitLink\|nvrtc\)[^]]*\)\].*/\1/p'); do
    real="$(readlink -f "$CUDA_LIB/$soname")"
    [[ -f "$real" ]] || die "cannot find $soname under $CUDA_LIB"
    cp -a "$real" "$OUT_DIR/lib/"
    ln -sf "$(basename "$real")" "$OUT_DIR/lib/$soname"
done
# cuBLAS loads cuBLASLt itself; keep it even when the executable does not name it.
if [[ -e "$CUDA_LIB/libcublasLt.so.12" && ! -e "$OUT_DIR/lib/libcublasLt.so.12" ]]; then
    real="$(readlink -f "$CUDA_LIB/libcublasLt.so.12")"
    cp -a "$real" "$OUT_DIR/lib/"; ln -sf "$(basename "$real")" "$OUT_DIR/lib/libcublasLt.so.12"
fi
cp "$SRC/LICENSE" "$OUT_DIR/" 2>/dev/null || true
cp "$PATCH" "$BASE_FILE" "$OUT_DIR/"
ls -la "$OUT_DIR/bin" "$OUT_DIR/lib"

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

ver_max() { # file prefix -> highest version of that symbol prefix the file requires
    { readelf -V --wide "$1" 2>/dev/null | grep -o "${2}_[0-9][0-9.]*" || true; } | sed "s/${2}_//" | sort -uV | tail -1
}
check_versions() { # file
    local f="$1" g gx cx
    g="$(ver_max "$f" GLIBC)"; gx="$(ver_max "$f" GLIBCXX)"; cx="$(ver_max "$f" CXXABI)"
    printf '  %-34s GLIBC_%s  GLIBCXX_%s  CXXABI_%s\n' "$(basename "$f")" "${g:--}" "${gx:--}" "${cx:--}"
    if [[ -n "$g" && "$(printf '%s\n2.31\n' "$g" | sort -V | tail -1)" != "2.31" ]]; then
        echo "  FAIL: $(basename "$f") needs GLIBC_$g > 2.31"; fail=1
    elif [[ "$g" == "2.31" ]]; then
        warn "$(basename "$f") uses GLIBC_2.31 symbols (fine on glibc 2.31; above the stated 2.30 floor)"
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
"$BIN" --version 2>/dev/null || "$OUT_DIR/bin/ninfer" --version 2>/dev/null || \
    warn "--version did not run here (no GPU/driver in the build container is expected)"
(( fail == 0 )) || die "verification failed; see FAIL lines above"
echo "verification passed"

# ------------------------------------------------------------------------------------------------
log "8. Package"
tar -C "$IO_DIR" -czf "$IO_DIR/$OUT_NAME.tar.gz" "$OUT_NAME"
sha256sum "$IO_DIR/$OUT_NAME.tar.gz" | tee "$IO_DIR/$OUT_NAME.tar.gz.sha256"

# ------------------------------------------------------------------------------------------------
log "9. GGUF -> .ninfer conversion & Orin runtime reminders"
cat <<'EOF'
# The converter is pure Python and runs on any machine (no GPU; Python 3.11 + PyTorch CPU + NumPy).
# Disk: ~20 GiB for the model artifact plus ~11 GiB for the n-gram table artifact.
#
#   python3.11 -m venv ~/venv-ninfer && . ~/venv-ninfer/bin/activate
#   pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install numpy
#   cd /work/ninfer-all            # patched checkout (converter is unchanged)
#
#   # Release config + tokenizer files only (no safetensors):
#   hf download Qwen/Qwen4-35B-A3B --local-dir /path/to/models/Qwen4-35B-A3B \
#       --include '*.json' 'tokenizer-compat/*'
#
#   G=/path/to/models/Qwen4-35B-A3B-GGUF   # holds UD-IQ4_XS/ and mmproj-BF16.gguf
#   # 1) Main model artifact (text + vision + MTP + 131,072-row proposal head):
#   python3.11 -m tools.convert --model /path/to/models/Qwen4-35B-A3B \
#     --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
#     --source gguf=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
#     --source ngram=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
#     --source vision=$G/mmproj-BF16.gguf \
#     --device cpu --rows-per-chunk 65536 \
#     --name qwen4-35b-a3b --proposal --out /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
#   # 2) Separate n-gram (PLE/Engram) table artifact (IQ4_NL rows byte-for-byte):
#   python3.11 -m tools.convert --model /path/to/models/Qwen4-35B-A3B \
#     --recipe qwen3_8_flash_next_gguf --components ngram \
#     --source ngram=$G/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
#     --device cpu --rows-per-chunk 65536 \
#     --out /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
#   # Or download pre-converted artifacts:
#   #   WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3
#   #   WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3
#
# CRITICAL ON ORIN (32 GB unified memory, CUDA 12.1 driver, 0 swap):
#   1) Replace bundled SBSA libcublas*.so.12 / libcudart.so.12 in lib/ with Tegra-native
#      CUDA 12.2 libraries (avoids cublasCreate failed (3)).
#   2) Reclaim nvmap page pool before launch:
#        sync && echo 1 > /sys/module/nvmap/parameters/shrink_page_pools && echo 3 > /proc/sys/vm/drop_caches
#   3) Always launch with CUDA_MODULE_LOADING=LAZY (saves +6.51 GiB RAM vs CUDA 12.1 EAGER default)
#      and --host-cache-mib 0 (disables 8 GiB pinned host cache default).
#   4) Recommended 256K profile (M3: rk4v4 + Vision + MTP d1):
#        CUDA_MODULE_LOADING=LAZY \
#        NINFER_DEVICE_PROFILES=/path/to/device-profiles-orin-16sm.json \
#        ./bin/ninfer-serve /path/to/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
#          --ngram-table /path/to/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
#          --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b \
#          --max-concurrency 1 --expert-residency device \
#          --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 --kv-resident all \
#          --prefill-chunk 1024 --prefill-cublas --fast-prefill-kernel \
#          --spec mtp --draft-tokens 1 --vision --host-cache-mib 0 \
#          --ngram-residency disk --ngram-io buffered \
#          --response-store-max-mib 16 --media-cache-mib 64
EOF
log "done: $OUT_DIR and $IO_DIR/$OUT_NAME.tar.gz"
