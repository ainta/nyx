#!/usr/bin/env bash
# End-to-end build script for Nyx (`nisrvv3`, `nicliopt`, `keys`, `convert`, `convert_maps`, `ntt_embank`, `hostplan`, and all 12 CUDA/C++ decoder libs).
# Builds cleanly directly from a stock upstream Perseus checkout (commit d9783ed8).
#
# Usage:
#   PERSEUS_DIR=/path/to/perseus WORK_DIR=./work bash scripts/build.sh [all|keys|hostplan|cuda|srv|cli]
#
# Key environment variables:
#   PERSEUS_DIR         Path to stock upstream Perseus checkout (gladia-research-group/perseus @ d9783ed8)
#   CLIENT_PERSEUS_DIR  Optional separate Perseus checkout for CPU client (defaults to $PERSEUS_DIR)
#   WORK_DIR            Exec-capable build & runtime staging directory (default: <repo>/work; do NOT use noexec /dev/shm)
#   BIN_DIR             Output directory for binaries (default: $WORK_DIR/bin)
#   LIB_DIR             Output directory for native .so libraries (default: $WORK_DIR/lib)
#   CUDA_HOME           CUDA toolkit root (default: /usr/local/cuda)
#   CUDA_ARCH           NVCC GPU arch (default: sm_100a for NVIDIA B200)
#   RUSTUP_HOME         Optional Rustup toolchain directory
#   CARGO_HOME          Optional Cargo cache directory
#   CARGO_OFFLINE       Set to 1 to pass --offline to cargo (default: 0)
#   CARGO_BUILD_JOBS    Parallel Cargo jobs (default: nproc or 16)
set -euo pipefail

WHAT=${1:-all}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
DEC_DIR="$REPO_ROOT/src/decoder"

WORK_DIR=${WORK_DIR:-"$REPO_ROOT/work"}
BIN_DIR=${BIN_DIR:-"$WORK_DIR/bin"}
LIB_DIR=${LIB_DIR:-"$WORK_DIR/lib"}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUDA_ARCH=${CUDA_ARCH:-sm_100a}
SRV_BIN=${SRV_BIN:-nisrvv3}
CLI_BIN=${CLI_BIN:-nicliopt}
CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 16)}
PC_NVCC_JOBS=${PC_NVCC_JOBS:-16}
CARGO_OFFLINE=${CARGO_OFFLINE:-0}

export PATH="$CUDA_HOME/bin:${RUSTUP_HOME:+$RUSTUP_HOME/bin:}${CARGO_HOME:+$CARGO_HOME/bin:}$PATH"
export CUDA_VISIBLE_DEVICES=""
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_BUILD_JOBS PC_NVCC_JOBS
export TMPDIR="$WORK_DIR/tmp"
export PC_WORK_DIR="$WORK_DIR/tmp"

mkdir -p "$WORK_DIR/tmp" "$WORK_DIR/build" "$BIN_DIR" "$LIB_DIR"

CARGO_FLAGS=(--release)
if [[ "$CARGO_OFFLINE" == "1" ]]; then
    CARGO_FLAGS+=(--offline)
fi

build_keys() {
    echo "[build] Compiling CPU helpers (keys, convert, convert_maps, ntt_embank)..."
    command -v g++ >/dev/null 2>&1 || { echo "ERROR: g++ not found" >&2; exit 1; }
    local crypto_lib="-lcrypto"
    if ldconfig -p 2>/dev/null | grep -q 'libcrypto\.so\.3'; then
        crypto_lib="-l:libcrypto.so.3"
    fi
    g++ -std=c++17 -march=native -fopenmp -O3 \
        -I"$DEC_DIR/include" "$DEC_DIR/keys.cpp" "$crypto_lib" -o "$BIN_DIR/keys"
    g++ -std=c++17 -march=native -fopenmp -O3 \
        -I"$DEC_DIR/include" "$DEC_DIR/convert.cpp" "$crypto_lib" -o "$BIN_DIR/convert"
    g++ -std=c++17 -march=native -fopenmp -O3 \
        -I"$DEC_DIR/include" "$DEC_DIR/tools/convert_maps.cpp" "$crypto_lib" -o "$BIN_DIR/convert_maps"
    g++ -std=c++17 -march=native -fopenmp -O3 \
        -I"$DEC_DIR/include" "$DEC_DIR/tools/ntt_embank.cpp" -o "$BIN_DIR/ntt_embank"
    sha256sum "$BIN_DIR/keys" "$BIN_DIR/convert" "$BIN_DIR/convert_maps" "$BIN_DIR/ntt_embank"
}

build_hostplan() {
    : "${PERSEUS_DIR:?Set PERSEUS_DIR to your Perseus Rust workspace checkout}"
    [[ -d "$PERSEUS_DIR/crates/pc-tools" ]] || { echo "ERROR: $PERSEUS_DIR/crates/pc-tools not found" >&2; exit 1; }
    local ws="$WORK_DIR/build/hostplan_ws"
    echo "[build] Building CPU-only hostplan (generates edges/first.i128 + edges/plan.json)..."
    rm -rf "$ws" && mkdir -p "$ws"
    tar -C "$PERSEUS_DIR" --exclude=./target --exclude=./.git -cf - . | tar -C "$ws" -xpf -
    cp "$DEC_DIR/tools/hostplan.rs" "$ws/crates/pc-tools/src/bin/hostplan.rs"
    export CARGO_TARGET_DIR="$WORK_DIR/build/target_hostplan"
    (
        cd "$ws"
        cargo build "${CARGO_FLAGS[@]}" -p pc-tools --bin hostplan
    )
    cp "$CARGO_TARGET_DIR/release/hostplan" "$BIN_DIR/hostplan.new"
    mv "$BIN_DIR/hostplan.new" "$BIN_DIR/hostplan"
    sha256sum "$BIN_DIR/hostplan"
}

build_cuda() {
    : "${PERSEUS_DIR:?Set PERSEUS_DIR to your Perseus checkout (needed for chacha.cuh in libt1frame.so)}"
    echo "[build] Compiling all 12 CUDA/C++ decoder shared libraries (CUDA_ARCH=$CUDA_ARCH)..."
    command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found (check CUDA_HOME=$CUDA_HOME)" >&2; exit 1; }

    local nvcc_base=(-arch="$CUDA_ARCH" -O3 -std=c++17 -lineinfo -Xcompiler -fPIC --shared --cudart shared)
    local nvcc_sym=("${nvcc_base[@]}" -Xlinker=-Bsymbolic)
    local nvcc_expr=("${nvcc_sym[@]}" --expt-relaxed-constexpr)
    local kernels_inc="$PERSEUS_DIR/crates/pc-kernels/kernels"
    [[ -f "$kernels_inc/chacha.cuh" ]] || { echo "ERROR: $kernels_inc/chacha.cuh not found" >&2; exit 1; }

    # 1. Non-interactive attention & GS table library
    nvcc "${nvcc_sym[@]}" \
        "$REPO_ROOT/src/server/hs_opt.cu" \
        "$REPO_ROOT/src/server/gs_lift.cu" \
        "$REPO_ROOT/src/server/gs_write.cu" \
        -o "$LIB_DIR/libt1hs_opt.so"

    # 2. Standalone decoder CUDA libraries
    nvcc "${nvcc_base[@]}" "$DEC_DIR/edge.cu"     -o "$LIB_DIR/libedge.so"
    nvcc "${nvcc_expr[@]}" -I"$DEC_DIR/include" "$DEC_DIR/fullmask.cu" -o "$LIB_DIR/libfullmask.so"
    nvcc "${nvcc_base[@]}" "$DEC_DIR/dj_wide.cu"  -o "$LIB_DIR/libdj.so"
    nvcc "${nvcc_sym[@]}"  "$DEC_DIR/t1bcast.cu"  -o "$LIB_DIR/libt1bcast.so"
    nvcc "${nvcc_base[@]}" "$DEC_DIR/t1gm.cu"     -o "$LIB_DIR/libt1gm.so"
    nvcc "${nvcc_base[@]}" "$DEC_DIR/t1writer.cu" -o "$LIB_DIR/libt1writer.so"
    nvcc "${nvcc_base[@]}" "$DEC_DIR/t1both.cu"   -o "$LIB_DIR/libt1both.so"
    nvcc "${nvcc_sym[@]}"  -I"$kernels_inc" "$DEC_DIR/t1frame.cu" -o "$LIB_DIR/libt1frame.so"

    # 3. Subring projection & output-projection CUDA libraries
    nvcc "${nvcc_expr[@]}" -I"$DEC_DIR/include" \
        "$DEC_DIR/t1cn.cu" -o "$LIB_DIR/libt1cn.so"
    nvcc "${nvcc_expr[@]}" -I"$DEC_DIR/out_include" -I"$DEC_DIR/include" \
        "$DEC_DIR/t1out.cu" -o "$LIB_DIR/libt1out.so"

    # 4. Optional CUPTI profiler library (automatic no-op fallback if CUPTI headers/libs absent)
    if [[ -f "$CUDA_HOME/include/cupti.h" && -d "$CUDA_HOME/lib64" ]] && \
       g++ -std=c++17 -O3 -fPIC -shared \
           -I"$CUDA_HOME/include" -I"$kernels_inc" -I"$DEC_DIR/include" \
           "$DEC_DIR/cq_trace.cpp" -o "$LIB_DIR/libcq.so" -L"$CUDA_HOME/lib64" -lcupti 2>/dev/null; then
        echo "[build] Built libcq.so with CUPTI profiling support."
    else
        echo "[build] CUPTI unavailable; building no-op libcq.so (NI_PROF=0 production mode unaffected)."
        g++ -std=c++17 -O3 -fPIC -shared -x c++ - -o "$LIB_DIR/libcq.so" <<'CPP'
#include <cstdint>
extern "C" uint64_t track_now() { return 0; }
extern "C" int track_begin() { return 0; }
extern "C" int track_end(const char*) { return 0; }
CPP
    fi

    sha256sum "$LIB_DIR"/lib*.so
}

apply_server_patches() {
    local ws=$1
    if [[ ! -f "$ws/crates/pc-gpu/src/bts/t1fi.rs" ]]; then
        echo "[build] Applying perseus_t1fi.patch (B200 subring + 66-lift decoder runtime) to $ws..."
        patch -d "$ws" -p1 --batch --forward < "$REPO_ROOT/src/patches/perseus_t1fi.patch"
    fi
    if [[ ! -f "$ws/crates/pc-tfhe/src/ser.rs" ]]; then
        echo "[build] Applying pc_tfhe_ser.patch to $ws..."
        patch -d "$ws" -p1 --batch --forward < "$REPO_ROOT/src/patches/pc_tfhe_ser.patch"
    fi
    echo "[build] Ensuring pc-gpu/src/tfhe.rs LWE/compact helpers in $ws..."
    python3 "$REPO_ROOT/src/patches/patch_tfhe_lwe.py" "$ws/crates/pc-gpu/src/tfhe.rs"
}

build_srv() {
    : "${PERSEUS_DIR:?Set PERSEUS_DIR to your Perseus Rust workspace checkout}"
    [[ -d "$PERSEUS_DIR/crates/pc-gpu" ]] || { echo "ERROR: $PERSEUS_DIR/crates/pc-gpu not found" >&2; exit 1; }
    local ws="$WORK_DIR/build/srv_ws"
    echo "[build] Mirroring Perseus workspace into $ws (read-only on PERSEUS_DIR)..."
    rm -rf "$ws" && mkdir -p "$ws"
    tar -C "$PERSEUS_DIR" --exclude=./target --exclude=./.git -cf - . | tar -C "$ws" -xpf -
    apply_server_patches "$ws"

    cp "$REPO_ROOT/src/server/ni_server_opt.rs" "$ws/crates/pc-tools/src/bin/$SRV_BIN.rs"
    export CARGO_TARGET_DIR="$WORK_DIR/build/target_srv"
    (
        cd "$ws"
        cargo build "${CARGO_FLAGS[@]}" -p pc-client --lib
        cargo rustc "${CARGO_FLAGS[@]}" -p pc-tools --features pc-gpu/t1fi --bin "$SRV_BIN" -- \
            --extern "pc_client=$CARGO_TARGET_DIR/release/libpc_client.rlib" \
            -L "native=$LIB_DIR"
    )
    cp "$CARGO_TARGET_DIR/release/$SRV_BIN" "$BIN_DIR/$SRV_BIN.new"
    mv "$BIN_DIR/$SRV_BIN.new" "$BIN_DIR/$SRV_BIN"
    sha256sum "$BIN_DIR/$SRV_BIN" "$REPO_ROOT/src/server/ni_server_opt.rs"
}

build_cli() {
    local cli_src_dir=${CLIENT_PERSEUS_DIR:-${PERSEUS_DIR:-}}
    : "${cli_src_dir:?Set PERSEUS_DIR (or CLIENT_PERSEUS_DIR) to your Perseus Rust workspace checkout}"
    [[ -d "$cli_src_dir/crates/pc-client" ]] || { echo "ERROR: $cli_src_dir/crates/pc-client not found" >&2; exit 1; }
    local ws="$WORK_DIR/build/cli_ws"
    echo "[build] Mirroring client workspace into $ws..."
    rm -rf "$ws" && mkdir -p "$ws"
    tar -C "$cli_src_dir" --exclude=./target --exclude=./.git -cf - . | tar -C "$ws" -xpf -
    if [[ ! -f "$ws/crates/pc-tfhe/src/ser.rs" ]]; then
        patch -d "$ws" -p1 --batch --forward < "$REPO_ROOT/src/patches/pc_tfhe_ser.patch"
    fi
    if ! grep -q '^pc-tfhe' "$ws/crates/pc-client/Cargo.toml"; then
        sed -i 's#^pc-core = { path = "../pc-core" }#&\npc-tfhe = { path = "../pc-tfhe" }#' "$ws/crates/pc-client/Cargo.toml"
    fi
    cp "$REPO_ROOT/src/client/ni_client_opt.rs" "$ws/crates/pc-client/src/bin/$CLI_BIN.rs"
    export CARGO_TARGET_DIR="$WORK_DIR/build/target_cli"
    export RUSTFLAGS="-C target-cpu=native"
    export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
    (
        cd "$ws"
        cargo build "${CARGO_FLAGS[@]}" -p pc-client --bin "$CLI_BIN"
    )
    cp "$CARGO_TARGET_DIR/release/$CLI_BIN" "$BIN_DIR/$CLI_BIN.new"
    mv "$BIN_DIR/$CLI_BIN.new" "$BIN_DIR/$CLI_BIN"
    sha256sum "$BIN_DIR/$CLI_BIN" "$REPO_ROOT/src/client/ni_client_opt.rs"
}

case "$WHAT" in
    all)
        build_keys
        build_hostplan
        build_cuda
        build_srv
        build_cli
        ;;
    keys)     build_keys ;;
    hostplan) build_hostplan ;;
    cuda)     build_cuda ;;
    srv)      build_srv ;;
    cli)      build_cli ;;
    *)
        echo "Usage: $0 [all|keys|hostplan|cuda|srv|cli]" >&2
        exit 2
        ;;
esac

echo "[build] Done. Artifacts in $BIN_DIR and $LIB_DIR."
