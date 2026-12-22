#!/usr/bin/env bash
# Portable build script for the non-interactive FHE Llama-3.1-8B-Instruct engine (`nisrvv3` + `nicliopt` + `libt1hs_opt.so`).
#
# Usage:
#   PERSEUS_DIR=/path/to/perseus_t1fi \
#   WORK_DIR=./work \
#   bash scripts/build.sh [all|cuda|srv|cli]
#
# Key environment variables:
#   PERSEUS_DIR         Path to patched/t1fi-capable Perseus Rust workspace (required for srv; also default for cli)
#   CLIENT_PERSEUS_DIR  Optional separate Perseus workspace for CPU client (defaults to $PERSEUS_DIR)
#   WORK_DIR            Exec-capable build & runtime staging directory (default: <repo>/work; do NOT use noexec /dev/shm!)
#   LIB_DIR             Directory containing companion decoder shared libs (default: $WORK_DIR/lib)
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

build_cuda() {
    echo "[build] Compiling libt1hs_opt.so (CUDA_ARCH=$CUDA_ARCH)..."
    command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found (check CUDA_HOME=$CUDA_HOME)" >&2; exit 1; }
    nvcc -arch="$CUDA_ARCH" -O3 -std=c++17 -lineinfo \
        -Xcompiler -fPIC -Xlinker=-Bsymbolic --shared --cudart shared \
        "$REPO_ROOT/src/server/hs_opt.cu" \
        "$REPO_ROOT/src/server/gs_lift.cu" \
        "$REPO_ROOT/src/server/gs_write.cu" \
        -o "$LIB_DIR/libt1hs_opt.so"
    sha256sum "$LIB_DIR/libt1hs_opt.so"
}

apply_patches() {
    local ws=$1
    if [[ ! -f "$ws/crates/pc-tfhe/src/ser.rs" ]]; then
        echo "[build] Applying pc_tfhe_ser.patch to $ws..."
        patch -d "$ws" -p1 < "$REPO_ROOT/src/patches/pc_tfhe_ser.patch"
    fi
    echo "[build] Ensuring pc-gpu/src/tfhe.rs LWE/compact helpers in $ws..."
    python3 "$REPO_ROOT/src/patches/patch_tfhe_lwe.py" "$ws/crates/pc-gpu/src/tfhe.rs"
}

build_srv() {
    : "${PERSEUS_DIR:?Set PERSEUS_DIR to your Perseus Rust workspace checkout}"
    [[ -d "$PERSEUS_DIR/crates/pc-gpu" ]] || { echo "ERROR: $PERSEUS_DIR/crates/pc-gpu not found" >&2; exit 1; }
    local ws="$WORK_DIR/build/srv_ws"
    echo "[build] Mirroring Perseus workspace into $ws (read-only on PERSEUS_DIR)..."
    mkdir -p "$ws"
    tar -C "$PERSEUS_DIR" --exclude=./target --exclude=./.git -cf - . | tar -C "$ws" -xpf -
    apply_patches "$ws"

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
    mkdir -p "$ws"
    tar -C "$cli_src_dir" --exclude=./target --exclude=./.git -cf - . | tar -C "$ws" -xpf -
    if [[ ! -f "$ws/crates/pc-tfhe/src/ser.rs" ]]; then
        patch -d "$ws" -p1 < "$REPO_ROOT/src/patches/pc_tfhe_ser.patch"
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
        build_cuda
        build_srv
        build_cli
        ;;
    cuda) build_cuda ;;
    srv)  build_srv ;;
    cli)  build_cli ;;
    *)
        echo "Usage: $0 [all|cuda|srv|cli]" >&2
        exit 2
        ;;
esac

echo "[build] Done. Artifacts in $BIN_DIR and $LIB_DIR."
