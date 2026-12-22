#!/usr/bin/env bash
# Start the separated CPU client daemon (`nicliopt`).
#
# Runs 100% on CPU (zero GPU access). Generates fresh OS-random client secret keys
# (`a == b`, `s_lwe`, `s_br`) kept strictly inside the client process, writes ONLY
# public evaluation keys (`7.17 GiB`) into anonymous memfds symlinked under `$WORK_DIR/lab/tmp/*`,
# and listens on `$WORK_DIR/lab/client/control`.
#
# Usage:
#   WORK_DIR=./work NI_EDGES_DIR=/path/to/edges NI_KEYS_BIN=/path/to/keys bash scripts/start_client.sh
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

WORK_DIR=${WORK_DIR:-"$REPO_ROOT/work"}
BIN_DIR=${BIN_DIR:-"$WORK_DIR/bin"}
CLI_BIN=${1:-${NI_CLIENT:-nicliopt}}
NI_EDGES_DIR=${NI_EDGES_DIR:-"$WORK_DIR/edges"}
NI_KEYS_BIN=${NI_KEYS_BIN:-"$BIN_DIR/keys"}
LAB="$WORK_DIR/lab"

export CUDA_VISIBLE_DEVICES=""
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TMPDIR="$WORK_DIR/tmp"
export PC_WORK_DIR="$WORK_DIR/tmp"
ulimit -c 0

[[ -x "$BIN_DIR/$CLI_BIN" ]] || { echo "ERROR: client binary not found: $BIN_DIR/$CLI_BIN (run scripts/build.sh)" >&2; exit 1; }
[[ -x "$NI_KEYS_BIN" ]] || { echo "ERROR: auxiliary keygen helper not found: $NI_KEYS_BIN (set NI_KEYS_BIN)" >&2; exit 1; }
[[ -f "$NI_EDGES_DIR/plan.json" && -f "$NI_EDGES_DIR/first.i128" ]] || {
    echo "ERROR: public edge files missing in NI_EDGES_DIR=$NI_EDGES_DIR (need plan.json & first.i128)" >&2
    exit 1
}

if [[ -S "$LAB/client/control" ]]; then
    echo "ERROR: client control socket already exists at $LAB/client/control; run scripts/stop_client.sh first" >&2
    exit 2
fi

rm -rf "$LAB"
mkdir -p "$LAB"/{client,bin,tmp/cv} "$WORK_DIR/tmp"
ln -sfn "$NI_KEYS_BIN" "$LAB/bin/keys"
if [[ -n "${NI_STAGE_BASE:-}" ]]; then
    [[ -d "$NI_STAGE_BASE/tmp/ee" ]] && ln -sfn "$NI_STAGE_BASE/tmp/ee" "$LAB/tmp/ee"
    [[ -d "$NI_STAGE_BASE/results" ]] && ln -sfn "$NI_STAGE_BASE/results" "$LAB/results"
fi

nohup "$BIN_DIR/$CLI_BIN" \
    --work-dir "$LAB" \
    --edges-dir "$NI_EDGES_DIR" \
    --keys-bin "$LAB/bin/keys" \
    >"$LAB/client/setup.log" 2>&1 &
echo $! > "$LAB/client/pid"

for _ in $(seq 600); do
    [[ -S "$LAB/client/control" ]] && break
    if ! kill -0 "$(cat "$LAB/client/pid")" 2>/dev/null; then
        echo "ERROR: client daemon exited during keygen:" >&2
        cat "$LAB/client/setup.log" >&2
        exit 1
    fi
    sleep 0.5
done

[[ -S "$LAB/client/control" ]] || { echo "ERROR: client daemon timed out waiting for control socket" >&2; exit 1; }
cat "$LAB/client/setup.log"
echo "[client] ready (pid $(cat "$LAB/client/pid"), socket $LAB/client/control)"
