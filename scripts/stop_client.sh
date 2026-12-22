#!/usr/bin/env bash
# Stop the separated CPU client daemon (frees ~7.2 GiB of anonymous memfd key material).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
WORK_DIR=${WORK_DIR:-"$REPO_ROOT/work"}
LAB="$WORK_DIR/lab"

if [[ -S "$LAB/client/control" ]]; then
    python3 - "$LAB/client/control" <<'PY'
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sys.argv[1])
s.sendall(b"stop\n")
s.close()
PY
fi

if [[ -f "$LAB/client/pid" ]]; then
    pid=$(cat "$LAB/client/pid")
    for _ in $(seq 50); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
    fi
fi

rm -f "$LAB/client/control" "$LAB/client/pid"
echo "[client] stopped"
