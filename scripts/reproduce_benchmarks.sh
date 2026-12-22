#!/usr/bin/env bash
# Reproduce all verified non-interactive benchmarks on 1x NVIDIA B200.
#
# Targets:
#   v3       - Headline nonint_e2e_v3 suite (1.057 tok/s compact + audited nic32longP128, ni32fresh, ni32longP128)
#   tie6a    - Step 6A 695-row tie-safety regression check (adv_rows + f32_logits + real_logits_f16)
#   suite6c  - Step 6C 655-token diverse12 + 128-in/128-out + ctx=512 suite
#   large    - Inspect or hook into the large-scale 200-prompt x 128-tok (25,600 tok) FP64/BF16/poly eval
#              under $LARGE_EVAL_DIR (default: $WORK_DIR/results/nonint_eval_large)
#   all      - Run v3 + tie6a + suite6c + large status check
#
# Usage:
#   WORK_DIR=./work MODEL_DIR=/path/to/Llama-3.1-8B-Instruct bash scripts/reproduce_benchmarks.sh [v3|tie6a|suite6c|large|all] [--dry-run]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

TARGET=${1:-v3}
DRY_RUN=0
for arg in "$@"; do
    [[ "$arg" == "--dry-run" ]] && DRY_RUN=1
done

WORK_DIR=${WORK_DIR:-"$REPO_ROOT/work"}
BIN_DIR=${BIN_DIR:-"$WORK_DIR/bin"}
MODEL_DIR=${MODEL_DIR:-"$WORK_DIR/model"}
LOGITS_DIR=${LOGITS_DIR:-"$WORK_DIR/logits"}
LARGE_EVAL_DIR=${LARGE_EVAL_DIR:-"$WORK_DIR/results/nonint_eval_large"}
GPU_LOCK=${GPU_LOCK:-/tmp/b200_gpu.lock}

V3_ENV="T1_GS=0,NI_FAST_BTS=1,NI_GM_FINISH=1,NI_RDIRECT=5,NI_MLUT=1,NI_ARG_GRAPH=1,NI_PROF=0"

run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[dry-run] %q' "$1"
        shift
        for a in "$@"; do printf ' %q' "$a"; done
        printf '\n'
    else
        "$@"
    fi
}

run_v3() {
    echo "=== [1] Reproducing nonint_e2e_v3 (1.057 tok/s steady compact, T1_GS=0, edges[3] CUDA graph) ==="
    run_cmd bash "$SCRIPT_DIR/start_client.sh"
    run_cmd flock "$GPU_LOCK" env \
        WORK_DIR="$WORK_DIR" BIN_DIR="$BIN_DIR" \
        NI_SERVER=nisrvv3 NI_CLIENT=nicliopt NI_ENV="$V3_ENV" \
        python3 -u "$REPO_ROOT/eval/run_suite.py" nie2ev3 \
            nic32longP128 ni32fresh ni32longP128
    for s in ni32fresh ni32longP128; do
        run_cmd flock "$GPU_LOCK" env WORK_DIR="$WORK_DIR" MODEL_DIR="$MODEL_DIR" \
            python3 -u "$REPO_ROOT/eval/ni_eval.py" "nie2ev3/$s"
    done
    run_cmd bash "$SCRIPT_DIR/stop_client.sh"
}

run_tie6a() {
    echo "=== [2] Reproducing Step 6A 695-row tie-safety regression (pc-check argmax --server-mode) ==="
    local pccheck=${PC_CHECK_BIN:-"$WORK_DIR/build/target_srv/release/pc-check"}
    for f in adv_rows.f32 f32_logits.f32 real_logits_f16.f32; do
        run_cmd flock "$GPU_LOCK" "$pccheck" argmax --server-mode --rows "$LOGITS_DIR/$f"
    done
}

run_suite6c() {
    echo "=== [3] Reproducing Step 6C 655-token diverse12 + 128->128 + ctx=512 suite ==="
    run_cmd python3 "$REPO_ROOT/eval/make_diverse12.py" \
        --model-dir "$MODEL_DIR" --output "$WORK_DIR/prompts/diverse12.json"
    run_cmd bash "$SCRIPT_DIR/start_client.sh"
    run_cmd flock "$GPU_LOCK" env \
        WORK_DIR="$WORK_DIR" BIN_DIR="$BIN_DIR" \
        NI_SERVER=nisrvv3 NI_CLIENT=nicliopt NI_ENV="$V3_ENV" \
        python3 -u "$REPO_ROOT/eval/run_suite.py" ni6cfull \
            nic32longP128 ni32diverse12 ni128longP128 ni111long
    for s in ni32diverse12 ni128longP128 ni111long; do
        run_cmd flock "$GPU_LOCK" env WORK_DIR="$WORK_DIR" MODEL_DIR="$MODEL_DIR" \
            python3 -u "$REPO_ROOT/eval/ni_eval.py" "ni6cfull/$s"
    done
    run_cmd bash "$SCRIPT_DIR/stop_client.sh"
}

check_large_eval() {
    echo "=== [4] Large-Scale FP64/BF16/Poly Evaluation Hook (200 prompts x 128 tok = 25,600 tok) ==="
    local agg="$LARGE_EVAL_DIR/aggregate.json"
    if [[ -f "$agg" ]]; then
        python3 - "$agg" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
print(json.dumps(d, indent=2))
PY
    else
        echo "[large] No aggregate receipt found yet at: $agg"
        echo "[large] Expected schema (see BENCHMARKS.md §6): prompts_completed, total_tokens, nonfinite,"
        echo "        fp64/bf16/poly disagreement_rate, mismatch_gap_max, kl_mean, steady_decode_ms, worst_purity, worst_bit_err."
    fi
}

case "$TARGET" in
    v3)      run_v3 ;;
    tie6a)   run_tie6a ;;
    suite6c) run_suite6c ;;
    large)   check_large_eval ;;
    all)
        run_v3
        run_tie6a
        run_suite6c
        check_large_eval
        ;;
    *)
        echo "Usage: $0 [v3|tie6a|suite6c|large|all] [--dry-run]" >&2
        exit 2
        ;;
esac
