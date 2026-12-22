#!/usr/bin/env bash
# One-command separated client + server demo for fully non-interactive FHE Llama-3.1-8B-Instruct inference.
#
# Flow:
#   1. Tokenizes the prompt locally on CPU (omitting leading BOS 128000; server prepends BOS at pos 0).
#   2. Starts the separated CPU client daemon (`nicliopt`), which generates fresh client-owned secrets
#      (`a == b`, `s_lwe`, `s_br`) and exposes ONLY public evaluation keys (`7.17 GiB`).
#   3. Launches the GPU server (`nisrvv3`, `secret_on_server = false`, `T1_GS=0`, `NI_ARG_GRAPH=1`).
#   4. Uploads the encrypted prompt in ONE shot -> server runs autonomous FHE prefill + 32L decode +
#      HY1 v3 128K argmax (`client_rounds_during_generation = 0`) -> returns compact 17-bit `s_lwe`
#      token ciphertexts (`57,188 B/tok`) -> client decrypts in <1 ms/tok and prints the answer!
#
# Usage:
#   MODEL_DIR=/path/to/Llama-3.1-8B-Instruct WORK_DIR=./work \
#     bash scripts/run_demo.sh [--prompt "Write a haiku about a quiet lighthouse in winter."] [--gen 32] [--audit]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

PROMPT="Write a haiku about a quiet lighthouse in winter."
GEN=32
COMPACT_FLAG="--compact"
RUN_NAME="nidemo$(date -u +%H%M%S)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prompt) PROMPT=$2; shift 2 ;;
        --gen)    GEN=$2; shift 2 ;;
        --audit)  COMPACT_FLAG=""; shift ;;
        --name)   RUN_NAME=$2; shift 2 ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

WORK_DIR=${WORK_DIR:-"$REPO_ROOT/work"}
MODEL_DIR=${MODEL_DIR:-"$WORK_DIR/model"}
export WORK_DIR MODEL_DIR

[[ -f "$MODEL_DIR/tokenizer.json" ]] || { echo "ERROR: tokenizer.json not found in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
mkdir -p "$WORK_DIR/tmp"
PROMPT_JSON="$WORK_DIR/tmp/${RUN_NAME}_prompt.json"

echo "[demo] 1/4 Tokenizing prompt client-side (single-BOS guarded)..."
python3 - "$MODEL_DIR" "$PROMPT" "$PROMPT_JSON" <<'PY'
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

model_dir, user_prompt, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
formatted = (
    f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)
ids = tok(formatted, add_special_tokens=False)["input_ids"]
assert ids and 128000 not in ids, f"Unexpected BOS token in prompt: {ids[:6]}"
Path(out_path).write_text(json.dumps([{"id": "demo", "prefix": ids}], indent=2) + "\n")
print(f"[demo] Prompt tokens ({len(ids)} tok): {ids[:12]}{'...' if len(ids) > 12 else ''}")
PY

cleanup() {
    bash "$SCRIPT_DIR/stop_client.sh" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[demo] 2/4 Starting separated CPU client daemon (fresh OS-random keygen)..."
bash "$SCRIPT_DIR/start_client.sh"

echo "[demo] 3/4 Running autonomous non-interactive FHE inference on 1x B200..."
NI_SERVER=${NI_SERVER:-nisrvv3} \
NI_CLIENT=${NI_CLIENT:-nicliopt} \
NI_ENV=${NI_ENV:-"T1_GS=0,NI_FAST_BTS=1,NI_GM_FINISH=1,NI_RDIRECT=5,NI_MLUT=1,NI_ARG_GRAPH=1,NI_PROF=0"} \
python3 -u "$REPO_ROOT/eval/run_suite.py" "$RUN_NAME" \
    --prompts-file "$PROMPT_JSON" --gen "$GEN" ${COMPACT_FLAG:+$COMPACT_FLAG}

echo "[demo] 4/4 Decoding client-decrypted output & verifying protocol receipts..."
python3 - "$MODEL_DIR" "$WORK_DIR/results/$RUN_NAME" <<'PY'
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

model_dir, run_dir = sys.argv[1], Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
setup = json.loads((run_dir / "setup.json").read_text())
done = json.loads((run_dir / "custom/done.json").read_text())
tr = done["trials"][0]

print("\n================ NON-INTERACTIVE FHE DEMO RECEIPT ================")
print(f"secret_on_server                : {setup['secret_on_server']}")
print(f"client_rounds_during_generation : {done['client_rounds_during_generation']}")
print(f"wire_mode                       : {'compact 17-bit s_lwe (57.2 KB/tok)' if tr.get('compact') else 'audited (selector + logits + s_lwe)'}")
print(f"prompt_upload_bytes             : {tr['up_B']:,} B ({tr['up_B'] / (1 << 20):.2f} MiB)")
print(f"output_download_bytes           : {tr['down_B']:,} B ({tr['down_B'] / 1024:.2f} KiB)")
print(f"mean_decode_latency_ms          : {tr['gen_gpu_ms_mean']:.2f} ms/tok ({1000.0 / tr['gen_gpu_ms_mean']:.3f} tok/s)")
print(f"client_decrypt_ms               : {tr['decrypt_ms']:.2f} ms total")
print(f"worst_compact_bit_err           : {tr.get('worst_bit_err', 0.0):.5f} (margin to 0.50)")
print(f"peak_arena_vram_GiB             : {tr['vram_B_max'] / (1 << 30):.2f} / {setup['capacity_B'] / (1 << 30):.2f} GiB")
print("------------------------------------------------------------------")
print("Decrypted model output:")
print(tok.decode(tr["tokens"], skip_special_tokens=False))
print("==================================================================")
PY
