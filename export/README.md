# Deterministic HF `Llama-3.1-8B-Instruct` Weight-to-Table Exporter

This directory converts a user's local Hugging Face `meta-llama/Llama-3.1-8B-Instruct` checkpoint (which cannot be redistributed under Meta's license) + the bundled weight-free polynomial/schedule plans (`assets/plans/`) into the exact binary table layout consumed by `nisrvv3`, `nicliopt`, and `eval/run_suite.py`.

## What Is Bundled vs. Generated Locally

- **Bundled in `assets/plans/` (`~2.9 MB` total, ZERO Meta weights):**
  - Runtime decoder schedules (`NI_PLANS_DIR`): `gm.json`, `share.json`, `gs.json`, `gs_share.json`, `gi.json`, `hs.json`, `tail16.json`, `fv80n/ft_joint.json`.
  - Pre-calibrated polynomial/norm schedules (`assets/plans/results/`, `assets/plans/calib/`): `gprogram.json` (with FO overlay), `h31mask.json`, `p31.json`, `extra.json`, `edges_plan.json`, `cy_norm.json`, `g30x16.json`, `preset.json`, `native_input.json`, `cn_v26.json`, `ed_tables.json`, `ea_program.json`, `ea896m0c0.json`, `eh_p31.json`, `eh8b3072d31.json`, `em104r31.json`, `fo_patch.json`, `fr_fv80n.json`, `gv_pack.json`, `weighted31_circuit.json`.
- **Generated locally by `export_llama31.py` (~38 GB total on disk, CPU-only):**
  - `stage_base/tmp/ee/`:
    - `d{0..31}.i32` (32 × 256 MiB MLP `down_proj` tables)
    - `g{0,1g,2..31}.i32` (32 × 448 MiB MLP `gate_proj`+`up_proj` tables; layer 1 uses guarded `g1g.i32`)
    - `q{0..30}.i32` (31 × 128 MiB GV-scaled attention QKV tables), `qfront.i32` (128 MiB layer 0 QKV), `q31.i32` (128 MiB identity-shift final norm entry)
    - `o{1..31}.i16` (31 × 32 MiB GV-scaled attention `o_proj` tables), `o0.i16` (32 MiB layer 0 DX `o_proj` table)
    - `m{0..31}.map` + `qfront.map` (NTT Montgomery bridge masks via `convert_maps`, with FO headers already applied to `m0.map`/`m1.map`)
    - `embed.i32`, `normed.i32`, `head.i32` (3 × 2.0 GiB token lookup + final LM head tables)
    - `bos.c64` (128 MiB precomputed public BOS=128000 KV cache via 1-token causal forward pass)
    - `h31masks.c128`, `embank.txt`, `embank.ntt` (1.7 GiB NTT attention mask bank via `ntt_embank`)
    - `sign.f64` (256 KiB), `extra.json` (75 KiB)
  - `stage_base/results/{ee,eh,em}/`: `gprogram.json`, `tables_{0..30}.json`, `h31mask.json`, `p31.json`
  - `tables/` (`NI_TABLES_DIR`): `gg/{full.f64,static.c128}` (213 MiB), `gv/{query.f64,bos.c128}` (8.5 MiB)
  - `edges/` (`NI_EDGES_DIR`): `plan.json` (314 B), `first.i128` (64 MiB model-independent CtS0 matrix via `hostplan`)

Because `q{0..30}.i32` and `o{1..31}.i16` are emitted directly in their final GV-scaled layout and `m0.map`/`m1.map`/`gprogram.json` already include the FO overlay, neither `NI_FO_OVERLAY` nor `NI_ADAPTERS_DIR` (`gv_weights.py`) is needed at runtime.

## Prerequisites & Usage

1. Build the CPU export tools (`convert_maps`, `ntt_embank`, and `hostplan`):
   ```bash
   PERSEUS_DIR=/path/to/perseus WORK_DIR=./work bash scripts/build.sh keys
   PERSEUS_DIR=/path/to/perseus WORK_DIR=./work bash scripts/build.sh hostplan
   ```
2. Run the exporter (CPU-only; needs ~6 GiB host RAM and ~40 GB free disk space):
   ```bash
   python3 export/export_llama31.py \
       --model-dir /path/to/Meta-Llama-3.1-8B-Instruct \
       --out-dir ./work/exported \
       --bin-dir ./work/bin
   ```
3. Point Nyx at the exported directories:
   ```bash
   export NI_PLANS_DIR=$PWD/work/exported/plans
   export NI_TABLES_DIR=$PWD/work/exported/tables
   export NI_EDGES_DIR=$PWD/work/exported/edges
   export NI_STAGE_BASE=$PWD/work/exported/stage_base
   ```

## Verification Status & Honest Caveats

- All mathematical transforms in `fhe_math.py` and `export_llama31.py` are transcribed directly from the verified research scripts that generated the B200 runtime tables (`ee/all_tables.py`, `ee/gtable.py`, `ee/gpre.py`, `eh/mask.py`, `em/bank.py`, `em/reference.py`, `fo/maps.py`, `gv/archive.py`, `gv/quant.py`, `t1full/{pre,pack,program}.py`, `t1next/direct/{full_tables,gv_tables}.py`), and `py_compile` passes cleanly.
- **Byte-for-byte end-to-end verification pending on a clean machine with Llama-3.1-8B-Instruct weights:** Because this staging pass was produced without running heavy CPU/GPU workloads on the active B200 pod, `export_llama31.py` has **not yet** been executed end-to-end against an HF checkpoint to compare SHA-256 hashes against the pod's tables. In particular, check `h31masks.c128` indices `3..6` against `ec/schedule.py::masks()` during clean-room verification (note: `nisrvv3` uses `embank.ntt` for active length-dependent masks and only loads static `h31masks.c128` entries for layer 0 setup).
