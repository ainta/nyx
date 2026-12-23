# Upstream Perseus Patches & Build Integration

Nyx builds directly on top of a **stock upstream [Perseus](https://github.com/gladia-research-group/perseus)** checkout (`arXiv:2611.04488`, licensed under `BUSL-1.1`), pinned to commit **`d9783ed8`** (`d9783ed81bae6c7dfea8335fb7c16590d51de375`). Because upstream Perseus sources are not redistributed here, this directory provides the exact unified patches required to turn stock Perseus into the full Nyx B200 runtime, while [`../decoder/`](../decoder/) bundles the complete C++/CUDA source code for all companion decoder libraries and client keygen helpers.

## Patch Inventory

| File | Target Crates | Purpose |
|---|---|---|
| [`perseus_t1fi.patch`](perseus_t1fi.patch) | `pc-gpu`, `pc-kernels`, `pc-program`, `pc-cublas` | Adds the complete B200 `t1fi` decoder acceleration runtime (`pc-gpu/src/bts/t1fi.rs`, resident bootstrapping, hoisted rotations, fused BConv/rescale/NTT kernels, `--features pc-gpu/t1fi`) cleanly on top of stock Perseus `d9783ed8`. |
| [`pc_tfhe_ser.patch`](pc_tfhe_ser.patch) | `crates/pc-tfhe/src/{lib,lwe,pack,pbs,ser,switch}.rs` | Adds deterministic binary serialization (`Switcher::save` / `Switcher::load`, magic `"PCTFHESW"`) so the CPU client (`nicliopt`) generates the `256.3 MiB` `tmp/tk` TFHE evaluation key bundle and exports only public keys to the GPU server. |
| [`pc_gpu_tfhe.patch`](pc_gpu_tfhe.patch) | `crates/pc-gpu/src/tfhe.rs` | Adds `lwe_lin_c`, `lwe_pbs`, CUDA-graph-safe `native_ks_out` (`s_br → s_lwe`), `download_lwe`, and `native_to_lwe` for direct single-PBS normalization and compact 17-bit LWE output. |
| [`patch_tfhe_lwe.py`](patch_tfhe_lwe.py) | `crates/pc-gpu/src/tfhe.rs` | Idempotent Python equivalent of `pc_gpu_tfhe.patch`. |
| [`make_ni_opt.py`](make_ni_opt.py) / [`make_cli_opt.py`](make_cli_opt.py) | Reference transforms | Document the exact delta from Nyx `v1` to `v3` (`T1_GS=0`, resident argmax lifts, `tv13`, `k_l = 2` MLUT, compact 17-bit wire, `28,643`-node CUDA graph). |

## Applying Manually (Automated by `scripts/build.sh`)

```bash
git clone https://github.com/gladia-research-group/perseus.git "$PERSEUS_DIR"
git -C "$PERSEUS_DIR" checkout d9783ed81bae6c7dfea8335fb7c16590d51de375

# Automated end-to-end build (mirrors PERSEUS_DIR read-only, applies all patches, compiles all 12 libs + binaries)
PERSEUS_DIR="$PERSEUS_DIR" WORK_DIR=./work bash scripts/build.sh all
```

Or apply the patches directly to a Perseus tree:

```bash
cd "$PERSEUS_DIR"
patch -p1 < /path/to/nyx/src/patches/perseus_t1fi.patch
patch -p1 < /path/to/nyx/src/patches/pc_tfhe_ser.patch
python3 /path/to/nyx/src/patches/patch_tfhe_lwe.py "$PERSEUS_DIR/crates/pc-gpu/src/tfhe.rs"
```

## Bundled Native Decoder Libraries (`src/decoder/` & `src/server/`)

`scripts/build.sh` compiles every native dependency directly from bundled C++/CUDA/Rust source:
- **CPU client keygen & export helpers (`$BIN_DIR/`):** `keys` ([`../decoder/keys.cpp`](../decoder/keys.cpp)), `convert` ([`../decoder/convert.cpp`](../decoder/convert.cpp)), `convert_maps` ([`../decoder/tools/convert_maps.cpp`](../decoder/tools/convert_maps.cpp)), `ntt_embank` ([`../decoder/tools/ntt_embank.cpp`](../decoder/tools/ntt_embank.cpp)), and `hostplan` ([`../decoder/tools/hostplan.rs`](../decoder/tools/hostplan.rs)).
- **All 12 CUDA/C++ shared libraries (`$LIB_DIR/`):** `libt1hs_opt.so` ([`../server/`](../server/)), `libedge.so`, `libfullmask.so`, `libdj.so`, `libcq.so` (CUPTI or automatic no-op fallback), `libt1cn.so`, `libt1out.so`, `libt1bcast.so`, `libt1gm.so`, `libt1writer.so`, `libt1both.so`, and `libt1frame.so` ([`../decoder/`](../decoder/)).
- **Weight-free schedules, HF exporter & security audit:** [`../../assets/plans/`](../../assets/plans/), [`../../export/export_llama31.py`](../../export/export_llama31.py) (generates all runtime binary tables locally from a user's frozen Meta `Llama-3.1-8B-Instruct` checkpoint), and [`../../security/estimate_security.py`](../../security/estimate_security.py).

Only a stock upstream Perseus checkout (`d9783ed8`, `BUSL-1.1`) and frozen Meta `Llama-3.1-8B-Instruct` weights (`MODEL_DIR`) are supplied externally.

## Optional Engine Protocol v2 (`stream_v2/`)

[`stream_v2/`](stream_v2/) contains an optional patch adding per-step streaming and cancellation (wire mode 4) on top of `ni_server_opt.rs` and `ni_client_opt.rs`. It is kept separate from the production `v3` binary and has not been benchmarked on GPU; see [`stream_v2/README.md`](stream_v2/README.md).
