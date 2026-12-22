# Upstream Perseus Patches & Build Integration Notes

This release builds on top of the open-source [Perseus](https://github.com/gladia-research-group/perseus) Rust/CUDA FHE runtime (`arXiv:2611.04488`, licensed under BUSL-1.1). Because we do not redistribute upstream Perseus sources directly, this directory provides the exact, minimal patches required on top of the Perseus crate tree (`$PERSEUS_DIR`) used by `nisrvv3` and `nicliopt`.

## Patch Inventory

| File | Target Crate / File | Purpose |
|---|---|---|
| [`pc_gpu_tfhe.patch`](pc_gpu_tfhe.patch) | `crates/pc-gpu/src/tfhe.rs` | Adds `lwe_lin_c`, `lwe_pbs` (direct bootstrap on staged `s_lwe` rows), `native_ks_out` (CUDA-graph-safe `s_br → s_lwe` key-switch), `download_lwe` (post-graph compact download), and `native_to_lwe`. |
| [`patch_tfhe_lwe.py`](patch_tfhe_lwe.py) | `crates/pc-gpu/src/tfhe.rs` | Idempotent Python patcher equivalent to `pc_gpu_tfhe.patch` (resilient to surrounding line-number drift). |
| [`pc_tfhe_ser.patch`](pc_tfhe_ser.patch) | `crates/pc-tfhe/src/{lib,lwe,pack,pbs,ser,switch}.rs` | Adds deterministic binary serialization (`Switcher::save` / `Switcher::load`, magic `"PCTFHESW"`) so the separated CPU client (`nicliopt`) generates the `256.3 MiB` `tmp/tk` TFHE evaluation key bundle and hands only public keys to the GPU server (`nisrvv3`). |
| [`make_ni_opt.py`](make_ni_opt.py) | Reference transform | Documents the exact delta from `nonint_e2e_v1` (`ni_server.rs`) to `nonint_e2e_v3` (`ni_server_opt.rs`): `T1_GS=0`, `T1EM_RESIDENT` argmax lifts/finishes, `NI_RDIRECT=5` (`tv13`), `NI_MLUT=1` (`kl=2` `tv6`/`tv7`), compact 17-bit `s_lwe` wire (`mode 2/3`), and `edges[3]` CUDA graph capture (`28,643` nodes). |
| [`make_cli_opt.py`](make_cli_opt.py) | Reference transform | Documents the exact delta from `ni_client.rs` to `ni_client_opt.rs` (`s_lwe` retention + `decode_compact_bits` + modes `2`/`3`). |

## Applying Patches to a Perseus Checkout

```bash
# Option A: Apply unified diffs directly
cd "$PERSEUS_DIR"
patch -p1 < /path/to/nyx/src/patches/pc_tfhe_ser.patch
patch -p1 < /path/to/nyx/src/patches/pc_gpu_tfhe.patch

# Option B: Use the idempotent Python patcher for pc-gpu/src/tfhe.rs
python3 /path/to/nyx/src/patches/patch_tfhe_lwe.py "$PERSEUS_DIR/crates/pc-gpu/src/tfhe.rs"
```

## Required Upstream & Decoder Components Not Bundled Here

In addition to upstream Perseus (`crates/pc-{core,client,cuda,gpu,shadow,tfhe,tools}`), `nisrvv3` links against the B200 decoder optimization layer developed in our earlier interactive decoder work (compiled into `pc-gpu` with `--features pc-gpu/t1fi` plus the companion shared libraries under `$LIB_DIR`):

1. **Custom `libt1hs_opt.so` (bundled in full here!):** Built directly from [`../server/hs_opt.cu`](../server/hs_opt.cu), [`../server/gs_lift.cu`](../server/gs_lift.cu), and [`../server/gs_write.cu`](../server/gs_write.cu) via `scripts/build.sh`.
2. **Decoder companion native libraries (`$LIB_DIR`):** `libedge.so`, `libfullmask.so`, `libdj.so`, `libcq.so`, `libt1cn.so`, `libt1bcast.so`, `libt1out.so`, `libt1gm.so`, `libt1writer.so`, `libt1both.so`, `libt1frame.so` (and the CPU keygen helper `$KEYS_BIN`), along with the public pre-encoded decoder plans (`$NI_PLANS_DIR`: `gm.json`, `share.json`, `gs.json`, `gs_share.json`, `gi.json`, `hs.json`, `tail16.json`), public tables (`$NI_TABLES_DIR`: `gg/{full.f64,static.c128}`, `gv/{query.f64,bos.c128}`), and public first-stage edge files (`$NI_EDGES_DIR`: `first.i128`, `plan.json`).
3. **Why these precompiled/exported tables are separate:** They are generated deterministically from the frozen Meta `Llama-3.1-8B-Instruct` weights (which cannot be redistributed under Meta's license) and the Perseus B200 `t1fi` kernel fork. `scripts/build.sh` checks for all required paths up front and prints exact diagnostics if any prerequisite is missing.

## Engine Protocol v2 (Unvalidated)

[`stream_v2/`](stream_v2/) holds a separate, optional patch against this release's own server and client sources that adds per-step streaming and cancel (wire mode 4). **The server part has never been compiled and neither part has been run on a GPU**; it is not part of any measured result. See [`stream_v2/README.md`](stream_v2/README.md) for the wire delta and the validation checklist.
