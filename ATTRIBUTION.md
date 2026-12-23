# Attribution & Upstream Diff Summary

Nyx builds directly on top of the open-source **Perseus** homomorphic inference runtime (`gladia-research-group/perseus`, commit `d9783ed8`) and Meta's frozen **Llama-3.1-8B-Instruct** weights. Every upstream dependency and every addition in this repository is accounted for below.

---

## 1. Upstream Perseus Credit

- **Project:** [Perseus — A Full-Stack System for Homomorphic Model Inference](https://github.com/gladia-research-group/perseus)
- **Authors:** Alessandro Zirilli, Davide Marincione, Evgenios M. Kornaropoulos, Giuseppe Ateniese, Emanuele Rodolà
- **Paper:** [arXiv:2611.04488](https://arxiv.org/abs/2611.04488)
- **Pinned Base Commit:** `d9783ed81bae6c7dfea8335fb7c16590d51de375`
- **License:** Business Source License 1.1 (`BUSL-1.1`; converts to `GPL-2.0` on `2030-08-18`; see [`LICENSE-NOTES.md`](LICENSE-NOTES.md))

Perseus provides the base 32-bit GPU CKKS runtime, in-kernel ChaCha12 key-switching regeneration, `n32sph` RNS chain, `StcFirst` bootstrap planner, complex Cachemir KV packing, and the `pc-tfhe` / `pc-gpu` CKKS↔TFHE programmable-bootstrapping crates.

---

## 2. Complete Summary of Nyx Additions (All Bundled in This Repo)

### A. Unified Perseus Crate Patches (`src/patches/`)
1. **`perseus_t1fi.patch` (`pc-gpu`, `pc-kernels`, `pc-program`, `pc-cublas`):**
   - Adds the complete B200 `t1fi` decoder acceleration runtime (`pc-gpu/src/bts/t1fi.rs`, resident bootstrapping, hoisted rotations, fused BConv/rescale/NTT kernels, and `--features pc-gpu/t1fi`), accelerating interactive `ctx=512` B200 decoding `7.0×` from `4.92 s/tok` to `0.705 s/tok`.
2. **`pc_tfhe_ser.patch` (`crates/pc-tfhe`, `+1,152` lines):**
   - Adds `crates/pc-tfhe/src/ser.rs` (`Switcher::save` / `Switcher::load`, magic `"PCTFHESW"`) so the separated CPU client serializes the `256.3 MiB` `tmp/tk` TFHE evaluation key bundle without exposing secret keys (`s_sub`, `s_lwe`, `s_br`).
3. **`pc_gpu_tfhe.patch` / `patch_tfhe_lwe.py` (`crates/pc-gpu/src/tfhe.rs`, `+55` lines):**
   - Adds `lwe_lin_c`, `lwe_pbs`, CUDA-graph-safe `native_ks_out` (`s_br → s_lwe`), `download_lwe`, and `native_to_lwe` for direct single-PBS normalization and compact 17-bit encrypted output extraction.

### B. Full Native Decoder Libraries, Keygen & Export Tools (`src/decoder/`, `export/`, `security/`)
- **CPU helpers (`src/decoder/` & `src/decoder/tools/`):** `keys.cpp` (`NI_KEYS_BIN`: subring `d_num = 2` and `CV` key synthesis), `convert.cpp`, `convert_maps.cpp`, `ntt_embank.cpp`, and `hostplan.rs`.
- **11 companion CUDA/C++ libraries:** `edge.cu` (`libedge.so`), `fullmask.cu` (`libfullmask.so`), `dj_wide.cu` (`libdj.so`), `cq_trace.cpp` (`libcq.so`), `t1cn.cu` (`libt1cn.so`), `t1out.cu` (`libt1out.so`), `t1bcast.cu` (`libt1bcast.so`), `t1gm.cu` (`libt1gm.so`), `t1writer.cu` (`libt1writer.so`), `t1both.cu` (`libt1both.so`), and `t1frame.cu` (`libt1frame.so`), plus all required C++/CUDA headers (`src/decoder/include/`, `src/decoder/out_include/`).
- **Weight-free plans, HF exporter & security audit:** `assets/plans/` (runtime schedules + `calib/` + `results/`), `export/export_llama31.py` + `fhe_math.py`, and `security/estimate_security.py`.

### C. Non-Interactive Server, Client & Attention Extensions (`src/server/`, `src/client/`)
1. **`src/server/ni_server_opt.rs` (`nisrvv3`):** Integrates tie-safe hybrid CKKS/TFHE 128,256-way argmax into the 32-layer subring-factored, 66-lift B200 decoder (`0` client rounds, `secret_on_server = false`, `T1_GS=0`, resident argmax lifts, `tv13`, `k_l = 2` MLUT, 17-bit `s_lwe` output, `28,643`-node CUDA graph at `268.9 ms`).
2. **`src/server/{hs_opt.cu, gs_lift.cu, gs_write.cu}` (`libt1hs_opt.so`):** Runtime `T1_GS=0/1` attention table generation and portable `NI_TABLES_DIR` lookup.
3. **`src/client/ni_client_opt.rs` (`nicliopt`):** Isolated CPU client with fresh OS-random keygen (`a == b`, `s_sub`, `s_lwe`, `s_br`), anonymous `memfd` public key export (`7.70 GB`), one-shot prompt upload, and `0.65 ms/tok` compact LWE decryption.

### D. 32-Layer Zero-Shortcut Batched Prefill & Single-Process Joint `128 → 32` Engine (`src/prefill/`)
- **`prefill_layer_clean.rs`, `prefill_cf_bridge_v2.cu`, `bench_embed_128.cu`, `patch_er_angle.py`, `m4_joint/{joint_server_m4,phase1_prefill,phase2_decode}.rs`, `ni_server_m3.rs`, `ni_client_m3.rs`:** Continuous 32-layer zero-shortcut batched 128-token encrypted prefill (`46.86 s` E2E on 1× B200, `Orbits(4096, 1, 1)` `d_num = 2` shared-memory radix-8 `ntt4096` INT8 Tensor Core bridges, `cb = 5` packed StC lifts, `143.65 GiB` peak VRAM) with single-process in-VRAM homomorphic KV-cache handoff (`4.07 s` batched K-lifts + `7.07 ms` D2D copy, `0` disk I/O) directly into `nisrvv3` (`80.64 s` full joint `128 → 32`, `79 / 79` verbatim BF16 parity).

---

## 3. External Models, Tools & References

- **Model weights:** Frozen `Meta-Llama-3.1-8B-Instruct` (`NousResearch/Meta-Llama-3.1-8B-Instruct`, Meta Llama 3.1 Community License).
- **Security estimator:** [`malb/lattice-estimator`](https://github.com/malb/lattice-estimator) (LGPL-3.0) via `passagemath 10.8.17`.
- **IND-CPA^D & reaction-attack cryptanalysis:** Santato & Zanotto, ePrint 2026/285; Li & Micciancio, EUROCRYPT 2021; Bian et al., CCS 2026.
- **Comparison baselines:** Perseus (`arXiv:2611.04488`), Belfort Bel-0 (2026), CutMax (`arXiv:2505.23920`), NEXUS (NDSS 2025).
