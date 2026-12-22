# Attribution & Upstream Diff Summary

Nyx builds on top of the open-source **Perseus** homomorphic inference runtime and Meta's frozen **Llama-3.1-8B-Instruct** weights. Every upstream dependency and every addition in this repository is accounted for below.

---

## 1. Upstream Perseus Credit

- **Project:** [Perseus — A Full-Stack System for Homomorphic Model Inference](https://github.com/gladia-research-group/perseus)
- **Authors:** Alessandro Zirilli, Davide Marincione, Evgenios M. Kornaropoulos, Giuseppe Ateniese, Emanuele Rodolà
- **Paper:** [arXiv:2611.04488](https://arxiv.org/abs/2611.04488)
- **License:** Business Source License 1.1 (`BUSL-1.1`; converts to `GPL-2.0` on `2030-08-18`; see [`LICENSE-NOTES.md`](LICENSE-NOTES.md))
- **Upstream base:** Perseus workspace `v0.1.0` (`n32sph` CKKS chain, in-kernel ChaCha12 key-switching mask regeneration, `StcFirst` bootstrapping planner, complex Cachemir KV packing, and `pc-tfhe` / `pc-gpu` CKKS↔TFHE programmable bootstrapping).

---

## 2. Summary of Additions in Nyx

### A. Minimal Upstream Crate Patches (`src/patches/`)
1. **`crates/pc-tfhe` (`pc_tfhe_ser.patch`, `+1,152` lines):**
   - Adds `crates/pc-tfhe/src/ser.rs` (`Switcher::save` / `Switcher::load`, magic `"PCTFHESW"`) so the separated CPU client serializes the `256.3 MiB` `tmp/tk` TFHE evaluation key bundle without exposing secret keys (`s_sub`, `s_lwe`, `s_br`).
2. **`crates/pc-gpu/src/tfhe.rs` (`pc_gpu_tfhe.patch` / `patch_tfhe_lwe.py`, `+55` lines):**
   - Adds `lwe_lin_c`, `lwe_pbs`, CUDA-graph-safe `native_ks_out` (`s_br → s_lwe`), `download_lwe`, and `native_to_lwe` for direct single-PBS normalization and compact 17-bit encrypted output extraction.

### B. Non-Interactive Server, Client & CUDA Extensions (`src/server/`, `src/client/`)
1. **`src/server/ni_server_opt.rs` (`nisrvv3`):**
   - Integrates the tie-safe hybrid CKKS/TFHE 128,256-way argmax directly into the 32-layer subring-factored (`D = 4,096`, `d_num = 2`), 66-lift B200 FHE decoder (`0` client round-trips, `secret_on_server = false`).
   - Enforces full 8-stage attention (`T1_GS=0`), resident bootstrapping lifts (`12 → 8` argmax lifts with pointer-safe spare buffer), direct single-PBS normalization (`NI_RDIRECT=5`), `k_l = 2` multi-LUT PBS (`NI_MLUT=1`), zero-key-overhead 17-bit `s_lwe` compact output (`mode 2`: `57,188 B/tok`; `mode 3`: audited), and full `28,643`-node CUDA graph capture (`NI_ARG_GRAPH=1`, `268.9 ms` argmax).
2. **`src/server/{hs_opt.cu, gs_lift.cu, gs_write.cu}` (`libt1hs_opt.so`):**
   - Runtime `T1_GS=0/1` attention table generation and portable `NI_TABLES_DIR` lookup.
3. **`src/client/ni_client_opt.rs` (`nicliopt`):**
   - Generates fresh OS-random client secrets (`a == b`, `s_sub`, `s_lwe`, `s_br`), exports public evaluation keys (`7.70 GB` total) via anonymous `memfd`s, uploads encrypted prompts in one shot, and decrypts compact 17-bit `s_lwe` token IDs in `0.65 ms/tok`.

### C. Required Predecessor Decoder Components (`PERSEUS_DIR` & `LIB_DIR`)
- `nisrvv3` links against our B200 `t1fi` interactive decoder fork (`--features pc-gpu/t1fi`) and 11 companion shared libraries under `LIB_DIR` (`lib{edge,fullmask,dj,cq,t1cn,t1bcast,t1out,t1gm,t1writer,t1both,t1frame}.so`), plus the client-side subring keygen helper `NI_KEYS_BIN` and pre-exported public tables (`NI_PLANS_DIR`, `NI_TABLES_DIR`, `NI_EDGES_DIR`). See [`src/patches/README.md`](src/patches/README.md) for the complete inventory.

---

## 3. External Models, Tools & References

- **Model weights:** Frozen `Meta-Llama-3.1-8B-Instruct` (`NousResearch/Meta-Llama-3.1-8B-Instruct`, Meta Llama 3.1 Community License).
- **Security estimator:** [`malb/lattice-estimator`](https://github.com/malb/lattice-estimator) (LGPL-3.0) via `passagemath 10.8.17`.
- **IND-CPA^D cryptanalysis:** Santato & Zanotto, IACR ePrint **2026/285**; Li & Micciancio, EUROCRYPT 2021; Bian et al., CCS 2026.
- **Comparison systems:** Perseus (`arXiv:2611.04488`), Belfort Bel-0 (2026), CutMax (`arXiv:2505.23920`), NEXUS (NDSS 2025).
