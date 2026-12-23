# Zero-Shortcut 32-Layer Batched Encrypted Prefill & Single-Process Joint `128 → 32` Handoff

This directory contains the Rust and CUDA sources for Nyx's optimized Milestone 4 continuous 32-layer zero-shortcut batched 128-token encrypted prefill (**`46.86 s` E2E** on 1× NVIDIA B200 at `143.65 GiB` peak VRAM — `1.85×` faster than sequential and faster than Perseus's `54.8 s`) and **single-process in-VRAM homomorphic KV-cache handoff** (`4.07 s` batched `K=16` exact-integer K-lifts + **`7.07 ms`** D2D VRAM handoff, **`0` disk I/O**) directly into the non-interactive decoder (**`80.64 s` total joint `128 → 32`**, **`79 / 79` (100%) verbatim BF16 parity**, `secret_on_server = false`).

## Files

| File | Role |
|---|---|
| `prefill_layer_clean.rs` | Optimized 32-layer zero-shortcut batched 128-token encrypted prefill (`cb = 5` packed StC lifts, `evalmod` angle scaling, early level-drop `SinCBoot(rd=3)`, Layer-31 tok#128-only MLP fast path, final RMSNorm + 128K LM head + 1,536-page GV KV export). |
| `prefill_cf_bridge_v2.cu` | `Orbits(4096, 1, 1)` `d_num = 2` (`178.5 b` `BDGL16` / `174.6 b` `MATZOV`) shared-memory radix-8 `ntt4096_smem` + fused `transpose_split_w` INT8 Tensor Core linear bridge kernels for all 4 projections (`QKV`, `O`, `Gate/Up`, `Down`). |
| `bench_embed_128.cu` | Batched 128-token encrypted 128K one-hot embedding lookup (`1.09 s` on 1× B200). |
| `patch_er_angle.py` | Small helper patching `evalmod` angle scaling (`er_angle`) for `cb = 5` packed StC lifts. |
| `m4_joint/joint_server_m4.rs` | Milestone 4 single-process GPU server orchestrating Phase 1 prefill (`143.65 GiB`) → persistent `9.29 GiB` `VramHandoff` device slab (`9.91 GiB` trough) → Phase 2 decode (`167.93 GiB`, `7.07 ms` D2D inject, `0` disk I/O). |
| `m4_joint/phase1_prefill.rs` | Phase 1 module compiled into the single-process M4 server (batched 32L prefill + `4.07 s` batched `K=16` 504 K-page lifts). |
| `m4_joint/phase2_decode.rs` | Phase 2 module compiled into the single-process M4 server (`nisrvv3` decode loop + `28,643`-node argmax graph + `57,188 B/tok` compact LWE output). |
| `ni_server_m3.rs` / `ni_client_m3.rs` | Shared-secret CPU client (`4.3–4.4 ms` compact LWE decrypt, `0` client rounds) and Milestone 3 two-process reference server. |

See [`../../BENCHMARKS.md`](../../BENCHMARKS.md) (§6) and [`../../paper/nyx.pdf`](../../paper/nyx.pdf) (§6.7) for complete live B200 stage timings, VRAM transitions, and verbatim FP32/BF16 parity receipts across `wiki`, `code`, and `chat`.
