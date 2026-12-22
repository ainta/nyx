# Zero-Shortcut 32-Layer Batched Encrypted Prefill & Joint `128 → 32` Handoff

This directory contains the Rust and CUDA sources for Nyx's continuous 32-layer zero-shortcut batched 128-token encrypted prefill (`70.03 s` GPU compute on 1× NVIDIA B200 at `138.2 GiB` peak VRAM) and true zero-decrypt homomorphic KV-cache handoff into the non-interactive decoder (`106.28 s` joint `128 → 32` compute, `1.058 tok/s` decode, `secret_on_server = false`).

## Files

| File | Role |
|---|---|
| `prefill_layer_clean.rs` | Continuous 32-layer zero-shortcut batched 128-token encrypted prefill + final RMSNorm + 32-block 128K LM head + 1,536-page encrypted GV KV-cache export (`PF32HND1` handoff bundle). |
| `prefill_cf_bridge_v2.cu` | `Orbits(4096, 1, 1)` `d_num = 2` (`178.5 b` `BDGL16` / `174.6 b` `MATZOV`) INT8 Tensor Core batched linear bridge CUDA kernels for all 4 transformer projections (`QKV`, `O`, `Gate/Up`, `Down`). |
| `bench_embed_128.cu` | Batched 128-token encrypted 128K one-hot embedding lookup (`1.09 s` on 1× B200). |
| `ni_server_m3.rs` | Joint Milestone-3 GPU server extending `nisrvv3` with homomorphic `PF32HND1` KV-cache ingestion (504 K-page lifts + 1,000 zero-lift V conversions in `7.08 s`) and 32-token autonomous decode (`945.1 ms/tok`). |
| `ni_client_m3.rs` | Joint Milestone-3 CPU client generating one shared client-owned `SecretKey` across batched prefill and non-interactive decode (`0` client rounds during generation, `57,188 B/tok` compact LWE decryption in `7.6 ms`). |

See [`../../BENCHMARKS.md`](../../BENCHMARKS.md) and [`../../paper/nyx.pdf`](../../paper/nyx.pdf) (§6.7) for complete live B200 timings, VRAM footprints, and verbatim FP32/BF16 parity receipts across `wiki`, `code`, and `chat`.
