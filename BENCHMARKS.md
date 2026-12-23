# Verified Benchmarks & Ablation Study

Every measurement below was executed directly on **1× NVIDIA B200** (`191.50 GB` HBM3e, `178.34 GiB` CUDA arena cap) running **frozen, unmodified `Meta-Llama-3.1-8B-Instruct`** (`8,030,261,248` parameters) unless explicitly labeled as a published external baseline.

---

## 1. Non-Interactive Engine Evolution (`v1` → `v2` → `v3`)

All three versions run with `0` client round-trips during generation and `secret_on_server = false`:

| Version | Server Configuration | Argmax ms | Steady Decode ms/tok (`tok/s`) | `128 → 32` Output Download | Peak Arena VRAM | TF vs `poly` | Non-finite |
|---|---|---:|---:|---:|---:|---:|---:|
| **`v1`** | 7-stage attn (`T1_GS=1`), 12 argmax lifts, audit wire (`mode 1`) | `472.1 ms` | `1,128.1 ms` (`0.886 tok/s`) | `256.01 MiB` (`160.01 MiB` sel-only) | `165.57 GiB` | `111/111` (`100%`) | `0` |
| **`v2`** | **8-stage attn (`T1_GS=0`)**, resident lifts (`12→8`), direct `tv13`, compact wire (`mode 2`) | `297.4–299.9 ms` | `975.2 ms` (`1.025 tok/s`) compact | **`1.75 MiB`** (`57,188 B/tok`, **`146.2×` smaller**) | `167.14 GiB` | `619/623` (`99.36%`) | `0` |
| **`v3`** (`nisrvv3`) | **8-stage (`T1_GS=0`)** + **`k_l = 2` MLUT** + **`28,643`-node CUDA graph** + compact wire | **`268.9 ms`** (`1.76×` vs `v1`) | **`945.65 ms` (`1.057 tok/s`)** compact / **`948.53 ms`** 25.6K audit | **`1.75 MiB`** (`57,188 B/tok`) | `168.13 GiB` (`167.60` steady) | **`25,476/25,600` (`99.52%`)** | `0` |

### Detailed `v3` Live B200 Receipts (`nie2ev3`, Single Server Session)

| Suite | Shape | Mode | Steady Decode ms/tok (`tok/s`) | Argmax ms | Server Wall | Client Decrypt | Compact Match | TF vs `poly` (KL) | TF vs FP32 (KL) | Worst Purity | Worst Bit Err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nic32longP128`** | `128 → 32` | Compact (`2`, `1.75 MiB`) | **`945.65` (`1.057`)** | `268.9` | `117.11 s` | **`20.82 ms`** (`0.65 ms/tok`) | **`32/32`** | *(same prefix)* | *(same)* | — | `0.01274` |
| **`ni32fresh` T0** (haiku) | `20 → 32` | Audit+Cmp (`3`) | **`948.88` (`1.054`)** | `268.9` | `43.29 s` | `822.6 ms` | **`32/32`** | `32/32` (`0.00038`) | `31/32` (`0.00104`, `Δ=0.171`) | `2.53e-6` | `0.01204` |
| **`ni32fresh` T1** (compiler) | `18 → 32` | Audit+Cmp (`3`) | **`947.01` (`1.056`)** | `268.9` | `41.85 s` | `738.8 ms` | **`32/32`** | `32/32` (`0.00017`) | `31/32` (`0.00031`, `Δ=0.089`) | `2.79e-6` | `0.01086` |
| **`ni32longP128`** | `128 → 32` | Audit+Cmp (`3`) | **`948.61` (`1.054`)** | `268.9` | `118.43 s` | `889.8 ms` | **`32/32`** | `32/32` (`0.00038`) | `30/32` (`0.00288`, `Δ≤0.283`) | `2.32e-6` | `0.01291` |

---

## 2. Tie-Safety Regression (`695` Default / `698` Widened Rows)

Executed live on 1× B200 (`pc-check argmax --server-mode`):

| Dataset | Rows | Exact Max | Within `0.0625` Logits | Worst Purity (`default` / `wide`) | Non-finite | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `adv_rows.f32` (planted 2/3/4/8/16-way exact & near ties) | `150` | `133` / `130` | **`150 / 150` (`100%`)** | `1.96e-6` / `2.29e-6` | `0` | **PASS** |
| `f32_logits.f32` (real FP32 logits, min gap `0.0117`) | `122` | **`122 / 122`** | **`122 / 122` (`100%`)** | `2.22e-6` / `3.16e-6` | `0` | **PASS** |
| `real_logits_f16.f32` (real BF16 logits, incl. 8 exact `0.0` ties) | `423` | **`423 / 423`** | **`423 / 423` (`100%`)** | `2.97e-6` / `2.18e-6` | `0` | **PASS** |
| Replayed `.scalablytyped` failing rows (991, 1020, 1021; widened table) | `3` | **`3 / 3`** | **`3 / 3` (`100%`)** | — / `1.52e-6` | `0` | **PASS** |
| **Total** | **`698`** | **`678 / 695` (def.) · `678 / 698` (wide)** | **`698 / 698` (`100%`)** | **`≤ 3.16e-6`** | **`0`** | **PASS** |

---

## 3. Communication & Wire Breakdown (`128 → 32`)

| Phase | Wire Mode | Exact Bytes | Human Size | Per-Token Rate |
|---|---|---:|---:|---:|
| One-time key setup (`nicliopt` → `nisrvv3`) | All | `7,695,529,455 B` | `7.70 GB` (`7.17 GiB`) | amortized (`0 B/req`) |
| Prompt upload (`128` tok, one shot) | All | `335,585,296 B` | `320.04 MiB` | `2.50 MiB/tok` |
| During autonomous generation | All | **`0 B`** | **`0 B`** | **`0 B/tok`** (`0` rounds) |
| **Output download (`32` tok, one shot)** | **Compact (`mode 2`)** | **`1,836,384 B`** | **`1.75 MiB`** | **`57,188 B/tok`** (`55.85 KiB/tok`) |
| Output download (`32` tok, one shot) | Selector-only CKKS | `167,778,528 B` | `160.01 MiB` | `5.00 MiB/tok` |
| Output download (`32` tok, one shot) | Audited (`mode 3`) | `270,271,840 B` | `257.76 MiB` | `8.05 MiB/tok` |

---

## 4. Multi-Domain & Full-Context Suite (`655` Tokens, `ctx ≤ 512`)

623 audited tokens (`ni32diverse12` across 12 domains + `128→128` + `401→111` at `ctx=512`) + 32 compact-only tokens (`nic32longP128`):

| Reference | Top-1 Match | Disagreement [95% Wilson CI] | Mean KL (Median) | `max Δ` | Notes |
|---|---:|---:|---:|---:|---|
| **Plaintext FP32** | `618 / 623` (`99.20%`) | **`0.80%`** `[0.34, 1.86]` | `1.33e-3` (`1.4e-4`) | `0.2683` | Identical to plaintext BF16 vs FP32 (`5/623 = 0.80%`) |
| **Plaintext BF16** | `615 / 623` (`98.72%`) | `1.28%` `[0.65, 2.51]` | `1.58e-3` (`1.9e-4`) | `0.2500` | 4 of 8 flips are exact `0.0` BF16 ties |
| **Exact `poly`** | `619 / 623` (`99.36%`) | `0.64%` `[0.25, 1.64]` | `2.4e-4` (`3.0e-5`) | `0.0382` | Pure CKKS+TFHE cryptographic noise floor |

---

## 5. Complete 25,600-Token Live FP64 Audit (`wide_25600`, `softplus_wide.txt`)

Executed live on 1× B200 (`nisrvv3`, **8 / 8 chunks = 200 prompts × 128 tokens = 25,600 autonomous tokens** across 7 categories over `31,058 s`, **`0` non-finite, `0` exclusions, `0` argmax glitches**, steady **`948.53 ms/tok` (`1.054 tok/s`)** across `25,584` steady steps, **`25,600 / 25,600` (`100%`) compact LWE bit-exact**, `worst_purity = 4.468×10⁻⁶`, `worst_bit_err = 0.01633`):

### 5.1 Teacher-Forced Fidelity (25,600 Tokens)

| Reference | Disagreements | Rate [95% Wilson CI] | Mean KL | `max Δ` | Gap Histogram (`<0.015` / `0.015–0.05` / `0.05–0.15` / `0.15–0.5` / `≥0.5`) |
|---|---:|---:|---:|---:|---|
| **FHE vs FP64** | `206 / 25,600` | **`0.80%`** `[0.70, 0.92]` | `6.64e-4` | `2.617` | `44 / 54 / 86 / 19 / 3` |
| **FHE vs BF16** | `252 / 25,600` | `0.98%` `[0.87, 1.11]` | `8.64e-4` | `2.750` | `148 / 0 / 79 / 21 / 4` |
| **FHE vs Exact `poly`** | **`124 / 25,600`** | **`0.48%`** `[0.41, 0.58]` | **`1.97e-4`** | **`0.144`** | **`32 / 63 / 29 / 0 / 0`** *(zero glitches)* |
| *Control: `poly` vs FP64* | `158 / 25,600` | `0.62%` `[0.53, 0.72]` | `4.64e-4` | `2.315` | `49 / 52 / 46 / 9 / 2` |
| *Control: BF16 vs FP64* | `178 / 25,600` | `0.70%` `[0.60, 0.80]` | `2.22e-4` | `0.168` | `41 / 64 / 71 / 2 / 0` |

### 5.2 Free-Running 128-Token Generation vs. FP64 (200 Prompts × 128 Tokens)

| System vs FP64 | Exact Token Match | Full 128-Token Verbatim Prompts | Perplexity (vs FP64 `1.2461`) |
|---|---:|---:|---:|
| **Nyx FHE (`nisrvv3` + `softplus_wide.txt`)** | **`17,198 / 25,600` (`67.18%`)** | **`79 / 200` (`39.5%`)** | **`1.2474`** (`+0.0013`) |
| Plaintext BF16 | `16,815 / 25,600` (`65.68%`) | `74 / 200` (`37.0%`) | `1.2452` |

### 5.3 Finite-Domain Discovery & Zero-Cost Fix (`assets/softplus_wide.txt`)
An initial `9,600`-token sweep under the default Chebyshev table (`z ∈ [-15.7, +26.1]`) surfaced 3 large argmax flips (`Δ` up to `65.16`) on a SQL prompt where Llama-3.1's glitch token `82000` (`".scalablytyped"`) hit `z_min = -18.13`, past the default table's `-17.1σ` left cliff. Refitting the startup table (`assets/softplus_wide.txt`: `0.80 · softplus(14t)/14` on `t ∈ [-1.50, +1.30]`, safe coverage `z ∈ [-30.0, +31.6]`, cliff `-31.7σ`) eliminated every glitch at **0.00 ms latency and 0 B VRAM overhead** — verified on `698/698` tie-stress rows, `256/256` verbatim FP64 tokens at `945.58 ms/tok` (`1.058 tok/s`), `10/10` pre-flight bounds across `26,240` FP32 tokens, and the complete **`25,600`-token live sweep** above (including Chunk 4 at `z_min = -19.51`, which achieved `15/25` verbatim 128-token prompts vs BF16's `7/25`).

---

## 6. Continuous 32-Layer Zero-Shortcut Batched 128-Token Prefill & Single-Process Joint `128 → 32` (`src/prefill/`)

Executed live on 1× NVIDIA B200 under one shared client `SecretKey` (`secret_on_server = false`, zero plaintext stand-ins, zero mid-layer or handoff decrypts, `0` client rounds during generation).

### 6.1 32-Layer Batched 128-Token Prefill Breakdown (M2 Baseline vs. M4 Optimized on 1× B200)

| Stage (Summed Over All 32 Layers) | M2 Baseline (`cb=4`) | **M4 Optimized (`cb=5`, `ntt4096_smem`)** | Speedup |
|---|---:|---:|---:|
| `RMSNorm 1 + 2` (64 batched norms) | `1.904 s` | **`1.428 s`** | `1.33×` |
| `CF Linear Bridges` (`Orbits(4096,1,1)`, `d_num = 2`, INT8 Tensor Core) | `7.372 s` | **`6.046 s`** | `1.22×` |
| `Ring-Embedding Lifts` (`K = 16`; `Lift_GU` `21.99 s → 12.59 s`) | `34.778 s` | **`20.310 s`** | **`1.71×`** |
| `RoPE + Extract + CCMM QK^T` | `7.829 s` | **`6.150 s`** | `1.27×` |
| `Causal Softmax` (`deg-7 exp` + `sm_n_sq = 3`) | `3.242 s` | **`2.184 s`** | `1.48×` |
| `CCMM PV + Recombine` (`SinCBoot(rd=3)` + radix-4) | `5.798 s` | **`3.409 s`** | `1.70×` |
| `SwiGLU` (BOS-isolated + Layer-31 tok#128-only fast path) | `2.620 s` | **`2.138 s`** | `1.23×` |
| `GV KV-Cache Export` (`1,536` pages, batched joint K+V) | `4.868 s` | **`3.759 s`** | `1.29×` |
| **Subtotal: 32 Transformer Layers** | `68.410 s` | **`45.423 s`** | **`1.51×`** |
| `+ Final RMSNorm` (`0.012 s`) + `128K LM Head` (`0.332 s`) + `V2 pack` (`0.008 s`) | `68.936 s` | **`45.775 s`** | **`1.51×`** |
| `+ 128-Token Encrypted Embedding Lookup` (`1.089 s`) | `70.025 s` | **`46.863 s` E2E** (`143.65 GiB` peak VRAM) | **`1.49×` (`1.85×` vs seq.)** |

### 6.2 Milestone 4 Single-Process In-VRAM Joint `128-in + 32-out` Live B200 Receipts (`0` Disk I/O)

| Prompt (`128 → 32`) | Exact Prefix vs BF16 / FP32 | Prefill E2E (`Embed + 32L + LM`) | Batched K-Lifts + D2D Inject | 32-Tok Decode (`ms/tok`) | **Single-Process Joint Total** | Compact Wire (`worst_bit_err` / decrypt) |
|---|---|---:|---:|---:|---:|---|
| **`wiki`** | **`32 / 32`** / **`32 / 32`** | `46.87 s` | `4.07 s` + **`7.08 ms`** | `29.69 s` (`948.6`) | **`80.64 s`** | `1.75 MiB` (`0.0113` / `4.30 ms`) |
| **`code`** | **`32 / 32`** / **`32 / 32`** | `46.86 s` | `4.07 s` + **`7.04 ms`** | `29.68 s` (`948.5`) | **`80.64 s`** | `1.75 MiB` (`0.0115` / `4.39 ms`) |
| **`chat`** | **`15 / 15`** (100% to `<\|eot_id\|>`) / `10 / 18` | `46.86 s` | `4.07 s` + **`7.08 ms`** | `29.70 s` (`948.7`) | **`80.65 s`** | `1.75 MiB` (`0.0121` / `4.40 ms`) |

- **Combined parity:** **`79 / 79` (`100.0%`) verbatim BF16 parity** and **`74 / 82` (`90.2%`) exact FP32 prefix** (Tok #129 `KL`: `6.60×10⁻⁸` to `5.38×10⁻⁴`); single-process VRAM `143.65 GiB` (P1) → `9.91 GiB` (`9.29 GiB` persistent `VramHandoff` slab) → `167.93 GiB` (P2); **`0 / 1,632` compact LWE bit errors** (`4.3–4.4 ms` CPU decrypt). *(Prior M3 two-process baseline: `106.28 s` compute / `110.99 s` incl. `4.99 GB` disk I/O, `71/82` FP32 prefix.)*

---

## 7. Step-by-Step Ablation: Upstream Perseus → `nisrvv3`

| Stage | Context | Client Rounds | Wall ms/tok (`tok/s`) | Peak VRAM | Eval Keys | Per-Tok Wire (Up / Down) | Key Change |
|---|---|---:|---:|---:|---:|---:|---|
| Upstream Perseus *(published)* | `ctx=512`, 1× RTX PRO 6000 | `1/tok` | `7,800` / `6,110` (`0.128–0.164`) | `53.2 GiB` | — | — | Published baseline (`arXiv:2611.04488`, different GPU) |
| Initial B200 port (`v6`) | `ctx 2–6`, 1× B200 | `1/tok` | `5,704.9` (`0.175`) | `56.17 GiB` | — | — | Packed keys, public BOS (`9.48 TB` traffic, `214` lifts) |
| Full-context B200 baseline | `ctx 2–512`, 1× B200 | `1/tok` | `4,918.8` (`0.203`) | `157.34 GiB` | — | — | Dense keys, full 512 context |
| Weight cache + runtime graphs | `ctx 2–512` | `1/tok` | `3,366.0` (`0.297`) | `169.00 GiB` | `11.06 GB` | `9.18 MB / 4.20 MB` | Pre-transformed weight cache + `n32sph` CUDA graphs |
| Narrow entry + seeded upload | `ctx 2–512` | `1/tok` | `2,869.5` (`0.348`) | `168.35 GiB` | `10.42 GB` | `2.88 MB / 3.94 MB` | Compact selector/head + seeded upload |
| Subring `R_N → R_D` + 66 lifts | `ctx 2–6` | `1/tok` | `1,362.8` (`0.734`) | — | — | — | `D = 4,096` (`d_num = 2`) projections + `214 → 66` lifts |
| Resident lifts + hoisted rots | `ctx 2–512` | `1/tok` | `1,191.3` (`0.839`) | `119.97 GiB` | `6.96 GB` | `5.24 MB / 3.15 MB` | Resident bootstrapping + direct dot attention |
| Floor-64 attention + single-prime | `ctx 2–512` | `1/tok` | `972.4` (`1.028`) | `128.18 GiB` | `6.96 GB` | `5.24 MB / 3.15 MB` | Bucketed reciprocals + single-prime rescale |
| Batched embed/head + parallel CRT | `ctx 2–512` | `1/tok` | `804.6` (`1.243`) | `151.60 GiB` | `7.19 GB` | `5.24 MB / 3.15 MB` | Precomputed `O` + batched embed/head |
| 8-stage near-lossless decoder | `ctx 2–512` | `1/tok` | `705.3` (`1.418`) | `153.91 GiB` | `7.43 GB` | `5.24 MB / 3.15 MB` | Full 8-stage attention (`KL 0.0037` on WikiText-511) |
| 7-stage decoder *(fidelity trade-off)* | `ctx 2–512` | `1/tok` | `666.1` (`1.501`) | `158.76 GiB` | `7.43 GB` | `2.62 MB / 3.15 MB` | `T1_GS=1` (`3×` higher KL; not used in production) |
| **Nyx `v1`** | `128 → 32` | **`0`** | `1,128.1` (`0.886`) | `165.57 GiB` | `7.70 GB` | `2.50 MiB / 8.00 MiB` | First 0-round E2E (`472.1 ms` argmax, `T1_GS=1`) |
| **Nyx `v2`** | `128 → 32` / `655t` | **`0`** | `975.2` (`1.025`) | `167.14 GiB` | `7.70 GB` | `2.50 MiB /` **`57.2 kB`** | `T1_GS=0` + resident argmax lifts + `tv13` + 17-bit LWE |
| **Nyx `v3` (`nisrvv3`)** | **`128 → 32` / `25.6K`** | **`0`** | **`945.65` (`1.057`)** | **`168.13 GiB`** | **`7.70 GB`** | `2.50 MiB /` **`57.2 kB`** | **`k_l = 2` MLUT + `28,643`-node CUDA graph (`268.9 ms`)** |
| **Nyx Joint M4 (`prefill32` + `v3`)** | **`128 → 32` single-proc.** | **`0`** | **`948.6` (`1.054`)** (**`46.9 s` prefill, `80.6 s` total**) | `143.7` / `167.9 GiB` | **`7.70 GB`** | `2.50 MiB /` **`57.2 kB`** | **32L `cb=5` batched prefill + `7.07 ms` in-VRAM D2D handoff (`79/79` BF16)** |
