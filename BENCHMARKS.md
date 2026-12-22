# Verified Benchmarks & Ablation Study

Every measurement below was executed directly on **1× NVIDIA B200** (`191.50 GB` HBM3e, `178.34 GiB` CUDA arena cap) running **frozen, unmodified `Meta-Llama-3.1-8B-Instruct`** (`8,030,261,248` parameters) unless explicitly labeled as a published external baseline.

---

## 1. Non-Interactive Engine Evolution (`v1` → `v2` → `v3`)

All three versions run with `0` client round-trips during generation and `secret_on_server = false`:

| Version | Server Configuration | Argmax ms | Steady Decode ms/tok (`tok/s`) | `128 → 32` Output Download | Peak Arena VRAM | TF vs `poly` | Non-finite |
|---|---|---:|---:|---:|---:|---:|---:|
| **`v1`** | 7-stage attn (`T1_GS=1`), 12 argmax lifts, audit wire (`mode 1`) | `472.1 ms` | `1,128.1 ms` (`0.886 tok/s`) | `256.01 MiB` (`160.01 MiB` sel-only) | `165.57 GiB` | `111/111` (`100%`) | `0` |
| **`v2`** | **8-stage attn (`T1_GS=0`)**, resident lifts (`12→8`), direct `tv13`, compact wire (`mode 2`) | `297.4–299.9 ms` | `975.2 ms` (`1.025 tok/s`) compact | **`1.75 MiB`** (`57,188 B/tok`, **`146.2×` smaller**) | `167.14 GiB` | `619/623` (`99.36%`) | `0` |
| **`v3`** (`nisrvv3`) | **8-stage (`T1_GS=0`)** + **`k_l = 2` MLUT** + **`28,643`-node CUDA graph** + compact wire | **`268.9 ms`** (`1.76×` vs `v1`) | **`945.65 ms` (`1.057 tok/s`)** compact / **`947.0–948.9 ms`** audit | **`1.75 MiB`** (`57,188 B/tok`) | `168.13 GiB` (`167.60` steady) | **`96/96` (`100%`)** | `0` |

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

623 audited tokens (`ni32diverse12` across 12 domains: chat, Python, Rust, arithmetic, WikiText, Korean, French, JSON, multi-turn + `128→128` + `401→111` at `ctx=512`) + 32 compact-only tokens (`nic32longP128`):

| Reference | Top-1 Match | Disagreement [95% Wilson CI] | Mean KL (Median) | `max Δ` | Notes |
|---|---:|---:|---:|---:|---|
| **Plaintext FP32** | `618 / 623` (`99.20%`) | **`0.80%`** `[0.34, 1.86]` | `1.33e-3` (`1.4e-4`) | `0.2683` | Identical to plaintext BF16 vs FP32 (`5/623 = 0.80%`) |
| **Plaintext BF16** | `615 / 623` (`98.72%`) | `1.28%` `[0.65, 2.51]` | `1.58e-3` (`1.9e-4`) | `0.2500` | 4 of 8 flips are exact `0.0` BF16 ties |
| **Exact `poly`** | `619 / 623` (`99.36%`) | `0.64%` `[0.25, 1.64]` | `2.4e-4` (`3.0e-5`) | `0.0382` | Pure CKKS+TFHE cryptographic noise floor |

- `11/12` short prompts matched FP32 verbatim (`32/32`); `401 → 111` (`ctx=512`) matched `97/111` free-running (`ppl 1.224` vs `1.223`); `655/655` compact LWE bit-exact (`worst_bit_err = 0.01405`); `0` non-finite.

---

## 5. Large-Scale FP64 Audit (`9,600` Tokens) & Finite-Domain Glitch Fix

Executed live on 1× B200 (`nisrvv3`, 75 prompts × 128 tokens = `9,600` autonomous tokens across 7 categories over `11,651 s`, `0` non-finite, `948.99 ms/tok` steady, `9,600/9,600` compact bit-exact, `worst_purity = 4.30×10⁻⁶`, `worst_bit_err = 0.01712`):

| Reference | Disagreements | Rate [95% Wilson CI] | Mean KL | `max Δ` |
|---|---:|---:|---:|---:|
| **FP64 (all)** | `67 / 9,600` | `0.70%` `[0.55, 0.89]` | `6.4e-4` | `65.16` |
| **FP64 (excl. 3 glitch flips)** | **`64 / 9,600`** | **`0.67%`** `[0.52, 0.85]` | `6.4e-4` | **`0.404`** |
| **BF16** | `92 / 9,600` | `0.96%` `[0.78, 1.17]` | `8.5e-4` | `65.25` |
| **Exact `poly`** | `51 / 9,600` | `0.53%` `[0.40, 0.70]` | `1.9e-4` | `65.21` |
| *Control: `poly` vs FP64* | `62 / 9,600` | `0.65%` `[0.50, 0.83]` | `4.5e-4` | `0.404` |
| *Control: BF16 vs FP64* | `55 / 9,600` | `0.57%` `[0.44, 0.74]` | `2.1e-4` | `0.159` |

### Root Cause & Zero-Cost Fix (`assets/softplus_wide.txt`)
All 3 large mismatches (`Δ ≥ 0.5`) occurred on a single SQL prompt (`code_11`): despite pristine FHE server logits (`KL = 2.2×10⁻⁶` vs FP64), Llama-3.1's undertrained glitch token `82000` (`".scalablytyped"`) plunged to standardized logit `z_min = -18.13`, past the default Chebyshev interval's left cliff (`-17.1σ`), causing `P(-18.13)² = 0.564 > 0.30` (exceeding the true top-1 score).

Refitting the startup polynomial table to `0.80 · softplus(14t)/14` on `t ∈ [-1.50, +1.30]` (`assets/softplus_wide.txt`, **0 binary edits, 0.00 ms latency change, 0 B VRAM change**) widens safe coverage to **`z ∈ [-30.0, +31.6]`** (cliff `-31.7σ`) and cuts `P(-18.13)²` to `7.4×10⁻⁸`. Live B200 verification with `NI_SOFTPLUS=assets/softplus_wide.txt`:
- **Tie-safety + replay:** **`698 / 698` (`100%`) PASS** (all 3 failing rows select the exact true token at `0.0000` gap, `purity ≤ 1.52×10⁻⁶`).
- **Live failing prompts (`code_11` + `code_03`, `2 × 128 = 256` tok):** **`256 / 256` (`100%`)** teacher-forced AND free-running verbatim FP64 match (`KL = 0.000424`, `PPL 1.1193` vs `1.1193`, `948.97 ms/tok`; plaintext BF16 scored `184/256 = 71.88%` free-running).
- **Live compact throughput (`nic32longP128`):** **`945.58 ms/tok` (`1.058 tok/s`)**, `32/32` compact bit-exact (`worst_bit_err = 0.01179`).
- **26,240-token FP32 pre-flight (`25,600` diverse + `640` adversarial SQL):** **`10 / 10` circuit bounds PASS** (`z ∈ [-19.51, +24.88]`, adversarial `-23.40`, `|x| ≤ 47.55 < 64.0`, `S_{2,r0} ≤ 1.194 < 4.0`, `S_{2,r5..9} ≤ 0.810 < 1.15`).

---

## 6. Step-by-Step Ablation: Upstream Perseus → `nisrvv3`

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
| **Nyx `v3` (`nisrvv3`)** | **`128 → 32`** | **`0`** | **`945.65` (`1.057`)** | **`168.13 GiB`** | **`7.70 GB`** | `2.50 MiB /` **`57.2 kB`** | **`k_l = 2` MLUT + `28,643`-node CUDA graph (`268.9 ms`)** |

*(Unintegrated single-layer batched-prefill prototype on 1× B200: `878.2 ms/layer` measured core + `130.7 ms/layer` microbench add-on, projecting `~31–33 s` for 32 layers at `114.4 GiB` peak VRAM.)*
