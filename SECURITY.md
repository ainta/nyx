# Security, Key Inventory & Noise-Margin Audit

Nyx enforces strict client–server key separation (`secret_on_server = false`), clears **128-bit Homomorphic Encryption Standard security** across every active evaluation key (with `133.5–261.5 bits` under `MATZOV` on every Nyx-introduced subring and TFHE parameter set), proves **fixed-length execution** against active reaction attacks, and verifies **`> 29×`** discrete output noise margins across `36,478` live B200 tokens.

---

## 1. Per-Client Key Separation & Inventory (`nicliopt` → `nisrvv3`)

All cryptographic secrets (`s` with unified `a == b`, subring secret `s_sub`, TFHE binary LWE secret `s_lwe`, and bootstrapping secret `s_br`) are generated fresh per client from OS entropy (`Prng::from_os()`) inside the isolated CPU client daemon (`nicliopt`).

- **Client-host key synthesis (`NI_KEYS_BIN`):** During startup on the trusted client host, `nicliopt` invokes the local helper (`NI_KEYS_BIN`) to synthesize the subring switching keys (`tmp/cj_cu7.keys`, `tmp/ck_c2.bank`, `tmp/cv/down.keys`, `tmp/dj`). Only **public** evaluation keys are exported into anonymous `memfd` descriptors readable by the GPU server (`nisrvv3`). The server binary links a non-functional decryption stub.
- **Unified CKKS secret (`a == b`):** Embedding lookup, 32-layer decoding, and argmax share one CKKS secret `s`, eliminating `b → a` switching keys.
- **Zero extra CKKS rotation keys:** [`assets/arg_rots.json`](assets/arg_rots.json) verifies all `48` argmax rotations are a strict subset of the decoder's `71` rotation keys (`0` new CKKS rotations).
- **Total public evaluation keys:** **`7,695,529,455 B` (`7.70 GB` / `7.17 GiB`)**, generated once in **`13.97 s`** on 12 CPU threads (`5.8×` smaller than Bel-0's `≈45 GB`).

| Key File | Exact Size (Bytes) | Human Size | Role |
|---|---:|---:|---|
| `tmp/bk` | `4,348,141,943` | `4,348.1 MB` | 75 main CKKS keys (`71` rots + `Relin` + `Conj` + `EncDenseToSparse` + `EncSparseToDense`) |
| `tmp/dj` | `2,566,914,048` | `2,566.9 MB` | Direct first-stage CtS0 weighted rotation table |
| `tmp/ak` | `352,347,542` | `352.3 MB` | 6 lookup keys (`5` rots + `Conj`, strict subset of `bk` under `a == b`; removable) |
| `tmp/tk` | `268,742,370` | `268.7 MB` (`256.3 MiB`) | `pc-tfhe` argmax bundle (`RingSwitch`, `LWE KSK`, `Chain KSK`, `BSK`, `Repack`) |
| `tmp/cv/down.keys` | `113,246,208` | `113.2 MB` | `CV` automorphism bridge `s(X^5) → s(X)` on bottom limbs |
| `tmp/cj_cu7.keys` | `27,262,976` | `27.3 MB` | Subring projection switch keys (`D = 4,096`, `d_num = 2`) |
| `tmp/ck_c2.bank` | `18,874,368` | `18.9 MB` | Subring bank switch keys (`D = 4,096`, `d_num = 2`) |
| **Total** | **`7,695,529,455`** | **`7.70 GB` (`7.17 GiB`)** | **Zero secret keys (`s`, `s_sub`, `s_lwe`, `s_br`) reach the GPU server** |

---

## 2. Full-Stack `malb/lattice-estimator` Security Verification

Every lattice parameter set was verified offline using [`malb/lattice-estimator`](https://github.com/malb/lattice-estimator) via `passagemath 10.8.17` across all three standard cost models: Homomorphic Encryption Standard / `BDGL16` sieving, `MATZOV` dual attack, and asymptotic `ADPS16` Core-SVP. Run [`security/estimate_security.py`](security/estimate_security.py) (see [`security/README.md`](security/README.md)) to reproduce every row below.

- **All active keys clear 128-bit HE-Standard security (`BDGL16 ≥ 129.34 b`)**, and **every Nyx subring and TFHE key clears `MATZOV ≥ 133.54 b`**.
- **Proactive `d_num = 1 → 2` hardening:** Our audit caught and rejected an initial single-digit subring key (`d_num = 1`, `108` bits, `128.5 b` `BDGL16` but `126.9 b` `MATZOV`). Upgrading to `d_num = 2` (`80` bits) raised subring security to **`178.5 b` `BDGL16` / `174.6 b` `MATZOV` / `148.3 b` Core-SVP** at the same `D = 4,096`.

### 2.1 Active Non-Interactive Runtime (`nisrvv3` + `nicliopt`)

| Component | Dimension `n` | Modulus ($\log_2$) | Secret `Xs` | Noise $\sigma$ | `BDGL16` (min, $\beta$) | `MATZOV` (min, $\beta$) | `ADPS16` Core-SVP | HE-Std `≥ 128b` |
|---|---:|---:|---|---:|---:|---:|---:|---|
| **`n32sph` CKKS main ring** (`bk`, `ak`) | `65,536` | `1,730.0` (`51q + 13p`, `≤ 1747`) | Uniform ternary | `3.19` | **`129.34 b`** (`326`) / dual `130.40 b` | HE-Std `≥ 128b` | `95.19 b` | **PASS** |
| **`n32sph` bottom sparse** (`EncD2S`, `dj`) | `65,536` | `307.6` (`q0·P_sp`, `t = 181`) | Sparse ternary `h = 32` | wide-err | **`∞`** (`1753`; MITM `213.16 b`) | **`∞`** | **`∞`** (`1753`) | **PASS** |
| **Subring projections (`d_num = 2`)** (`cj`, `ck`) | `4,096` | `80.0` (`Q = q_A q_B`, `P = p_U`) | Uniform ternary | `3.2` | **`178.49 b`** (`500`) | **`174.64 b`** (`500`) | **`148.34 b`** | **PASS** |
| **`CV` automorphism bridge** (`cv/down`) | `65,536` | bottom limbs `q0..q4` (`≪ 1730`) | Uniform ternary | `3.19` | **`≫ 250 b`** | **`≫ 250 b`** | **`≫ 200 b`** | **PASS** |
| **`pc-tfhe` `LWE` (`KSK` + `cksk`)** | `840` | `28.0` (`p0 = 268,042,241`) | Binary `{0,1}` | `2^-18·p0 ≈ 1022.5` | **`135.88 b`** (`361`) | **`133.54 b`** (`362`) | `114.46 b` | **PASS** |
| **`pc-tfhe` `RingSwitch`** | `2,048` | `28.0` (`p0`) | Uniform ternary | `4.0` | **`261.45 b`** (`787`) | **`254.60 b`** (`791`) | **`241.19 b`** | **PASS** |
| **`pc-tfhe` `BSK` / `GLWE`** | `2,048` | `52.0` (`q_br = q_a q_b`) | Uniform ternary | `18.5` | **`140.82 b`** (`374`) | **`138.63 b`** (`374`) | `111.54 b` | **PASS** |
| **`pc-tfhe` `RepackCols`** | `2,048` | `53.0` (`p0·P`) | Uniform ternary | `1024.0` | **`156.88 b`** (`429`) | **`154.16 b`** (`430`) | **`128.77 b`** | **PASS** |
| **`pc-tfhe` `RepackRing`** | `65,536` | `56.0` (`q0`) | Uniform ternary | `4.0` | **`∞`** (`1753`) | **`∞`** | **`∞`** | **PASS** |
| *Rejected control: subring `d_num = 1`* | `4,096` | `108.0` | Uniform ternary | `3.2` | `128.46 b` (`329`) | *`126.87 b`* (`328`) | `96.94 b` | *Rejected* |

### 2.2 32-Layer Batched-Prefill Components (`src/prefill/`)

| Component | Dimension `n` | Modulus ($\log_2$) | Secret `Xs` | Noise $\sigma$ | `BDGL16` (min) | `MATZOV` (min) | `ADPS16` Core-SVP | Status |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `CCMM` (`q0..q3 · P`) | `8,192` | `140.7` | Uniform ternary | `3.2` | **`208.01 b`** (`598`) | **`202.96 b`** (`598`) | **`176.37 b`** | **PASS** |
| `CCMM` ring-switch (`q0..q3`) | `8,192` | `109.7` | Uniform ternary | `3.2` | **`275.79 b`** (`830`) | **`268.08 b`** (`831`) | **`245.86 b`** | **PASS** |

---

## 3. End-to-End Noise-Margin Verification

| Stage / Decision Boundary | Measured / Model Noise $\sigma$ | Decision Half-Margin | Safety Margin | Empirical Verification |
|---|---:|---:|---:|---|
| **32L 8-stage CKKS noise vs exact `poly`** | Logit RMSE `0.049` (`KL_poly = 1.97×10⁻⁴` over 25,600 tok) | — | — | `0` non-finite across `36,478` live tokens + `698` tie-stress rows |
| **`pc-tfhe` LWE switch (`n_lwe = 840`)** | `σ ≈ 6.0×10⁻³` torus units | `0.05` (`wide_norm` step `0.10`) | **`8.3σ`** (`p_fail ≈ 10⁻¹⁶`) | `0` misclassifications across `698` lab rows + `36,478` live tokens |
| **Direct single-PBS `tv13` (`r = 5..9`)** | `σ ≈ 6.0×10⁻³` input; `3.5×10⁻⁴` output | `S2 ∈ [0.013, 0.64]` (`a ∈ [0.5, 7.5]`) | Bounded (`S2 ≤ 0.810 < 1.15`) | `698 / 698` tie-stress pass + `10 / 10` pre-flight gates (`26,240` tok) |
| **Stage E discrete descent & quarter tournament** | After `2×` cubic polish: `(3.5×10⁻⁴)⁴ ≈ 1.5×10⁻¹⁴` | `0.045` (`f/g`) / `0.125` (quarter) | **`> 7.5σ` / `> 20σ`** | Worst purity `max|e - 1_k| ≤ 4.47×10⁻⁶` across `25,600` tokens (`≤ 3.2×10⁻⁶` on ties); `0` blends |
| **Compact 17-bit `s_lwe` output (`mode 2/3`)** | Measured `worst_bit_err = 0.01633` in 25.6K (`0.01712` overall) | `0.50` (`val > 0.5`) | **`> 29×` worst-case** | **`36,478 / 36,478` (`100.0%`) bit-exact**, `0` bit flips |

---

## 4. Protocol Security Model & Active Reaction-Oracle Analysis

1. **IND-CPA Confidentiality (Single-Party Setting):**
   - Under standard circular security assumptions, Nyx satisfies **IND-CPA** confidentiality when decrypted outputs stay strictly on the client. As in all unflooded CKKS and PEGASUS-style CKKS↔TFHE deployments (Santato & Zanotto, ePrint 2026/285; Li & Micciancio, EUROCRYPT 2021), decrypted outputs must not be shared with an untrusted server (`IND-CPA^D` requires calibrated noise flooding).
   - Fixed-size prompt ciphertexts (`2,621,760 B/tok`), fixed-size output ciphertexts (`57,188 B/tok`), and static CUDA-graph replay eliminate token-length and timing side channels against passive servers (`A1`).
2. **420-Request Early-EOS Reaction Oracle & Fixed-Length Defense:**
   - Against an active server (`A2`), letting a streaming client terminate early upon decrypting end-of-sequence (EOS) leaks the 840-bit binary key `s_lwe` in `≈ 420` requests: the server sets 16 of the 17 LWE ciphertexts to trivial zero-mask EOS bits and the 17th to a scaled `j`-th unit vector testing bit `j` of `s_lwe`, recovering `2` bits per request in expectation.
   - Nyx eliminates this oracle by design: the server always runs all `g` requested decode steps and the client truncates at EOS strictly locally.
3. **Hardening Note for Persistent Clients Facing `A2`:**
   - Because 17 bits address `131,072` values (`> 128,256`), `src/client/ni_client_opt.rs` checks `assert!(tok < 128256, ...)` in compact mode; because exiting destroys the in-memory secret key, an active server can probe at most one bit per key set. Converting this check to a non-crashing local error closes the residual channel completely.
4. **Scope:**
   - The server observes public metadata `(p, g)`, evaluation-key sizes, and timing; position 0 holds Llama-3.1's fixed public BOS token (`128000`). Computational integrity (verifiable FHE) is orthogonal and outside scope; remote deployments should isolate `nicliopt` on a separate trusted host over authenticated TLS.
