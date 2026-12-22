# Security, Key Inventory & Noise-Margin Audit

> **Research Prototype Disclaimer:** Nyx is a research prototype and has **not** undergone an independent cryptographic security audit or side-channel review. Do not deploy on sensitive production data without reviewing the parameter bounds, trust boundaries, and `IND-CPA` vs. `IND-CPA^D` caveats below.

---

## 1. Client–Server Trust Boundary & Runtime Key Inventory (`nicliopt` → `nisrvv3`)

All cryptographic secrets (`s` with unified `a == b`, subring secret `s_sub`, TFHE binary LWE secret `s_lwe`, and bootstrapping secret `s_br`) are generated fresh from OS entropy (`Prng::from_os()`) inside the separated CPU client daemon (`nicliopt`).

- **Client-host keygen helper (`NI_KEYS_BIN`):** During one-time startup on the trusted client host, `nicliopt` invokes the local helper binary (`NI_KEYS_BIN`) with `s` to synthesize the subring switching keys (`tmp/cj_cu7.keys`, `tmp/ck_c2.bank`, `tmp/cv/down.keys`, `tmp/dj`). Both `nicliopt` and `NI_KEYS_BIN` reside strictly on the trusted client host; only the resulting **public** evaluation keys are exported to anonymous `memfd` descriptors readable by the untrusted GPU server (`nisrvv3`, `secret_on_server = false`). The server binary links a non-functional decryption stub.
- **Unified CKKS secret (`a == b`):** Embedding lookup, 32-layer decoding, and argmax share one CKKS secret `s`, eliminating any `b → a` key-switch key.
- **Zero extra CKKS rotation keys:** [`assets/arg_rots.json`](assets/arg_rots.json) verifies that all `48` rotation steps used by the 128K argmax are a strict subset of the decoder's `71` rotation keys (`0` new CKKS rotations).
- **Total public evaluation keys:** **`7,695,529,455 B` (`7.70 GB` / `7.17 GiB`)**, generated once in **`13.97 s`** on 12 CPU threads.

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

## 2. Full-Stack `malb/lattice-estimator` Security Audit

Every active lattice parameter set was evaluated offline using [`malb/lattice-estimator`](https://github.com/malb/lattice-estimator) via `passagemath 10.8.17` under three standard cost models: Homomorphic Encryption Standard / `BDGL16` sieving, `MATZOV` dual attack, and asymptotic `ADPS16` Core-SVP.

### 2.1 Active Non-Interactive Runtime (`nisrvv3` + `nicliopt`)

| Component | Dimension `n` | Modulus ($\log_2$) | Secret `Xs` | Noise $\sigma$ | `BDGL16` (min, $\beta$) | `MATZOV` (min, $\beta$) | `ADPS16` Core-SVP | HE-Std `≥ 128b` |
|---|---:|---:|---|---:|---:|---:|---:|---|
| **`n32sph` CKKS main ring** (`bk`, `ak`) | `65,536` | `1,730.0` (`51q + 13p`, `≤ 1747`) | Uniform ternary | `3.19` | **`129.34 b`** (`326`) / dual `130.40 b` | HE-Std `≥ 128b` | **`95.19 b`** | **PASS** *(Caveat 1)* |
| **`n32sph` bottom sparse** (`EncD2S`, `dj`) | `65,536` | `307.6` (`q0·P_sp`, `t = 181`) | Sparse ternary `h = 32` | wide-err | **`∞`** (`1753`; MITM `213.16 b`) | **`∞`** | **`∞`** (`1753`) | **PASS** *(Caveat 2)* |
| **Subring projections (`d_num = 2`)** (`cj`, `ck`) | `4,096` | `80.0` (`Q = q_A q_B`, `P = p_U`) | Uniform ternary | `3.2` | **`178.49 b`** (`500`) | **`174.64 b`** (`500`) | `148.34 b` | **PASS** |
| **`CV` automorphism bridge** (`cv/down`) | `65,536` | bottom limbs `q0..q4` (`≪ 1730`) | Uniform ternary | `3.19` | **`≫ 250 b`** | **`≫ 250 b`** | **`≫ 200 b`** | **PASS** |
| **`pc-tfhe` `LWE` (`KSK` + `cksk`)** | `840` | `28.0` (`p0 = 268,042,241`) | Binary `{0,1}` | `2^-18·p0 ≈ 1022.5` | **`135.88 b`** (`361`) | **`133.54 b`** (`362`) | `114.46 b` | **PASS** |
| **`pc-tfhe` `RingSwitch`** | `2,048` | `28.0` (`p0`) | Uniform ternary | `4.0` | **`261.45 b`** (`787`) | **`254.60 b`** (`791`) | `241.19 b` | **PASS** |
| **`pc-tfhe` `BSK` / `GLWE`** | `2,048` | `52.0` (`q_br = q_a q_b`) | Uniform ternary | `18.5` | **`140.82 b`** (`374`) | **`138.63 b`** (`374`) | `111.54 b` | **PASS** |
| **`pc-tfhe` `RepackCols`** | `2,048` | `53.0` (`p0·P`) | Uniform ternary | `1024.0` | **`156.88 b`** (`429`) | **`154.16 b`** (`430`) | `128.77 b` | **PASS** |
| **`pc-tfhe` `RepackRing`** | `65,536` | `56.0` (`q0`) | Uniform ternary | `4.0` | **`∞`** (`1753`) | **`∞`** | **`∞`** | **PASS** |
| *Control (rejected): subring `d_num = 1`* | `4,096` | `108.0` | Uniform ternary | `3.2` | `128.46 b` (`329`) | **`126.87 b`** (`328`) | `96.94 b` | *REJECTED (`MATZOV < 128b`)* |

Upgrading subring projection keys from `d_num = 1` (`108` bits, `126.9 b` `MATZOV`) to `d_num = 2` (`80` bits, `174.6 b` `MATZOV` / `178.5 b` `BDGL16`) was directly motivated by this audit.

### 2.2 Prototype Batched-Prefill Components (Offline Single-Layer Reference)

| Component | Dimension `n` | Modulus ($\log_2$) | Secret `Xs` | Noise $\sigma$ | `BDGL16` (min) | `MATZOV` (min) | `ADPS16` Core-SVP | Status |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `CCMM` (`q0..q3 · P`) | `8,192` | `140.7` | Uniform ternary | `3.2` | **`208.01 b`** (`598`) | **`202.96 b`** (`598`) | `176.37 b` | **PASS** |
| `CCMM` ring-switch (`q0..q3`) | `8,192` | `109.7` | Uniform ternary | `3.2` | **`275.79 b`** (`830`) | **`268.08 b`** (`831`) | `245.86 b` | **PASS** |

---

## 3. End-to-End Noise-Margin Audit

| Stage / Decision Boundary | Measured / Model Noise $\sigma$ | Decision Half-Margin | Safety Margin | Empirical Verification |
|---|---:|---:|---:|---|
| **32L 8-stage CKKS noise vs exact `poly`** | Logit RMSE `0.049` (`KL_poly = 1.9×10⁻⁴` over 9,600 tok) | — | — | `0` non-finite across `10,686` live tokens + `698` tie-stress rows |
| **`pc-tfhe` LWE switch (`n_lwe = 840`)** | `σ ≈ 6.0×10⁻³` torus units | `0.05` (`wide_norm` step `0.10`) | **`8.3σ`** (`p_fail ≈ 10⁻¹⁶`) | `0` misclassifications across `698` lab rows + `10,686` live tokens |
| **Direct single-PBS `tv13` (`r = 5..9`)** | `σ ≈ 6.0×10⁻³` input; `3.5×10⁻⁴` output | `S2 ∈ [0.013, 0.64]` (`a ∈ [0.5, 7.5]`) | Bounded (`S2 ≤ 0.810 < 1.15`) | `698 / 698` tie-stress pass + `10 / 10` pre-flight gates (`26,240` tok) |
| **Stage E discrete descent & quarter tournament** | After `2×` cubic polish: `(3.5×10⁻⁴)⁴ ≈ 1.5×10⁻¹⁴` | `0.045` (`f/g`) / `0.125` (quarter) | **`> 7.5σ` / `> 20σ`** | Worst purity `max|e - 1_k| ≤ 4.30×10⁻⁶` across `9,600` tokens (`≤ 3.0×10⁻⁶` on ties); `0` blends |
| **Compact 17-bit `s_lwe` output (`mode 2/3`)** | Measured `worst_bit_err = 0.01712` (`σ ≈ 0.0035`) | `0.50` (`val > 0.5`) | **`> 29×` worst-case** | **`10,686 / 10,686` (`100.0%`) bit-exact**, `0` bit flips |

---

## 4. Explicit Cryptographic Caveats & Active Reaction-Oracle Analysis

1. **`BDGL16` vs. Asymptotic `ADPS16` Core-SVP:**
   - Every active key meets `≥ 128`-bit security under the Homomorphic Encryption Standard / `BDGL16` model (`min 129.34 b` on Perseus's `n32sph` main ring; `min 133.54 b` `MATZOV` on TFHE & subring).
   - Under the stricter asymptotic **`ADPS16` Core-SVP** lower bound (dropping polynomial/memory overheads), the inherited `n32sph` main ring scores **`95.19 b`** (`pc-tfhe` `BSK`: `111.54 b`, `LWE`: `114.46 b`). Deployments requiring `≥ 128 b` Core-SVP need fewer modulus levels or a larger ring.
2. **Sparse Bottom Secret (`h = 32`):**
   - Inherited from Perseus's `n32sph` sparse-secret encapsulation (`308`-bit bottom modulus, wide-error shift `t = 181`, MITM `213.2 b`). Dense-key subring encapsulation is a drop-in future upgrade.
3. **`IND-CPA`, NOT `IND-CPA^D` (ePrint 2026/285):**
   - Nyx provides **IND-CPA** confidentiality under standard circular security assumptions when decrypted outputs stay strictly on the client.
   - CKKS and PEGASUS-style CKKS↔TFHE switching are **not** `IND-CPA^D` secure (Santato & Zanotto, ePrint 2026/285; Li & Micciancio, EUROCRYPT 2021). Compact 17-bit LWE output reduces passive wire exposure compared to returning continuous CKKS logits, **but does not confer `IND-CPA^D` security**.
4. **Why Fixed-Length Generation Is Cryptographically Mandatory (420-Request EOS Oracle):**
   - Against an active server, allowing a streaming client to terminate generation early upon decrypting an end-of-sequence (EOS) token yields an exact key-recovery oracle over the 840-bit binary key `s_lwe`.
   - For each output token, the server replaces 16 of the 17 LWE ciphertexts with trivial zero-mask ciphertexts decrypting to the corresponding bits of an EOS token ID, and sets the 17th mask to a scaled `j`-th unit vector so that the 17th bit matches EOS iff bit `j` of `s_lwe` equals `1`. Each request learns every key bit up to the first `'1'` (`2` bits in expectation), recovering all `840` bits of `s_lwe` in **`≈ 420` requests** and decrypting every past and future output token for that client.
   - Nyx therefore always executes all `g` requested decode steps and truncates at EOS strictly locally on the client.
5. **Residual Prototype Abort Channel (`nicliopt`):**
   - Seventeen bits index `131,072` values while Llama-3.1 has `128,256` tokens. The current prototype client (`src/client/ni_client_opt.rs`) runs `assert!(tok < 128256, ...)` in compact mode; an active server can test at most one bit per key set by forcing a panic (which destroys the in-memory secret key and requires fresh keygen). Replacing this assertion with a non-crashing local error is required before exposing a persistent client to an active server.
6. **Metadata, Integrity & Isolation:**
   - The server observes prompt length `p`, requested generation length `g`, key sizes, and timing; position 0 holds Llama-3.1's fixed public BOS token (`128000`).
   - No computational integrity / verifiable FHE is provided: an active server can return ciphertexts decrypting to arbitrary tokens.
   - Single-host demos (`scripts/run_demo.sh`) run client and server over a local Unix socket; real deployments must isolate `nicliopt` on a separate trusted host over authenticated TLS.
