# Nyx

**Non-interactive homomorphic inference above 1 token/second for frozen Llama-3.1-8B-Instruct on a single GPU.**

> **Paper:** [`paper/nyx.pdf`](paper/nyx.pdf) — *Nyx: Non-Interactive Homomorphic Inference Above 1 Token/Second for Frozen Llama-3.1-8B-Instruct on a Single GPU* (Sunghyeon Jo, QED)  
> **Research prototype:** Not independently audited for production use; see [`SECURITY.md`](SECURITY.md) and [`LICENSE-NOTES.md`](LICENSE-NOTES.md).

---

## Highlights (Live 1× NVIDIA B200)

| Metric | Measured Result |
|---|---|
| **Model** | Frozen, unmodified `Meta-Llama-3.1-8B-Instruct` (8.03B params, greedy, `ctx ≤ 512`) |
| **Hardware** | Single NVIDIA B200 (`168.13 GiB` peak / `167.60 GiB` steady of `178.34 GiB` arena) |
| **Steady decode latency** | **`945.65 ms/tok` (`1.057 tok/s`)** compact (`676.3 ms` 32L decoder + `268.9 ms` 128K argmax) |
| **Client round-trips during generation** | **`0`** (closed-loop server-side 128,256-way argmax + encrypted embedding lookup) |
| **Per-client evaluation keys** | **`7.70 GB`** (`7.17 GiB`, `13.97 s` CPU keygen, **`0`** extra CKKS rotations for argmax) |
| **Output wire size** | **`57.2 kB/tok`** (`1.75 MiB` for 32 tok, **`146.2×`** smaller than audited wire, `0.65 ms/tok` CPU decrypt) |
| **Cryptographic security** | **`≥ 129.3 bits`** HE-Standard / `BDGL16` (`≥ 133.5 b` `MATZOV` on TFHE & subring; `95.2 b` `ADPS16` Core-SVP caveat; `IND-CPA`, not `IND-CPA^D`) |
| **Fidelity & tie safety** | **`698 / 698`** tie-stress pass (purity `≤ 3.0×10⁻⁶`); **`0.67%`** FP64 disagreement over 9,600 tokens excl. 3 glitch flips (plaintext BF16: `0.57%`); **`256 / 256`** verbatim FP64 after widening the startup Chebyshev table; **`10,686 / 10,686`** compact bit-exact |

---

## Architecture

All secret keys (`s` with unified `a == b`, `s_sub`, `s_lwe`, `s_br`) stay inside the trusted CPU client process (`nicliopt`). The untrusted GPU server (`nisrvv3`) holds only public evaluation keys (`secret_on_server = false`), ingests the encrypted prompt in one shot, runs all 32 transformer layers plus a tie-safe hybrid CKKS/TFHE 128,256-way argmax in a closed loop with zero client interaction, and returns 17 compact binary LWE ciphertexts per generated token.

```mermaid
flowchart LR
    subgraph Client["Trusted CPU Client (all secret keys)"]
        KG["OS-random keygen<br/>s (a=b), s_lwe, s_br"]
        ENC["One-shot prompt encrypt<br/>seeded 5-limb selectors"]
        DEC["Compact LWE decrypt<br/>17 bits/tok (0.65 ms)"]
    end

    subgraph Server["Untrusted GPU Server (1x B200, public keys only)"]
        EMB["Encrypted 128K<br/>embedding lookup"]
        DEC32["32-layer FHE decoder<br/>R_N -> R_D + 66 lifts (676 ms)"]
        ARG["Tie-safe 128K argmax<br/>28,643-node CUDA graph (269 ms)"]
        OUT["Compact output buffer<br/>17 s_lwe bits/tok (57.2 kB)"]

        EMB --> DEC32 -->|"2 logit pages"| ARG
        ARG -->|"crisp one-hot (0 client rounds)"| EMB
        ARG -->|"17 bits"| OUT
    end

    KG -.->|"1. Public eval keys, once (7.70 GB)"| Server
    ENC -->|"2. Encrypted prompt (2.50 MiB/tok)"| EMB
    OUT -->|"3. Compact encrypted token IDs (57.2 kB/tok)"| DEC
```

---

## How Nyx Reaches >1 tok/s on One GPU

Profiling an initial B200 port of Perseus (`5.70 s/tok`, `4.92 s/tok` at `ctx=512`) revealed `4.36M` length-65,536 NTTs and **`9.48 TB`** of logical memory traffic per decode step (`55.8%` in `214` bootstraps, `39.5%` in full-ring dense projections). Nyx resolves these bottlenecks through four algorithmic and systems changes:

| Stage | Key Change | Complexity / Op Reduction | B200 Latency (`ctx=512`) |
|---|---|---|---:|
| Baseline | Perseus B200 port | `214` lifts, `4.36M` NTTs, `9.48 TB` traffic | `4,919 ms` |
| Cached weights + graphs | Pre-transformed weights, seeded entry | Eliminates online weight transforms | `2,870 ms` |
| **Subring projections (`R_N → R_D`)** | Factor batch-1 QKV/O/MLP into `D = 4,096` (`d_num = 2`) with late-conjugation BSGS + `u_0`-elimination | **`0` full-ring rots** in projections; **`25.2×`** MLP speedup (`<4%` of layer cost) | `1,363 ms` |
| **Bootstrap collapse + 8-stage attn** | `214 → 66` lifts/tok, complex-doubled deg-62 attention, floor-64 reciprocals | **`3.2×` fewer bootstraps**, preserves BF16 fidelity | `705 ms` *(interactive)* |
| **Closed-loop hybrid 128K argmax (v1)** | CKKS `softplus²` + 10-round power squaring + TFHE `32³×4` discrete descent | **`0` client rounds**; tie-safe (`purity ≤ 4.3×10⁻⁶`) | `1,128 ms` *(non-int.)* |
| **v2 + v3 lossless argmax** | Resident lifts (`12 → 8`), direct `tv13` PBS, `k_l = 2` MLUT, `28,643`-node CUDA graph, 17-bit LWE wire | `472.1 → 268.9 ms` argmax; `146.2×` smaller wire | **`945.65 ms` (`1.057 tok/s`)** |

See [`BENCHMARKS.md`](BENCHMARKS.md) for the complete 16-row ablation, the `695`/`698`-row tie-safety audit, the `655`-token multi-domain suite, and the `9,600`-token FP64 evaluation plus zero-cost fix (`assets/softplus_wide.txt`) for the Llama-3.1 glitch token `82000` (`".scalablytyped"`).

---

## Comparison Context

| System | Model | Hardware | Prefill (`128t`) | Decode / Argmax | Rounds | Per-Client Keys | Availability |
|---|---|---|---:|---:|---:|---|---|
| Cachemir | Llama-3-8B | 1× A100 | — | `97 s/tok`† | `1/tok` | — | partial |
| Sylph | Llama-3-8B | 8× RTX PRO 6000 | `20 s` | `18 s/tok`† | `1/tok` | — | closed |
| Perseus | Llama-3-8B | 1× RTX PRO 6000 | `54.8 s` | `6.11–7.80 s/tok` | `1/tok` | per client | source avail. |
| Bel-0 | Llama-3.1-8B | 8× B200 | `4.8 s` | `0.59 s/tok` (`1.7 tok/s`) | `0` | shared preview (`≈45 GB`) | closed |
| **Nyx (ours)** | **Llama-3.1-8B** | **1× B200** | `86 s` | **`0.946 s/tok` (`1.057 tok/s`)** | **`0`** | **per client (`7.70 GB`)** | **source avail.** |
| CutMax | 152K argmax | 1× H100 | — | `4.61 s` (continuous) | `0` | — | open |
| **Nyx argmax** | **128K argmax** | **1× B200** | — | **`0.269 s` (tie-safe)** | **`0`** | **`0` extra CKKS rots** | **source avail.** |

*†Composed per-block timings. Bel-0 leads on 8-GPU raw throughput, batched prefill (`4.8 s` vs `86 s`), prompt upload (`≈0.5 MB` vs `320 MiB`), and its `304K`-token fidelity audit; Nyx demonstrates per-client-keyed, zero-round `>1 tok/s` decode on a single B200 with `5.8×` smaller keys.*

---

## Prerequisites & Scope (Upfront)

Reproducing a live GPU build requires external components that cannot be redistributed in this repository:
1. **Upstream Perseus checkout (`PERSEUS_DIR`):** Licensed under `BUSL-1.1` (`arXiv:2611.04488`), with our B200 `t1fi` decoder extensions (`--features pc-gpu/t1fi`), 11 companion shared libraries under `LIB_DIR`, and the client-side keygen helper `NI_KEYS_BIN` (see [`src/patches/README.md`](src/patches/README.md)).
2. **Frozen Meta `Llama-3.1-8B-Instruct` weights (`MODEL_DIR`):** Subject to the Meta Llama 3.1 Community License, plus pre-exported public decoder plans/tables (`NI_PLANS_DIR`, `NI_TABLES_DIR`, `NI_EDGES_DIR`).
3. **Hardware:** Single NVIDIA B200 (`sm_100a`, `≥ 178 GiB` VRAM) with CUDA 12.8+ and Rust 1.80+.

**Current limitations:**
- **Prefill:** Sequential (`≈ 676 ms/prompt tok`, `≈ 86 s` for 128 prompt tokens); prompt upload is `2.50 MiB/tok`.
- **Decoding & context:** Greedy decoding only; context capped at `512` tokens (`p + g + 1 ≤ 512`).
- **Security model:** `IND-CPA` (honest-but-curious confidentiality), **not** `IND-CPA^D` and **not** verifiable/malicious-server integrity. Fixed-length generation (`g` steps, local truncation) is mandatory under `IND-CPA` because early EOS stopping leaks the 840-bit LWE key in `≈ 420` requests (see [`SECURITY.md`](SECURITY.md)).

---

## Quickstart

### 1. Build CUDA kernels, GPU server, and CPU client
```bash
PERSEUS_DIR=/path/to/perseus_t1fi \
WORK_DIR=./work \
bash scripts/build.sh all
```

### 2. Run a separated client–server demo
Pass `NI_SOFTPLUS=assets/softplus_wide.txt` to enable the widened finite-domain Chebyshev table (`z ∈ [-30.0, +31.6]`, zero latency or VRAM overhead):
```bash
MODEL_DIR=/path/to/Llama-3.1-8B-Instruct \
WORK_DIR=./work \
NI_ENV="T1_GS=0,NI_FAST_BTS=1,NI_GM_FINISH=1,NI_RDIRECT=5,NI_MLUT=1,NI_ARG_GRAPH=1,NI_PROF=0,NI_SOFTPLUS=$PWD/assets/softplus_wide.txt" \
bash scripts/run_demo.sh --prompt "Write a haiku about a quiet lighthouse in winter." --gen 32
```

### 3. Reproduce benchmarks & run offline hygiene checks
```bash
# Dry-run or execute verified B200 suites (v3, tie6a, suite6c, large)
WORK_DIR=./work MODEL_DIR=/path/to/Llama-3.1-8B-Instruct \
  bash scripts/reproduce_benchmarks.sh v3 --dry-run

# Offline release audit (runs on any machine, no GPU needed)
python3 scripts/audit_release.py
```

---

## Repository Layout

```text
nyx/
├── paper/                      # Manuscript source, vector figures, and compiled PDF
│   ├── nyx.pdf                 #   12-page paper (Sunghyeon Jo, QED)
│   ├── nyx.tex, s1..s8.tex     #   LaTeX sources + macros_results.tex
│   ├── make_figures.py         #   Reproducible Matplotlib figure generator
│   └── Makefile                #   Build via tectonic (or pdflatex)
├── src/
│   ├── server/                 #   GPU server (ni_server_opt.rs) + CUDA kernels (hs_opt/gs_lift/gs_write.cu)
│   ├── client/                 #   Separated CPU client daemon (ni_client_opt.rs)
│   └── patches/                #   Minimal Perseus patches (pc_tfhe_ser.patch, pc_gpu_tfhe.patch, stream_v2/)
├── assets/
│   ├── softplus.txt            #   Default degree-19 Chebyshev table (z in [-15.7, +26.1])
│   ├── softplus_wide.txt       #   Widened glitch-safe table (z in [-30.0, +31.6], 0 ms overhead)
│   └── arg_rots.json           #   Audited 48 argmax rotation steps (strict subset of 71 decoder rots)
├── eval/                       #   Benchmark launcher (run_suite.py) and FP64/FP32/BF16/poly scorers
├── scripts/                    #   build.sh, start_client.sh, stop_client.sh, run_demo.sh, audit_release.py
├── BENCHMARKS.md               #   Complete live B200 measurements, ablations, and fidelity audits
├── SECURITY.md                 #   128-bit Lattice Estimator audit, noise margins, and reaction-oracle analysis
├── ATTRIBUTION.md              #   Upstream Perseus credit and exact diff inventory
├── LICENSE                     #   Apache License 2.0 (original Nyx additions)
└── LICENSE-NOTES.md            #   Upstream Perseus (BUSL-1.1), Llama-3.1, and estimator license summary
```

---

## Citation

```bibtex
@misc{jo2026nyx,
  title  = {Nyx: Non-Interactive Homomorphic Inference Above 1 Token/Second for Frozen Llama-3.1-8B-Instruct on a Single GPU},
  author = {Sunghyeon Jo},
  institution = {QED},
  year   = {2026}
}
```
