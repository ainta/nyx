# Nyx

**The first single-GPU, zero-round homomorphic inference engine to exceed 1 token/second on frozen Llama-3.1-8B-Instruct with per-client keys, 128-bit security, and full 32-layer batched encrypted prefill.**

**Paper:** [`paper/nyx.pdf`](paper/nyx.pdf) · [arXiv:2612.41522](https://arxiv.org/abs/2612.41522) — *Nyx: Sub-Second Non-Interactive Homomorphic LLM Inference on a Single GPU* (Sunghyeon Jo, QED)

**Project site:** [ainta.org/nyx](https://ainta.org/nyx/) · [GitHub](https://github.com/ainta/nyx) · [Bel-0 Comparison](docs/comparisons/bel0.md) · [Model Portability](docs/model_extensibility.md)

---

## Highlights (Live 1× NVIDIA B200)

| Metric | Measured Result |
|---|---|
| **Model** | Frozen, unmodified `Meta-Llama-3.1-8B-Instruct` (8.03B params, greedy, `ctx ≤ 512`) |
| **Hardware** | Single NVIDIA B200 (`168.13 GiB` peak decode / `143.65 GiB` peak 32L batched prefill) |
| **Steady decode latency** | **`945.65 ms/tok` (`1.057 tok/s`)** compact (`676.3 ms` 32L decoder + `268.9 ms` 128K argmax) |
| **32-layer batched 128-tok prefill** | **`46.86 s` E2E** (`45.78 s` 32L+LM compute + `1.09 s` embed; **`1.85×`** faster than `86.7 s` seq.; faster than Perseus's `54.8 s`) |
| **Single-process joint `128 → 32`** | **`80.64 s` total** (`7.07 ms` D2D VRAM handoff, `0` disk I/O; **`79 / 79` (100%) verbatim BF16 parity** & `74 / 82` FP32 across `wiki`, `code`, `chat`) |
| **Speedup vs. Perseus on 1× B200** | **`7.0×`** interactive (`4.92 s → 0.705 s`) · **`5.2×`** end-to-end non-interactive (`4.92 s → 0.946 s`) |
| **Client round-trips during generation** | **`0`** (closed-loop server-side 128,256-way argmax + encrypted embedding lookup) |
| **128K encrypted argmax** | **`268.9 ms`** (`17.1×` faster than CutMax, deterministic tie-breaking, `0` extra CKKS rotations) |
| **Per-client evaluation keys** | **`7.70 GB`** (`7.17 GiB`, `13.97 s` CPU keygen, `5.8×` smaller than Bel-0) |
| **Output wire size** | **`57.2 kB/tok`** (`1.75 MiB` for 32 tok, **`146.2×`** smaller than audited wire, `0.65 ms/tok` CPU decrypt) |
| **Cryptographic security** | **`128-bit` HE-Standard** (`BDGL16 ≥ 129.3 b`, `MATZOV ≥ 133.5 b` on all TFHE & subring keys; `174.6 b` `MATZOV` on `d_num = 2` subring; fixed-length reaction-free `IND-CPA`) |
| **25,600-token live FP64 audit** | **`0` glitches, `0` non-finite** (`0.80%` TF dis. vs. BF16's `0.70%`; `0.48%` vs. `poly`, `max Δ = 0.144`); **beats plaintext BF16 in free-running FP64 parity (`67.18%` vs. `65.68%`, `79/200` vs. `74/200` verbatim)**; **`36,478 / 36,478`** compact LWE bit-exact |

---

## Architecture

All secret keys (`s` with unified `a == b`, `s_sub`, `s_lwe`, `s_br`) are generated fresh per client from OS entropy and stay strictly inside the trusted CPU client (`nicliopt`). The untrusted GPU server (`nisrvv3`) holds only public evaluation keys (`secret_on_server = false`), ingests the encrypted prompt in one shot, runs all 32 transformer layers (batched or sequential prefill) plus a tie-safe hybrid CKKS/TFHE 128,256-way argmax in a closed loop with zero client round-trips, and returns 17 compact binary LWE ciphertexts per generated token.

```mermaid
flowchart LR
    subgraph Client["Trusted CPU Client (all secret keys)"]
        KG["OS-random keygen<br/>s (a=b), s_lwe, s_br"]
        ENC["One-shot prompt encrypt<br/>seeded 5-limb selectors"]
        DEC["Compact LWE decrypt<br/>17 bits/tok (0.65 ms)"]
    end

    subgraph Server["Untrusted GPU Server (1x B200, public keys only)"]
        EMB["Encrypted 128K<br/>embedding lookup"]
        DEC32["32-layer FHE decoder<br/>R_N -> R_D + 66 lifts (676 ms)<br/>+ 32L batched prefill (46.9 s)"]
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

## Algorithmic Speedup: Breaking the 9.48 TB Memory Wall

Profiling a direct B200 port of Perseus (`4.92 s/tok` at `ctx=512`) showed `4.36M` length-65,536 NTTs and **`9.48 TB`** of logical memory traffic per decode step (`55.8%` in `214` bootstraps, `39.5%` in full-ring dense projections). Nyx breaks both bottlenecks:

| Stage | Algorithmic / Systems Redesign | Complexity & Traffic Reduction | B200 Latency (`ctx=512`) |
|---|---|---|---:|
| Baseline | Perseus B200 port | `214` lifts, `4.36M` NTTs, `9.48 TB` traffic | `4,919 ms` |
| Cached weights + graphs | Pre-transformed weights, seeded entry | Eliminates online weight transforms | `2,870 ms` |
| **Subring projections (`R_N → R_D`)** | Factor batch-1 QKV/O/MLP into `D = 4,096` (`d_num = 2`) with late-conjugation BSGS + `u_0`-elimination | **`0` full-ring rots** in projections; **`25.2×`** MLP speedup (`<4%` of layer cost) | `1,363 ms` |
| **Bootstrap collapse + 8-stage attn** | `214 → 66` lifts/tok, complex-doubled deg-62 attention, floor-64 reciprocals | **`3.2×` fewer bootstraps**, preserves BF16 fidelity | `705 ms` *(interactive)* |
| **Hybrid 128K argmax (v1)** | CKKS `softplus²` + 10-round power squaring + TFHE `32³×4` discrete descent | **`0` client rounds**; deterministic tie-breaking (`purity ≤ 4.5×10⁻⁶`) | `1,128 ms` *(non-int.)* |
| **v2 + v3 lossless acceleration** | Resident lifts (`12 → 8`), direct `tv13` PBS, `k_l = 2` MLUT, `28,643`-node CUDA graph, 17-bit LWE wire | `472.1 → 268.9 ms` argmax; `146.2×` smaller wire | **`945.65 ms` (`1.057 tok/s`)** |

See [`BENCHMARKS.md`](BENCHMARKS.md) for the full 14-stage ablation, `698/698` tie-safety receipts, `25,600`-token live FP64 audit (`wide_25600`), and full 32-layer batched prefill + joint `128 → 32` breakdown.

---

## System Comparison

<!-- BEGIN GENERATED SYSTEM COMPARISON -->
| System | Model | Hardware | Prefill / TTFT | Decode / Argmax | Rounds | Keys | Availability |
|---|---|---|---:|---:|---:|---|---|
| **Nyx (ours)** | **Llama-3.1-8B-Instruct** | **1× NVIDIA B200** | **46.9 s (128t prefill)** | **1.057 tok/s (0.946 s/tok)** | **0** | **7.70 GB per client** | **source available** |
| Bel-0 (1× B200) | Llama-3.1-8B | 1× NVIDIA B200 | — | 0.72 tok/s (1.39 s/tok) | 0 | ≈45 GB shared preview | closed preview |
| Bel-0 (8× B200) | Llama-3.1-8B | 8× NVIDIA B200 | 4.8 s (TTFT) | 1.7 tok/s (0.59 s/tok) | 0 | ≈45 GB shared preview | closed preview |
| Perseus (latest) | Llama-3.1-8B | 1× NVIDIA B200 | 31.1 s (128t prefill) | 0.417 tok/s (2.40 s/tok) | 0* | Per-client | source available |
| Perseus (latest) | Llama-3.1-8B | 1× RTX PRO 6000 | 45.2 s (128t prefill) | 0.337 tok/s (2.97 s/tok) | 0 | Per-client | source available |
| Sylph | Llama-3-8B | 8× RTX PRO 6000 | 20 s (128t prefill) | 18 s/tok† | 1/tok | — | closed |
| Cachemir | Llama-3-8B | 1× A100 | — | 97 s/tok† | 1/tok | — | partial |
| **Nyx argmax (ours)** | **128K vocab (tie-safe)** | **1× NVIDIA B200** | — | **0.269 s (tie-safe)** | **0** | **0 extra CKKS rots** | **source available** |
| CutMax | 152K vocab (continuous) | 1× H100 | — | 4.61 s (continuous) | 0 | — | open |
| NEXUS | 128K vocab | 4× A100 | — | 162.8 s (5.09 s amort.) | 0 | — | open |

*†Composed from per-block timings. \*Latest upstream Perseus (`0f09a462`, Dec 29, 2026) adds encrypted argmax on single-GPU Llama decode; Nyx builds on earlier pinned commit `d9783ed8`.*

On **1× B200**, Nyx reaches **1.057 tok/s** (`0.946 s/tok`)—**1.47× faster** than Bel-0's measured 1× B200 datapoint (`0.72 tok/s` / `1.39 s/tok`, Fig. 9) and **2.54× faster** than Perseus's latest 1× B200 result (`0.417 tok/s` / `2.40 s/tok`). Bel-0 leads aggregate throughput (**1.7 tok/s**) and first-token latency (**4.8 s**) on **8× B200**. See [`docs/comparisons/bel0.md`](docs/comparisons/bel0.md) for full definitions and source links.
<!-- END GENERATED SYSTEM COMPARISON -->

## Quickstart

### 1. Clone stock upstream Perseus & build everything end-to-end
`scripts/build.sh all` mirrors stock Perseus (`d9783ed8`) read-only, applies Nyx's `t1fi` and TFHE patches automatically, and compiles the CPU client/export helpers (`keys`, `convert`, `convert_maps`, `ntt_embank`, `hostplan`), all 12 CUDA/C++ decoder libraries, `nisrvv3`, and `nicliopt`:
```bash
git clone https://github.com/gladia-research-group/perseus.git /path/to/perseus
git -C /path/to/perseus checkout d9783ed81bae6c7dfea8335fb7c16590d51de375

PERSEUS_DIR=/path/to/perseus WORK_DIR=./work bash scripts/build.sh all
```

### 2. Export runtime tables from your Hugging Face `Llama-3.1-8B-Instruct` checkpoint (CPU-only)
```bash
python3 export/export_llama31.py \
  --model-dir /path/to/Meta-Llama-3.1-8B-Instruct \
  --out-dir ./work/exported \
  --bin-dir ./work/bin
```

### 3. Run a separated client–server demo
`assets/softplus.txt` defaults to the verified widened Chebyshev table (`z ∈ [-30.0, +31.6]`, `0.00 ms` overhead, zero glitches across `25,600` live tokens):
```bash
MODEL_DIR=/path/to/Meta-Llama-3.1-8B-Instruct \
WORK_DIR=./work \
NI_PLANS_DIR=$PWD/work/exported/plans \
NI_TABLES_DIR=$PWD/work/exported/tables \
NI_EDGES_DIR=$PWD/work/exported/edges \
NI_STAGE_BASE=$PWD/work/exported/stage_base \
bash scripts/run_demo.sh --prompt "Write a haiku about a quiet lighthouse in winter." --gen 32
```

### 4. Reproduce benchmarks, 128-bit security estimates & offline checks
```bash
# Reproduce all Table 3 Lattice Estimator numbers (BDGL16 / MATZOV / ADPS16)
uv run --with passagemath-standard python3 security/estimate_security.py \
  --estimator-dir /path/to/lattice-estimator --cases active --quick

# Dry-run or execute verified B200 suites (v3, tie6a, suite6c, large)
WORK_DIR=./work MODEL_DIR=/path/to/Meta-Llama-3.1-8B-Instruct \
  bash scripts/reproduce_benchmarks.sh v3 --dry-run

# Offline release audit (no GPU required)
python3 scripts/audit_release.py
```

---

## Repository Layout

```text
nyx/
├── paper/                      # 12-page manuscript, vector figures, and LaTeX source
│   ├── nyx.pdf                 #   Compiled paper (Sunghyeon Jo, QED)
│   ├── nyx.tex, s1..s8.tex     #   LaTeX sources + macros_results.tex
│   ├── make_figures.py         #   Reproducible Matplotlib figure generator
│   └── Makefile                #   Build via tectonic (or pdflatex)
├── src/
│   ├── server/                 #   GPU server (ni_server_opt.rs) + attention CUDA kernels (libt1hs_opt.so)
│   ├── client/                 #   Separated CPU client daemon (ni_client_opt.rs)
│   ├── decoder/                #   All 11 companion CUDA/C++ decoder libs + CPU keygen/export tools
│   ├── prefill/                #   32-layer zero-shortcut batched prefill + single-process joint 128->32 engine
│   └── patches/                #   Clean patches vs. stock Perseus d9783ed8 (perseus_t1fi, pc_tfhe_ser, pc_gpu_tfhe)
├── export/                     #   Deterministic HF Llama-3.1-8B-Instruct weight-to-table exporter (export_llama31.py)
├── security/                   #   Reproducible malb/lattice-estimator audit script (estimate_security.py)
├── assets/
│   ├── softplus.txt            #   Default widened glitch-safe Chebyshev table (z in [-30.0, +31.6], 0 ms overhead)
│   ├── softplus_wide.txt       #   Alias of widened table (z in [-30.0, +31.6])
│   ├── softplus_default_orig.txt # Original [-15.7, +26.1] table (for glitch-token ablation reproduction)
│   ├── arg_rots.json           #   Audited 48 argmax rotation steps (strict subset of 71 decoder rots)
│   └── plans/                  #   Weight-free decoder schedules & export calibrations (gm/share/gs/gi/hs/calib/results)
├── eval/                       #   Benchmark launcher (run_suite.py) and FP64/FP32/BF16/poly scorers
├── data/                       #   Canonical public benchmark & comparison JSON (public_systems.json)
├── docs/                       #   Bel-0 methodology comparison (comparisons/bel0.md) & model portability guide
├── site/                       #   Static project website deployed to https://ainta.org/nyx/
├── scripts/                    #   build.sh, run_demo.sh, render_comparison.py, audit_release.py
├── BENCHMARKS.md               #   Complete live B200 measurements, 25.6K audit, prefill32, and ablations
├── SECURITY.md                 #   128-bit Lattice Estimator audit, noise margins, and reaction-oracle proof
├── ATTRIBUTION.md              #   Upstream Perseus credit and diff inventory
├── LICENSE                     #   Apache License 2.0 (original Nyx additions)
└── LICENSE-NOTES.md            #   Upstream Perseus (BUSL-1.1), Llama-3.1, and estimator licenses
```

---

## Build Requirements & Roadmap

- **Requirements:** 1× NVIDIA B200 (`sm_100a`, `≥ 178 GiB` VRAM), CUDA 12.8+, Rust 1.80+, `g++` + OpenSSL (`libcrypto`), a stock upstream [Perseus](https://github.com/gladia-research-group/perseus) checkout at `d9783ed8` (`BUSL-1.1`), and frozen `Meta-Llama-3.1-8B-Instruct` weights (`MODEL_DIR`). All `t1fi` Perseus patches, all 12 CUDA/C++ decoder libraries, CPU keygen/export tools, 32-layer batched prefill sources, weight-free calibration plans, Hugging Face weight exporter, and Lattice Estimator audit scripts are bundled directly in this repository.
- **Roadmap:** Further `Lift_GU` compression (smaller MLP evaluation ring), LWE-packed prompt compression, on-device multi-tenant key hot-swap, and model portability. See [`docs/model_extensibility.md`](docs/model_extensibility.md).

---

## Citation

```bibtex
@misc{jo2026nyx,
  title        = {Nyx: Sub-Second Non-Interactive Homomorphic LLM Inference on a Single GPU},
  author       = {Sunghyeon Jo},
  institution  = {QED},
  year         = {2026},
  eprint       = {2612.41522},
  archivePrefix = {arXiv},
  url          = {https://arxiv.org/abs/2612.41522}
}
```
