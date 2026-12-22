# Nyx

**The first single-GPU, zero-round homomorphic inference engine to exceed 1 token/second on frozen Llama-3.1-8B-Instruct with per-client keys, 128-bit security, and full 32-layer batched encrypted prefill.**

**Paper:** [`paper/nyx.pdf`](paper/nyx.pdf) — *Nyx: Non-Interactive Homomorphic Inference Above 1 Token/Second for Frozen Llama-3.1-8B-Instruct on a Single GPU* (Sunghyeon Jo, QED)

---

## Highlights (Live 1× NVIDIA B200)

| Metric | Measured Result |
|---|---|
| **Model** | Frozen, unmodified `Meta-Llama-3.1-8B-Instruct` (8.03B params, greedy, `ctx ≤ 512`) |
| **Hardware** | Single NVIDIA B200 (`168.13 GiB` peak decode / `138.20 GiB` peak 32L batched prefill) |
| **Steady decode latency** | **`945.65 ms/tok` (`1.057 tok/s`)** compact (`676.3 ms` 32L decoder + `268.9 ms` 128K argmax) |
| **32-layer batched 128-tok prefill** | **`70.0 s` GPU compute** (`1.09 s` embed + `68.41 s` 32L + `0.53 s` LM head; `1.24×` faster than `86.7 s` seq.) |
| **Joint `128 → 32` (batched + decode)** | **`106.3 s` compute** (`109.4 s` wall; `7.08 s` zero-decrypt KV lift + `1.058 tok/s` decode; `32/32` verbatim FP32/BF16 on `wiki` & `code`) |
| **Speedup vs. Perseus on 1× B200** | **`7.0×`** interactive (`4.92 s → 0.705 s`) · **`5.2×`** end-to-end non-interactive (`4.92 s → 0.946 s`) |
| **Client round-trips during generation** | **`0`** (closed-loop server-side 128,256-way argmax + encrypted embedding lookup) |
| **128K encrypted argmax** | **`268.9 ms`** (`17.1×` faster than CutMax, deterministic tie-breaking, `0` extra CKKS rotations) |
| **Per-client evaluation keys** | **`7.70 GB`** (`7.17 GiB`, `13.97 s` CPU keygen, `5.8×` smaller than Bel-0) |
| **Output wire size** | **`57.2 kB/tok`** (`1.75 MiB` for 32 tok, **`146.2×`** smaller than audited wire, `0.65 ms/tok` CPU decrypt) |
| **Cryptographic security** | **`128-bit` HE-Standard** (`BDGL16 ≥ 129.3 b`, `MATZOV ≥ 133.5 b` on all TFHE & subring keys; `174.6 b` `MATZOV` on `d_num = 2` subring; fixed-length reaction-free `IND-CPA`) |
| **25,600-token live FP64 audit** | **`0` glitches, `0` non-finite** (`0.80%` TF dis. vs. BF16's `0.70%`; `0.48%` vs. `poly`, `max Δ = 0.144`); **beats plaintext BF16 in free-running FP64 parity (`67.18%` vs. `65.68%`, `79/200` vs. `74/200` verbatim)**; **`36,382 / 36,382`** compact LWE bit-exact |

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
        DEC32["32-layer FHE decoder<br/>R_N -> R_D + 66 lifts (676 ms)<br/>+ 32L batched prefill (70.0 s)"]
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

| System | Model | Hardware | Prefill (`128t`) | Decode / Argmax | Rounds | Per-Client Keys | Availability |
|---|---|---|---:|---:|---:|---|---|
| Cachemir | Llama-3-8B | 1× A100 | — | `97 s/tok`† | `1/tok` | — | partial |
| Sylph | Llama-3-8B | 8× RTX PRO 6000 | `20 s` | `18 s/tok`† | `1/tok` | — | closed |
| Perseus | Llama-3-8B | 1× RTX PRO 6000 | `54.8 s` | `6.11–7.80 s/tok` | `1/tok` | per client | source avail. |
| Bel-0 | Llama-3.1-8B | 8× B200 | `4.8 s` | `0.59 s/tok` (`1.7 tok/s`) | `0` | shared preview (`≈45 GB`) | closed |
| **Nyx (ours)** | **Llama-3.1-8B** | **1× B200** | **`70.0 s`** (`86 s` seq.) | **`0.946 s/tok` (`1.057 tok/s`)** | **`0`** | **per client (`7.70 GB`)** | **source avail.** |
| CutMax | 152K argmax | 1× H100 | — | `4.61 s` (continuous) | `0` | — | open |
| **Nyx argmax** | **128K argmax** | **1× B200** | — | **`0.269 s` (tie-safe)** | **`0`** | **`0` extra CKKS rots** | **source avail.** |

*†Composed per-block timings. On a single B200, Nyx reaches `1.057 tok/s` with `5.8×` smaller per-client evaluation keys (`7.70 GB` vs `≈45 GB`) and `>5×` higher single-B200 throughput than Bel-0's multi-user estimate (`≈0.2 tok/s/user`).*

---

## Quickstart

### 1. Clone stock upstream Perseus & build everything end-to-end
`scripts/build.sh all` mirrors stock Perseus (`d9783ed8`) read-only, applies Nyx's `t1fi` and TFHE patches automatically, and compiles the CPU client keygen helper (`keys`), all 12 CUDA/C++ decoder libraries, `nisrvv3`, and `nicliopt`:
```bash
git clone https://github.com/gladia-research-group/perseus.git /path/to/perseus
git -C /path/to/perseus checkout d9783ed81bae6c7dfea8335fb7c16590d51de375

PERSEUS_DIR=/path/to/perseus WORK_DIR=./work bash scripts/build.sh all
```

### 2. Run a separated client–server demo
Use `assets/softplus_wide.txt` for the widened finite-domain Chebyshev table (`z ∈ [-30.0, +31.6]`, `0.00 ms` overhead, verified zero-glitch across `25,600` live tokens):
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
│   ├── decoder/                #   All 11 companion CUDA/C++ decoder libs + client keygen helper (keys.cpp)
│   ├── prefill/                #   32-layer zero-shortcut batched prefill + joint 128->32 handoff engine
│   └── patches/                #   Clean patches vs. stock Perseus d9783ed8 (perseus_t1fi, pc_tfhe_ser, pc_gpu_tfhe)
├── assets/
│   ├── softplus.txt            #   Default degree-19 Chebyshev table (z in [-15.7, +26.1])
│   ├── softplus_wide.txt       #   Widened glitch-safe table (z in [-30.0, +31.6], 0 ms overhead)
│   ├── arg_rots.json           #   Audited 48 argmax rotation steps (strict subset of 71 decoder rots)
│   └── plans/                  #   Public decoder polynomial & rotation schedules (gm/share/gs/gi/hs/tail16/ft_joint)
├── eval/                       #   Benchmark launcher (run_suite.py) and FP64/FP32/BF16/poly scorers
├── scripts/                    #   build.sh, start_client.sh, stop_client.sh, run_demo.sh, audit_release.py
├── BENCHMARKS.md               #   Complete live B200 measurements, 25.6K audit, prefill32, and ablations
├── SECURITY.md                 #   128-bit Lattice Estimator audit, noise margins, and reaction-oracle proof
├── ATTRIBUTION.md              #   Upstream Perseus credit and diff inventory
├── LICENSE                     #   Apache License 2.0 (original Nyx additions)
└── LICENSE-NOTES.md            #   Upstream Perseus (BUSL-1.1), Llama-3.1, and estimator licenses
```

---

## Build Requirements & Roadmap

- **Requirements:** 1× NVIDIA B200 (`sm_100a`, `≥ 178 GiB` VRAM), CUDA 12.8+, Rust 1.80+, `g++` + OpenSSL (`libcrypto`), a stock upstream [Perseus](https://github.com/gladia-research-group/perseus) checkout at `d9783ed8` (`BUSL-1.1`), and frozen `Meta-Llama-3.1-8B-Instruct` weights (`MODEL_DIR`). All `t1fi` Perseus patches, all 12 CUDA/C++ decoder libraries, `keys`, 32-layer batched prefill sources, and all structural schedule plans are bundled directly in this repository.
- **Roadmap:** Prefill ring-lift optimization (`70.0 s → ~42–55 s` via canonical-scale `r_d = 3` + `K = 8` transpose fusion), LWE-packed prompt compression, and on-device multi-tenant key hot-swap.

---

## Citation

```bibtex
@misc{jo2026nyx,
  title       = {Nyx: Non-Interactive Homomorphic Inference Above 1 Token/Second for Frozen Llama-3.1-8B-Instruct on a Single GPU},
  author      = {Sunghyeon Jo},
  institution = {QED},
  year        = {2026}
}
```
