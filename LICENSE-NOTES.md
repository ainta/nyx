# License Notes

Original source code, patches, evaluation scripts, documentation, and manuscript sources in this repository are licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).

Building and running the live GPU engine also depends on third-party software and pretrained model weights whose licenses apply independently and must be respected:

## 1. Upstream Perseus Runtime (BUSL-1.1)

- **Project:** [Perseus — A Full-Stack System for Homomorphic Model Inference](https://github.com/gladia-research-group/perseus) (`arXiv:2611.04488`)
- **Licensors:** Alessandro Zirilli and Davide Marincione
- **License:** **Business Source License 1.1 (`BUSL-1.1`)**
  - **Additional Use Grant:** Non-commercial use, including academic research, teaching, and evaluation.
  - **Commercial Use:** Requires prior written permission from the Licensors.
  - **Change Date:** `2030-08-18` (converting to **GNU General Public License, Version 2.0**).
- Nyx does **not** redistribute upstream Perseus source files. Instead, `src/patches/` provides minimal unified diffs and standalone driver sources compiled against a separate Perseus checkout supplied via `PERSEUS_DIR`. Any compiled binary linking Perseus crates (`pc-core`, `pc-client`, `pc-cuda`, `pc-gpu`, `pc-tfhe`, `pc-shadow`, `pc-tools`) is governed by Perseus's `BUSL-1.1` terms.

## 2. Pretrained Model Weights (Meta Llama 3.1 Community License)

- **Model:** Frozen pretrained `Meta-Llama-3.1-8B-Instruct` (evaluated from `NousResearch/Meta-Llama-3.1-8B-Instruct`; inference-only, unmodified weights).
- **License:** **Meta Llama 3.1 Community License Agreement** ([llama.meta.com/llama3_1/license](https://llama.meta.com/llama3_1/license/)).
- Model weights are not bundled here. Supply a local checkout via `MODEL_DIR` in compliance with Meta's license.

## 3. Offline Security Estimation Tool (LGPL-3.0)

- **Tool:** [`malb/lattice-estimator`](https://github.com/malb/lattice-estimator) (Martin Albrecht et al., LGPL-3.0), run offline via `passagemath` to audit all lattice parameter sets reported in [`SECURITY.md`](SECURITY.md).
