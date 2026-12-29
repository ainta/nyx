# Nyx vs Bel-0 (and Latest Upstream Perseus)

Checked `2026-12-29` against:
- Belfort Labs' official report ([Introducing Bel-0 PDF](https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf)) and [Results page](https://bel.belfortlabs.com/about/results)
- Upstream [Perseus README](https://github.com/gladia-research-group/perseus) (`commit 0f09a462`, Dec 29, 2026)

| Field | Nyx (`1× B200`) | Bel-0 (`1× B200` measured) | Bel-0 (`8× B200` preview) | Perseus latest (`1× B200`, `0f09a462`) |
|---|---|---|---|---|
| **Source URL** | [arXiv:2612.41522](https://arxiv.org/abs/2612.41522) | [bel.belfortlabs.com/about/results](https://bel.belfortlabs.com/about/results) | [Introducing-Bel-0.pdf](https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf) | [gladia-research-group/perseus](https://github.com/gladia-research-group/perseus) |
| **Model** | Frozen `Llama-3.1-8B-Instruct` | Unmodified `Llama 3.1 8B` | Unmodified `Llama 3.1 8B` | `Llama-3.1-8B` |
| **GPU count** | `1× NVIDIA B200` | `1× NVIDIA B200` | `8× NVIDIA B200` | `1× NVIDIA B200` |
| **Decode speed** | **`1.057 tok/s`** (`0.946 s/tok`) | `0.72 tok/s` (`1.39 s/tok`, Fig. 9) | **`1.7 tok/s`** (`0.59 s/tok`) | `0.417 tok/s` (`2.40 s/tok`; `2.97 s` on RTX PRO 6000) |
| **Decode definition** | Steady E2E (`676.3 ms` decoder + `268.9 ms` 128K argmax) | Fig. 9 measured 1-user point: `1,497 tok/$` at `$1.73/hr` (`0.719 tok/s`; tooltip prints `0.7 tok/s`) | Reported server-side E2E decode on `8× B200` | Reported `1× B200` decode in Dec 2026 README (`2.97 s/tok` w/ argmax on `1× RTX PRO 6000`) |
| **First-token / prefill** | `46.86 s` (32L batched 128t prefill) | Not reported | **`4.8 s`** (reported TTFT) | `31.1 s` (128t prefill; `45.2 s` on RTX PRO 6000) |
| **Client rounds** | `0` | `0` | `0` | `0` (encrypted argmax in Dec 2026 commits) |
| **Evaluation keys** | **`7.70 GB` per client** | `≈45 GB` shared preview | `≈45 GB` shared preview (1 user at a time) | Per-client |
| **Client-side work** | Excluded (`13.97 s` keygen, `0.65 ms/tok` decrypt) | Excluded (`~50 ms/req`) | Excluded (`~50 ms/req`) | Excluded |
| **Security** | `128-bit` HE-Standard | `128-bit` reported | `128-bit` reported | `128-bit` HE-Standard |
| **Availability** | Source available (`Apache-2.0` + `BUSL-1.1`) | Closed preview | Closed preview | Source available (`BUSL-1.1`) |
| **Date checked** | `2026-12-29` | `2026-12-29` | `2026-12-29` | `2026-12-29` |

## Takeaway

- **Equal-hardware (`1× B200`) decode:** Nyx (`1.057 tok/s`) is **1.47× faster** than Bel-0's measured single-B200 datapoint (`0.72 tok/s` / `1.39 s/tok`, Fig. 9) and **2.54× faster** than upstream Perseus's latest single-B200 result (`0.417 tok/s` / `2.40 s/tok`, commit `0f09a462`), while using `7.70 GB` fresh per-client keys.
- **8-GPU cluster & prefill:** Bel-0 leads aggregate decode throughput (`1.7 tok/s`) and first-token latency (`4.8 s`) on `8× B200` (with a compact `≈0.5 MB` prompt upload). Latest upstream Perseus (`0f09a462`) reaches `31.1 s` 128-token prefill on `1× B200` (vs. Nyx's `46.9 s`).
- **Base commit note:** Nyx's `4.92 s/tok` single-B200 baseline in the paper and ablation tables measures our direct B200 port of pinned Perseus commit `d9783ed8`, which Nyx builds on. Upstream Perseus subsequently improved single-GPU decode to `2.40 s/tok` (`1× B200`) and `2.97 s/tok` (`1× RTX PRO 6000`) in Dec 2026.

## Scaling Note

Dividing Bel-0's `8× B200` throughput (`1.7 tok/s`) by 8 gives `~0.21 tok/s/GPU` (and Bel-0 Fig. 9 estimates `~0.2 tok/s/user` for 8 tenants on `1× B200`). FHE communication and partitioning do not scale linearly across GPUs, so the direct measured `1× B200` comparison (`1.057` vs `0.72` vs `0.417 tok/s`) is the cleanest apples-to-apples benchmark.
