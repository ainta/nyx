# Nyx vs Bel-0

Checked `2026-12-29` against Belfort Labs' official report: [Introducing Bel-0 (PDF)](https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf).

| Field | Nyx | Bel-0 |
|---|---|---|
| **Source URL** | [arXiv:2612.41522](https://arxiv.org/abs/2612.41522) | [Introducing-Bel-0.pdf](https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf) |
| **Model** | Frozen `Meta-Llama-3.1-8B-Instruct` | Unmodified `Llama 3.1 8B` |
| **GPU count** | `1× NVIDIA B200` | `8× NVIDIA B200` |
| **Decode speed** | `1.057 tok/s` (`945.65 ms/tok`) | `1.7 tok/s` (`0.59 s/tok`) |
| **Decode timing definition** | Steady server-side decode (32L decoder `676.3 ms` + 128K argmax `268.9 ms`, compact 17-bit LWE output) | Reported server-side decode throughput on `8× B200` |
| **First-token / prefill** | `46.86 s` (32-layer batched 128-token prefill; `86.7 s` sequential) | `4.8 s` (reported TTFT on `8× B200`) |
| **Client rounds** | `0` | `0` |
| **Evaluation keys** | `7.70 GB` fresh per client (`13.97 s` CPU keygen) | `≈45 GB` shared preview key (serves one user at a time) |
| **Client-side work** | Excluded from server decode (`13.97 s` one-time keygen, `0.65 ms/tok` CPU decrypt) | Excluded from server timing |
| **Security level** | `128-bit` HE-Standard (`BDGL16 ≥ 129.3 b`, `MATZOV ≥ 133.5 b` on TFHE/subring keys) | `128-bit` reported |
| **Availability** | Source available (`Apache-2.0` additions + `Perseus BUSL-1.1`) | Closed research preview |
| **Date checked** | `2026-12-29` | `2026-12-29` |

## Takeaway

Bel-0 leads aggregate cluster throughput (`1.7 tok/s`) and first-token latency (`4.8 s`) on `8× B200` (and uses a smaller `≈0.5 MB` prompt upload). Nyx leads the single-B200 comparison (`1.057 tok/s`) with `7.70 GB` per-client keys, zero client rounds, and available source.

## Hardware & Scaling Note

Nyx (`1× B200`) and Bel-0 (`8× B200`) run on different hardware configurations. Dividing Bel-0's `1.7 tok/s` by 8 GPUs yields `~0.21 tok/s/GPU` (and Bel-0's Appendix Fig. 9 estimates `~0.2 tok/s/user` for multi-tenant sharing), versus Nyx's `1.057 tok/s` on a single B200. Treat per-GPU normalizations as rough context only: FHE communication and partitioning do not scale linearly across GPUs.
