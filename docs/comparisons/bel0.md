# Nyx and Bel-0

Checked 2026-12-29 against the [Introducing Bel-0 report](https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf).

| Metric | Nyx | Bel-0 |
|---|---:|---:|
| Model | Llama-3.1-8B-Instruct | Llama-3.1-8B |
| GPUs | 1× B200 | 8× B200 |
| Decode | 1.057 tok/s | 1.7 tok/s |
| Decode definition | 945.65 ms/tok end to end, including encrypted argmax | Reported end-to-end throughput |
| First-token / prefill | 46.86 s for 32-layer batched 128-token prefill | 4.8 s reported TTFT |
| Client rounds | 0 | 0 |
| Evaluation keys | 7.70 GB per client | Approximately 45 GB shared preview key |
| Security | 128-bit HE-Standard | 128-bit reported |

Bel-0 leads aggregate decode throughput and reported first-token latency with eight B200s. Nyx leads the single-B200 comparison with 1.057 tok/s, per-client keys, zero client rounds, and source availability.

The configurations differ in GPU count, timing definitions, and key-serving model. Per-GPU normalization is only a rough reference because FHE communication and partitioning do not scale linearly.
