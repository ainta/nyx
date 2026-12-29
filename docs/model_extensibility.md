# Model Extensibility

Nyx currently specializes its runtime path for frozen `Meta-Llama-3.1-8B-Instruct`, while upstream [Perseus](https://github.com/gladia-research-group/perseus) already provides broader model abstractions.

## Current Llama-3.1-8B Assumptions

- 32 transformer layers
- Llama attention and RoPE layout
- Llama weight naming
- 128,256-token vocabulary and fixed encrypted argmax path
- Llama-specific range calibration tables
- Fixed CUDA execution plans and tensor dimensions

## Feasibility by Target Model

| Target | Effort | Expected Work |
|---|---|---|
| **Llama-3.1-8B base / same-shape checkpoint** | Low | Reuse most CUDA kernels and plans; exporter and calibration updates |
| **Llama-3.2 1B or 3B** | Medium | New exporter, dimensions, plans, and calibration (preserves Llama family, lowers VRAM) |
| **Qwen2.5** | Medium-high | Attention biases, variable-vocabulary encrypted argmax, RoPE, and calibration |
| **Gemma-2** | High | Different norms, attention logit soft-cap, and head geometry |
| **Mistral** | High | Sliding-window attention and new execution plans |
| **70B or MoE models** | Very high | Multi-GPU memory partitioning, routing, and scheduling |

The best first extension is **Llama-3.1-8B base**; the best new-size target is **Llama-3.2-3B**. **Qwen2.5** is also realistic because Perseus already includes Qwen support, though Nyx's 128,256-way encrypted argmax must be generalized first.

## Generalization Path & Bring-Up Sequence

Generalizing Nyx requires four changes: a **model descriptor**, **variable-vocabulary encrypted argmax**, **generalized embedding lookup**, and **model-specific calibration**. Note that smaller models will not automatically retain `1.057 tok/s` (fixed argmax and protocol overhead take a larger share), while larger models hit the `178.34 GiB` B200 arena ceiling.

Recommended bring-up sequence:
1. Validate the checkpoint with Perseus's model verifier.
2. Run plaintext and CPU fake-mode parity checks.
3. Export Nyx runtime tables and calibration artifacts.
4. Run a short B200 encrypted decode.
5. Measure steady latency, peak VRAM, token parity, key size, and Lattice Estimator margins.
