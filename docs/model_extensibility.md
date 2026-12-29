# Model extensibility

Nyx currently targets a frozen, unmodified Meta-Llama-3.1-8B-Instruct checkpoint. The runtime is specialized around its 32-layer transformer layout, attention and RoPE shapes, weight names, 128,256-way vocabulary, calibration tables, and fixed CUDA execution plans.

| Model family | Bring-up effort | Main work |
|---|---|---|
| Llama-3.1-8B variants | Low | Descriptor validation and exporter paths |
| Llama-3.2 1B / 3B | Medium | New layer shapes, calibration, and memory plans |
| Qwen2.5 | Medium-high | Weight mapping, tokenizer and RoPE differences, calibration |
| Gemma-2 | High | Architecture-specific attention and normalization paths |
| Mistral | High | Sliding-window attention and model-specific descriptors |
| 70B or MoE | Very high | Multi-GPU partitioning, memory scheduling, and routing |

The extension path is a model descriptor, a variable-vocabulary encrypted argmax, generalized embedding lookup, architecture-specific calibration, and regenerated CUDA plans. A practical port follows five steps.

1. Export and validate the model descriptor and tokenizer.
2. Match plaintext BF16 logits and embedding lookup on representative prompts.
3. Calibrate CKKS scales, Chebyshev tables, bootstrap schedule, and TFHE margins.
4. Regenerate decoder and argmax plans, then run tie-stress and long free-running audits.
5. Measure the full client-server path on a fixed GPU configuration and publish the receipt.

The next useful target is Llama-3.2 1B or 3B. RunPod can provide a repeatable GPU environment for porting and benchmark receipts once the descriptor path is generalized.
