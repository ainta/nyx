#!/usr/bin/env python3
"""Generate the diverse 12-prompt held-out suite (`diverse12.json`) using frozen Llama-3.1-8B-Instruct tokenizer.

Covers: chat/science, chat/creative, chat/technical, chat/math, Python code, Rust code,
multi-step math reasoning, raw WikiText/encyclopedia continuation, multilingual Korean,
multilingual French/translation, structured JSON output, and multi-turn chat formatting.

CRITICAL INVARIANT (Single-BOS Guard):
  Every exported prompt OMITS leading BOS `128000`, because `nisrvv3` prepends fixed BOS `128000`
  at position 0. Emitting a double BOS (`[128000, 128000, ...]`) overflows GV+FO polynomials!
  Asserted explicitly via `128000 not in ids`.

Usage:
    MODEL_DIR=/path/to/Llama-3.1-8B-Instruct python3 eval/make_diverse12.py --output ./work/prompts/diverse12.json
"""
import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate diverse12.json for Llama-3.1-8B-Instruct.")
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MODEL_DIR", "./model")))
    ap.add_argument("--output", type=Path, default=Path("./work/prompts/diverse12.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    def chat_ids(messages):
        parts = [
            f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
            for m in messages
        ]
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        ids = tok("".join(parts), add_special_tokens=False)["input_ids"]
        assert 128000 not in ids, f"unexpected BOS inside prompt: {ids[:6]}"
        return ids

    def raw_ids(text: str):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert 128000 not in ids, f"unexpected BOS inside raw prompt: {ids[:6]}"
        return ids

    prompts = [
        dict(
            id="chat_science_novel0",
            category="chat_science",
            prefix=chat_ids([{"role": "user", "content": "In one short sentence, explain why a rainbow forms after rain."}]),
        ),
        dict(
            id="chat_haiku_fresh0",
            category="chat_creative",
            prefix=chat_ids([{"role": "user", "content": "Write a haiku about a quiet lighthouse in winter."}]),
        ),
        dict(
            id="chat_tech_fresh1",
            category="chat_technical",
            prefix=chat_ids([{"role": "user", "content": "How is a compiler different from an interpreter?"}]),
        ),
        dict(
            id="chat_math_held0",
            category="chat_math",
            prefix=chat_ids([{"role": "user", "content": "How many minutes are in two and a half hours?"}]),
        ),
        dict(
            id="code_python",
            category="code_python",
            prefix=chat_ids([{"role": "user", "content": "Write a Python function is_prime(n) that returns True if n is prime and False otherwise."}]),
        ),
        dict(
            id="code_rust",
            category="code_rust",
            prefix=chat_ids([{"role": "user", "content": "Write a short Rust function to compute the nth Fibonacci number iteratively."}]),
        ),
        dict(
            id="math_multistep",
            category="math_reasoning",
            prefix=chat_ids([{"role": "user", "content": "Solve step by step: A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed for the whole trip?"}]),
        ),
        dict(
            id="wikitext_turing",
            category="wikitext_continuation",
            prefix=raw_ids("Alan Mathison Turing (23 June 1912 - 7 June 1954) was an English mathematician, computer scientist, logician, cryptanalyst, philosopher, and theoretical biologist. Turing was highly influential in"),
        ),
        dict(
            id="multilingual_korean",
            category="multilingual_korean",
            prefix=chat_ids([{"role": "user", "content": "서울의 대표적인 전통 음식 세 가지를 간단히 소개해 주세요."}]),
        ),
        dict(
            id="multilingual_french",
            category="multilingual_french",
            prefix=chat_ids([{"role": "user", "content": "Translate to French and explain the grammar briefly: 'The quick brown fox jumps over the lazy dog.'"}]),
        ),
        dict(
            id="structured_json",
            category="special_json",
            prefix=chat_ids([{"role": "user", "content": "Return a valid JSON object with keys 'planet', 'moons', and 'has_rings' for Saturn. Output JSON only."}]),
        ),
        dict(
            id="multiturn_chat",
            category="special_multiturn",
            prefix=chat_ids([
                {"role": "user", "content": "My name is Mina and I study cryptography."},
                {"role": "assistant", "content": "Nice to meet you, Mina! Cryptography is a fascinating field."},
                {"role": "user", "content": "What is my name and what do I study?"},
            ]),
        ),
    ]

    for p in prompts:
        assert len(p["prefix"]) >= 4 and p["prefix"][0] != 128000, p["id"]
        p["prompt_len"] = len(p["prefix"])
        p["text"] = tok.decode(p["prefix"], skip_special_tokens=False)
        print(f"{p['id']:22s} ({p['category']:21s}) len={p['prompt_len']:3d}  {p['text'][:70]!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.output} ({len(prompts)} prompts)")


if __name__ == "__main__":
    main()
