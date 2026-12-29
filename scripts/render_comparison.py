#!/usr/bin/env python3
"""Render the canonical public comparison data into README and the static site."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "public_systems.json"
README = ROOT / "README.md"
SITE_DATA = ROOT / "site" / "js" / "comparison_data.js"
START = "<!-- BEGIN GENERATED SYSTEM COMPARISON -->"
END = "<!-- END GENERATED SYSTEM COMPARISON -->"


def fmt(value, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, float):
        value = f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value}{suffix}"


def render_markdown(systems):
    lines = [
        START,
        "| System | Model | Hardware | Prefill / TTFT | Decode | Rounds | Keys | Availability |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for s in systems:
        prefill = fmt(s.get("first_token_s"), " s")
        decode = fmt(s.get("decode_tok_s"), " tok/s")
        if s.get("decode_ms_per_tok"):
            decode += f" ({fmt(s['decode_ms_per_tok'])} ms/tok)"
        lines.append(
            f"| {s['name']} | {s['model']} | {s['hardware']} | {prefill} | {decode} | "
            f"{fmt(s.get('client_rounds'))} | {s.get('key_model', '—')}" 
            f"{(' (' + fmt(s.get('eval_key_gb')) + ' GB)') if s.get('eval_key_gb') else ''} | {s.get('availability', '—')} |"
        )
    lines.extend([
        "",
        "Bel-0 leads aggregate decode throughput and reported first-token latency with eight B200s. Nyx leads the single-B200 comparison with 1.057 tok/s, per-client keys, zero client rounds, and source availability.",
        "",
        "See [`docs/comparisons/bel0.md`](docs/comparisons/bel0.md) for definitions, source links, and hardware caveats.",
        END,
    ])
    return "\n".join(lines)


def main():
    payload = json.loads(DATA.read_text())
    README_text = README.read_text()
    block = render_markdown(payload["systems"])
    if START in README_text and END in README_text:
        before = README_text.split(START, 1)[0]
        after = README_text.split(END, 1)[1]
        README.write_text(before + block + after)
    else:
        raise SystemExit("README markers missing")
    SITE_DATA.write_text("window.NYX_COMPARISON = " + json.dumps(payload, indent=2) + ";\n")
    print(f"Rendered {len(payload['systems'])} systems to README.md and {SITE_DATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
