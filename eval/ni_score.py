#!/usr/bin/env python3
"""Portable offline polynomial/BF16/FP32 quality scorer wrapper for Perseus-adapter runs.

Requires the Perseus decoder adapter Python packages via:
    NI_FULL_ADAPTERS_DIR=/path/to/adapters/t1full
    NI_ADAPTERS_DIR=/path/to/adapters/t1next
    NI_PLANS_DIR=/path/to/plans
    WORK_DIR=./work

For standalone evaluation without Perseus polynomial adapters, prefer `eval/ni_eval.py --skip-poly`.
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(f"Usage: {sys.argv[0]} <run/mode> [<run/mode> ...]")
    work_dir = Path(os.environ.get("WORK_DIR", str(REPO_ROOT / "work"))).resolve()
    full_adapters = os.environ.get("NI_FULL_ADAPTERS_DIR")
    next_adapters = os.environ.get("NI_ADAPTERS_DIR")
    plans_dir = Path(os.environ.get("NI_PLANS_DIR", str(work_dir / "plans"))).resolve()
    if not (full_adapters and next_adapters):
        sys.exit("Set NI_FULL_ADAPTERS_DIR and NI_ADAPTERS_DIR (or use eval/ni_eval.py --skip-poly)")

    sys.path.insert(0, full_adapters)
    sys.path.insert(0, next_adapters)
    sys.argv[1:] = [str(Path(d) if Path(d).is_dir() else work_dir / "results" / d) for d in sys.argv[1:]]

    import score  # type: ignore
    import refs  # type: ignore
    from direct import gs_ref, reference as direct_ref  # type: ignore

    score.r = plans_dir
    score.lab = work_dir / "lab"
    folders = [Path(d) for d in sys.argv[1:]]
    refs.set_norm(score, folders)
    configs = [score.read(d.parent / "config.json") for d in folders]
    (rule,) = {c["extra"].get("T1_RULE", "fv80n") for c in configs}
    (minimum,) = {int(c["extra"].get("T1_MIN", 64)) for c in configs}
    (gs_flag,) = {c["extra"].get("T1_GS", "0") for c in configs}
    assert rule == "fv80n" and minimum == 64
    if gs_flag == "1":
        gs_ref.install(score, rule, minimum)
    else:
        base = score.cfg("fr/" + rule)
        fn = direct_ref.make(score, base, minimum)
        score.attention = lambda z, i: fn(z, i)
    score.main()


if __name__ == "__main__":
    main()
