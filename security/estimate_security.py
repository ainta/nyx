#!/usr/bin/env python3
"""Reproducible `malb/lattice-estimator` security audit for the full FHE-LLM stack.

Reproduces every entry in `SECURITY.md` Section 2 (`n32sph` CKKS main ring +
bottom sparse h=32 wide-error key, `CF/CB` dnum=2, `pc-tfhe` LWE/RS/BSK/Repack,
plus the experimental Track-2 batched-prefill `CCMM` components and rejected
`CF dnum=1` control) using Albrecht's `malb/lattice-estimator` under
`BDGL16`, `MATZOV`, and `ADPS16` Core-SVP cost models.

Usage:
  # With SageMath or `uv run --with passagemath-standard`:
  python3 security/estimate_security.py \
      --estimator-dir /path/to/lattice-estimator \
      --out security_report.json \
      [--cases all|active|tfhe|ckks|prefill] [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SecurityCase:
    name: str
    group: str  # "active_ckks", "active_cf", "active_tfhe", "prefill", "control"
    n: int
    q_expr: str  # human-readable modulus description
    log2_q: float
    q_int: int
    secret_kind: str  # "ternary", "binary", "sparse_ternary"
    secret_h: int | None
    sigma: float
    wide_err_shift: int = 0
    note: str = ""


# Exact n32sph primes/parameters (51 Q primes + 13 P primes, log2(QP) = 1729.414 -> 1730 bits)
P0_N32SPH = 268_042_241  # 27.998 bits (pc-tfhe LWE & RS prime q0)
Q_MAIN_LOG2 = 1730.0
Q_SPARSE_EFF_LOG2 = 307.636 - 181.0  # q0 * P_sp (307.636b) with wide-error shift t=181 -> 126.636b


def build_cases() -> list[SecurityCase]:
    return [
        # --- Active runtime: n32sph CKKS main ring & bottom sparse ---
        SecurityCase(
            name="n32sph_main_N65536_QP1730b_tern_s3.19",
            group="active_ckks",
            n=65536,
            q_expr="51q + 13p (log2=1730 <= 1747 HE-Std)",
            log2_q=Q_MAIN_LOG2,
            q_int=1 << 1730,
            secret_kind="ternary",
            secret_h=None,
            sigma=3.19,
            note="Main CKKS ring (bk, ak); BDGL16 ~129.34b, ADPS16 Core-SVP ~95.19b",
        ),
        SecurityCase(
            name="n32sph_sparse_N65536_h32_wide_err_t181",
            group="active_ckks",
            n=65536,
            q_expr="q0 * P_sp (307.636b) / 2^181 eff. 126.636b",
            log2_q=Q_SPARSE_EFF_LOG2,
            q_int=int(round(2.0 ** Q_SPARSE_EFF_LOG2)),
            secret_kind="sparse_ternary",
            secret_h=32,
            sigma=3.19,
            wide_err_shift=181,
            note="Bottom sparse key (EncD2S, dj); lattice infeasible (beta=1753), MITM ~213.16b",
        ),
        # --- Active runtime: CF/CB linear-layer ring-switch (dnum=2) ---
        SecurityCase(
            name="CF_dnum2_D4096_QP80b_tern_s3.2",
            group="active_cf",
            n=4096,
            q_expr="Q=A*B0, P=U (80b)",
            log2_q=80.0,
            q_int=1 << 80,
            secret_kind="ternary",
            secret_h=None,
            sigma=3.2,
            note="Active CF/CB projection switch keys (cj_cu7.keys, ck_c2.bank)",
        ),
        # --- Active runtime: pc-tfhe encrypted 128K argmax bundle (tmp/tk) ---
        SecurityCase(
            name="TFHE_LWE_n840_p0_bin_s2m18p0",
            group="active_tfhe",
            n=840,
            q_expr=f"p0={P0_N32SPH} (27.998b)",
            log2_q=math.log2(P0_N32SPH),
            q_int=P0_N32SPH,
            secret_kind="binary",
            secret_h=None,
            sigma=P0_N32SPH / float(1 << 18),
            note="LWE KSK + compact cksk",
        ),
        SecurityCase(
            name="TFHE_RS_n2048_p0_tern_s4.0",
            group="active_tfhe",
            n=2048,
            q_expr=f"p0={P0_N32SPH} (27.998b)",
            log2_q=math.log2(P0_N32SPH),
            q_int=P0_N32SPH,
            secret_kind="ternary",
            secret_h=None,
            sigma=4.0,
            note="pc-tfhe RingSwitch (RS)",
        ),
        SecurityCase(
            name="TFHE_BSK_GLWE_n2048_q52b_tern_s18.5",
            group="active_tfhe",
            n=2048,
            q_expr="q_br = q_a * q_b (52b)",
            log2_q=52.0,
            q_int=1 << 52,
            secret_kind="ternary",
            secret_h=None,
            sigma=18.5,
            note="pc-tfhe BSK / GLWE (uniform ternary)",
        ),
        SecurityCase(
            name="TFHE_BSK_GLWE_n2048_q52b_bin_s18.5_chk",
            group="control",
            n=2048,
            q_expr="q_br = q_a * q_b (52b)",
            log2_q=52.0,
            q_int=1 << 52,
            secret_kind="binary",
            secret_h=None,
            sigma=18.5,
            note="Conservative binary-secret check for BSK / GLWE",
        ),
        SecurityCase(
            name="TFHE_RepackCols_n2048_q53b_tern_s1024",
            group="active_tfhe",
            n=2048,
            q_expr="p0 * P (53b)",
            log2_q=53.0,
            q_int=1 << 53,
            secret_kind="ternary",
            secret_h=None,
            sigma=1024.0,
            note="pc-tfhe RepackCols",
        ),
        SecurityCase(
            name="TFHE_RepackRing_n65536_q56b_tern_s4.0",
            group="active_tfhe",
            n=65536,
            q_expr="q0 (56b)",
            log2_q=56.0,
            q_int=1 << 56,
            secret_kind="ternary",
            secret_h=None,
            sigma=4.0,
            note="pc-tfhe RepackRing",
        ),
        # --- Experimental Track-2 batched-prefill components & rejected control ---
        SecurityCase(
            name="CCMM_NS8192_q0q3P_exact_tern_s3.2",
            group="prefill",
            n=8192,
            q_expr="q0..q3 * P (140.705b)",
            log2_q=140.705,
            q_int=int(round(2.0 ** 140.705)),
            secret_kind="ternary",
            secret_h=None,
            sigma=3.2,
            note="Experimental batched-prefill CCMM",
        ),
        SecurityCase(
            name="CCMM_rswitch_NS8192_q0q3_exact_tern_s3.2",
            group="prefill",
            n=8192,
            q_expr="q0..q3 (109.705b)",
            log2_q=109.705,
            q_int=int(round(2.0 ** 109.705)),
            secret_kind="ternary",
            secret_h=None,
            sigma=3.2,
            note="Experimental batched-prefill CCMM ring-switch",
        ),
        SecurityCase(
            name="CF_dnum1_D4096_QP108b_tern_s3.2_ref",
            group="control",
            n=4096,
            q_expr="dnum=1 control (108b)",
            log2_q=108.0,
            q_int=1 << 108,
            secret_kind="ternary",
            secret_h=None,
            sigma=3.2,
            note="Rejected control: fails MATZOV >= 128b (~126.87b)",
        ),
    ]


def _rop_bits(cost_obj: Any) -> float:
    rop = cost_obj["rop"]
    if rop == float("inf"):
        return float("inf")
    val = float(rop.log(2)) if hasattr(rop, "log") else float(math.log2(float(rop)))
    return round(val, 2)


def _beta(cost_obj: Any) -> int | None:
    b = cost_obj.get("beta")
    if b is None:
        return None
    try:
        return int(b)
    except Exception:
        return None


def evaluate_case(case: SecurityCase, quick: bool = False) -> dict[str, Any]:
    from estimator import LWE, ND, RC

    if case.secret_kind == "ternary":
        xs = ND.UniformMod(3)
    elif case.secret_kind == "binary":
        xs = ND.UniformMod(2)
    elif case.secret_kind == "sparse_ternary":
        assert case.secret_h is not None
        xs = ND.SparseTernary(p=case.secret_h // 2, m=case.secret_h // 2, n=case.n)
    else:
        raise ValueError(f"Unknown secret_kind: {case.secret_kind}")

    params = LWE.Parameters(
        n=case.n,
        q=case.q_int,
        Xs=xs,
        Xe=ND.DiscreteGaussian(case.sigma),
    )

    t0 = time.monotonic()
    attacks: dict[str, Any] = {}

    jobs: list[tuple[str, Any, Any]] = [
        ("primal_usvp_BDGL16", LWE.primal_usvp, RC.BDGL16),
        ("primal_usvp_ADPS16", LWE.primal_usvp, RC.ADPS16),
    ]
    if not quick:
        jobs.extend([
            ("dual_hybrid_BDGL16", LWE.dual_hybrid, RC.BDGL16),
            ("primal_usvp_MATZOV", LWE.primal_usvp, RC.MATZOV),
            ("dual_hybrid_MATZOV", LWE.dual_hybrid, RC.MATZOV),
        ])
    if case.secret_kind == "sparse_ternary":
        jobs.append(("combinatorial_mitm", LWE.mitm, None))

    for label, fn, red_cost in jobs:
        try:
            res = fn(params) if red_cost is None else fn(params, red_cost_model=red_cost)
            attacks[label] = {"rop_bits": _rop_bits(res), "beta": _beta(res)}
        except Exception as exc:
            attacks[label] = {"error": f"{type(exc).__name__}: {exc}"}

    bdgl = [v["rop_bits"] for k, v in attacks.items() if k.endswith("_BDGL16") and "rop_bits" in v]
    matz = [v["rop_bits"] for k, v in attacks.items() if k.endswith("_MATZOV") and "rop_bits" in v]
    adps = [v["rop_bits"] for k, v in attacks.items() if k.endswith("_ADPS16") and "rop_bits" in v]

    min_bdgl = min(bdgl) if bdgl else None
    min_matz = min(matz) if matz else None
    min_adps = min(adps) if adps else None

    return {
        "name": case.name,
        "group": case.group,
        "n": case.n,
        "log2_q": round(case.log2_q, 3),
        "q_expr": case.q_expr,
        "secret": str(xs),
        "sigma": case.sigma,
        "attacks": attacks,
        "min_BDGL16_bits": min_bdgl,
        "min_MATZOV_bits": min_matz,
        "primal_ADPS16_bits": min_adps,
        "passes_128_BDGL16": (min_bdgl is not None and min_bdgl >= 128.0),
        "passes_128_MATZOV": (min_matz is not None and min_matz >= 128.0) if matz else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "note": case.note,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run malb/lattice-estimator audit across the full FHE-LLM stack.")
    ap.add_argument(
        "--estimator-dir",
        type=Path,
        default=Path(os.environ.get("LATTICE_ESTIMATOR_DIR", "./lattice-estimator")),
        help="Path to a clone of https://github.com/malb/lattice-estimator",
    )
    ap.add_argument(
        "--cases",
        choices=["all", "active", "ckks", "cf", "tfhe", "prefill"],
        default="all",
        help="Subset of parameter sets to evaluate",
    )
    ap.add_argument("--quick", action="store_true", help="Run primal_usvp (BDGL16 + ADPS16) only (~10x faster)")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    est_dir = args.estimator_dir.resolve()
    if not (est_dir / "estimator").is_dir():
        sys.exit(
            f"ERROR: malb/lattice-estimator not found at {est_dir}.\n"
            "Clone it with: git clone https://github.com/malb/lattice-estimator.git\n"
            "and pass --estimator-dir /path/to/lattice-estimator."
        )
    sys.path.insert(0, str(est_dir))

    group_filter = {
        "all": {"active_ckks", "active_cf", "active_tfhe", "prefill", "control"},
        "active": {"active_ckks", "active_cf", "active_tfhe"},
        "ckks": {"active_ckks"},
        "cf": {"active_cf", "control"},
        "tfhe": {"active_tfhe"},
        "prefill": {"prefill"},
    }[args.cases]

    selected = [c for c in build_cases() if c.group in group_filter]
    results = []
    for case in selected:
        print(f"[estimator] Evaluating {case.name} (n={case.n}, log2_q={case.log2_q:.3f})...", flush=True)
        rec = evaluate_case(case, quick=args.quick)
        print(
            f"  -> BDGL16={rec['min_BDGL16_bits']}b | MATZOV={rec['min_MATZOV_bits']}b | "
            f"ADPS16={rec['primal_ADPS16_bits']}b | elapsed={rec['elapsed_s']}s",
            flush=True,
        )
        results.append(rec)

    report = {
        "tool": "malb/lattice-estimator",
        "quick_mode": args.quick,
        "cases": results,
        "notes": [
            "Model: IND-CPA (single-party client owns sk; no decryptions returned to server).",
            "Pegasus-style CKKS<->TFHE switching is NOT IND-CPA^D secure (ePrint 2026/285).",
            "Circular security assumed for bootstrapping, key-switching, and CCMM s^2 relin keys.",
        ],
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[estimator] Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
