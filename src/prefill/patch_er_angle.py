#!/usr/bin/env python3
"""Idempotently patch pc-gpu dense.rs and stc_first.rs to support er_angle (setup.evalmod_amp == -16.0).
- Zero impact when evalmod_amp != -16.0 (100% backwards-compatible with nisrvv3 & standard FIDESlib EvalMod).
- When evalmod_post.is_empty() && evalmod_amp == -16.0:
  1. Sets ps.amp = -16.0 so EvalModPlan::program uses the verified 8-mult 7-level er_angle polynomial.
  2. Scales CtS by ER_RHO.sqrt() (0.8379818158757222f64.sqrt()) matching er_angle's input normalization.
  3. Compensates er_angle's exact 2^-6 amplitude in stc_first_output via +6 on the Pow2 post-factor (0 depth, 0 noise).
"""
from __future__ import annotations
import sys
from pathlib import Path

root = Path(sys.argv[1])
dense_p = root / "crates/pc-gpu/src/bts/dense.rs"
stcf_p = root / "crates/pc-gpu/src/bts/stc_first.rs"

# 1. Patch dense.rs
d = dense_p.read_text()
if "er_mode" not in d:
    old_ps = "        let ps = if setup.evalmod_post.is_empty() { PsPlan::from_coeffs(&setup.evalmod_coeffs)? } else { PsPlan::fbs(&setup.evalmod_coeffs, setup.evalmod_da_its, setup.evalmod_amp, &setup.evalmod_post)? };"
    new_ps = (
        "        let er_mode = setup.evalmod_post.is_empty() && setup.evalmod_amp == -16.0;\n"
        "        let mut ps = if setup.evalmod_post.is_empty() { PsPlan::from_coeffs(&setup.evalmod_coeffs)? } else { PsPlan::fbs(&setup.evalmod_coeffs, setup.evalmod_da_its, setup.evalmod_amp, &setup.evalmod_post)? };\n"
        "        if er_mode { ps.amp = -16.0; }\n"
        "        let er_cts = if er_mode { 0.8379818158757222f64.sqrt() } else { 1.0 };"
    )
    assert old_ps in d, "dense.rs ps line not found"
    d = d.replace(old_ps, new_ps, 1)

    old_f = "        let f = cts_stc_factors(n, (n / 2) as u32, setup.level_budget, setup.dim1, 1.0, super::stc::scale_dec(&st))?;"
    new_f = "        let f = cts_stc_factors(n, (n / 2) as u32, setup.level_budget, setup.dim1, er_cts, super::stc::scale_dec(&st))?;"
    assert old_f in d, "dense.rs f line not found"
    d = d.replace(old_f, new_f, 1)

    old_alt = "                Some(cts_stc_factors(n, (n / 2) as u32, ab, setup.dim1, 1.0, super::stc::scale_dec(&st))?.fides_layout())"
    new_alt = "                Some(cts_stc_factors(n, (n / 2) as u32, ab, setup.dim1, er_cts, super::stc::scale_dec(&st))?.fides_layout())"
    assert old_alt in d, "dense.rs alt line not found"
    d = d.replace(old_alt, new_alt, 1)

    dense_p.write_text(d)
    print(f"[patch_er_angle] Patched {dense_p}")
else:
    print(f"[patch_er_angle] Already patched {dense_p}")

# 2. Patch stc_first.rs
s = stcf_p.read_text()
if "er_shift" not in s:
    old_e = "        let e = pow2_exp(st.cor_factor << self.deg)?;"
    new_e = (
        "        let er_shift = if self.setup.evalmod_post.is_empty() && self.setup.evalmod_amp == -16.0 { 6 } else { 0 };\n"
        "        let e = pow2_exp(st.cor_factor << self.deg)? + er_shift;"
    )
    assert old_e in s, "stc_first.rs pow2_exp line not found"
    s = s.replace(old_e, new_e, 1)
    stcf_p.write_text(s)
    print(f"[patch_er_angle] Patched {stcf_p}")
else:
    print(f"[patch_er_angle] Already patched {stcf_p}")
