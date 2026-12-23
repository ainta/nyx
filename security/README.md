# Reproducible `malb/lattice-estimator` Security Audit

[`estimate_security.py`](estimate_security.py) reproduces every security estimate tabulated in [`SECURITY.md`](../SECURITY.md) Section 2 across all cryptographic components of the non-interactive FHE Llama-3.1-8B-Instruct stack:

- **`n32sph` CKKS main ring** ($N = 65{,}536$, $\log_2(QP) = 1{,}730$, uniform ternary, $\sigma = 3.19$)
- **`n32sph` bottom sparse key** ($N = 65{,}536$, $h = 32$, $q_0 P_{\text{sp}} = 307.6\text{ b}$ with wide-error shift $t = 181$)
- **`CF/CB` `dnum=2` linear-layer switch** ($n = 4{,}096$, $\log_2(QP) = 80$, uniform ternary, $\sigma = 3.2$)
- **`pc-tfhe` encrypted argmax bundle (`tmp/tk`):** `LWE` ($n = 840$, $p_0 = 268{,}042{,}241$, binary), `RingSwitch` ($n = 2{,}048$, ternary), `BSK`/`GLWE` ($n = 2{,}048$, $q = 2^{52}$, ternary + binary control), `RepackCols` ($n = 2{,}048$, $q = 2^{53}$), `RepackRing` ($n = 65{,}536$, $q = 2^{56}$)
- **Experimental Track-2 prefill (`CCMM`, `CCMM rswitch`) & rejected control (`CF dnum=1`)**

## How to Run

### Option A: `uv` + `passagemath-standard` (no system SageMath install required)

```bash
git clone https://github.com/malb/lattice-estimator.git /tmp/lattice-estimator

# Fast check (primal uSVP under BDGL16 + ADPS16 only, ~1-2 minutes):
uv run --with passagemath-standard python3 security/estimate_security.py \
    --estimator-dir /tmp/lattice-estimator --cases active --quick

# Full audit reproducing SECURITY.md (primal uSVP + dual hybrid under BDGL16, MATZOV, ADPS16; ~45-60 min CPU):
uv run --with passagemath-standard python3 security/estimate_security.py \
    --estimator-dir /tmp/lattice-estimator --cases all --out full_stack_security.json
```

### Option B: System SageMath (`sage -python`)

```bash
git clone https://github.com/malb/lattice-estimator.git /tmp/lattice-estimator
sage -python security/estimate_security.py \
    --estimator-dir /tmp/lattice-estimator --cases all --out full_stack_security.json
```

## Security Model Summary (matching `SECURITY.md`)

1. All active runtime keys clear **128-bit HE-Standard security** (`BDGL16 ≥ 129.34 b` on `n32sph`), and every Nyx-introduced TFHE and subring key clears **`MATZOV ≥ 133.54 b`** (`174.64 b` `MATZOV` / `148.34 b` Core-SVP on `d_num = 2` subring keys). Asymptotic `ADPS16` Core-SVP estimates (`95.19 b` on Perseus's `n32sph` main ring) are reported alongside `BDGL16` and `MATZOV`.
2. Confidentiality is **IND-CPA** under standard circular security assumptions with fixed-length execution eliminating early-EOS reaction oracles; see [`../SECURITY.md`](../SECURITY.md).
