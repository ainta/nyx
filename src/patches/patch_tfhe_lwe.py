#!/usr/bin/env python3
"""Idempotent patcher for upstream Perseus `crates/pc-gpu/src/tfhe.rs`.

Adds the five graph-safe TFHE/LWE helpers used by `nisrvv3` (HY1 v3 encrypted 128K argmax
and compact 17-bit `s_lwe` wire output):
  1. `lwe_lin_c`     — linear combination on bootstrap-input rows (n_lwe + 1 words mod p0 under s_lwe)
  2. `lwe_pbs`       — programmable bootstrap directly on rows staged in the switch's `lwe` buffer
  3. `native_ks_out` — key-switch `cb` native LWEs (s_br -> s_lwe) into device buffer `lwe` (CUDA-graph safe)
  4. `download_lwe`  — copy `cb` compact LWEs from device buffer `lwe` to host (run outside graph capture)
  5. `native_to_lwe` — convenience wrapper calling `native_ks_out` + `download_lwe`

Usage:
    python3 src/patches/patch_tfhe_lwe.py /path/to/perseus/crates/pc-gpu/src/tfhe.rs
"""
import sys
from pathlib import Path

ADD_LWE_PBS = r'''    /// `native_lin_c` on bootstrap-input rows (n_lwe + 1 words mod p0 under s_lwe: what `native_extract` leaves).
    /// A null `dst` writes rows `row0..row0 + b` of the switch's own bootstrap input (`lwe_pbs` reads it).
    #[allow(clippy::too_many_arguments)]
    pub fn lwe_lin_c<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, dst: *mut c_void, row0: usize, src_a: *const c_void, src_b: *const c_void, idx: *const c_void, b: usize, ca: u64, cb: u64, c: u64) -> Result<()> {
        if b == 0 || b > 65535 || (dst.is_null() && row0 + b > self.max) {
            return Err(shape("tfhe native", format!("lwe_lin of {b} rows at {row0} (capacity {})", self.max)));
        }
        let x = if dst.is_null() { (self.lwe.vptr_mut() as *mut u32).wrapping_add(row0 * (self.nl + 1)) as *mut c_void } else { dst };
        Self::go(ctx, s, &TfheArgs { op: tfhe_op::LWE_LIN, count: b as i32, i1: self.nl as i32, x, y: src_a, z: src_b, w: idx, q: self.p0, c: [ca, cb, c, 0, 0, 0, 0, 0], ..Default::default() })
    }

    /// The bootstrap of the `b` rows already in the switch's bootstrap input (`lwe_lin_c` with a null dst): LUT j of
    /// the `offsets.len()` interleaved ones into `dsts[j]` [b][n_br + 1] (native LWEs).
    #[allow(clippy::too_many_arguments)]
    pub fn lwe_pbs<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, b: usize, tv: *const c_void, offsets: &[u64], dsts: &[*mut c_void]) -> Result<()> {
        let (nb, nl, p0, qb) = (self.nb, self.nl, self.p0, self.p.q_br);
        let kl = offsets.len();
        if b == 0 || b > self.max || kl == 0 || dsts.len() != kl || (2 * nb * self.p.nu) % kl != 0 {
            return Err(shape("tfhe native", format!("lwe_pbs of {b} LWEs, {kl} LUTs / {} outputs (capacity {})", dsts.len(), self.max)));
        }
        let nu = self.p.nu as u64;
        let mut cx = [0u64; 8];
        cx[5] = nu;
        cx[6] = self.pbs_c[6];
        cx[7] = self.pbs_c[7];
        let mut pbs_c = self.pbs_c;
        pbs_c[5] = nu;
        self.rotate_init(ctx, s, b, tv, 0, kl, &cx, pbs_c)?;
        let pb = TfheArgs { n: nb as i32, count: b as i32, i1: nl as i32, q: qb, ..Default::default() };
        for (j, (&off, &d)) in offsets.iter().zip(dsts).enumerate() {
            Self::go(ctx, s, &TfheArgs { op: tfhe_op::PBS_EXTRACT, x: d, y: self.acc.vptr(), m: pc_tfhe::gadget::fixed_ratio(p0, qb), c: [off, p0, 0, 0, j as u64, nu, cx[6], cx[7]], ..pb })?;
        }
        Ok(())
    }

'''

ADD_COMPACT_OUT = r'''    /// Key switch `cb` native LWEs (under s_br) to compact LWEs under s_lwe (in device buffer `lwe`, graph-safe).
    pub fn native_ks_out<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, lt_: &'a lt::Lt, src: *const c_void, cb: usize) -> Result<()> {
        if cb == 0 || cb > self.max || self.cksk.is_none() {
            return Err(shape("tfhe native", format!("native_ks_out of {cb} rows (cap {})", self.max)));
        }
        self.native_ks(ctx, s, lt_, src, cb)
    }

    /// Download `cb` compact LWEs (n_lwe + 1 words each) from device buffer `lwe` (run outside CUDA graph capture).
    pub fn download_lwe(&self, s: &Stream<Compute>, cb: usize) -> Result<Vec<u32>> {
        Ok(self.lwe.download_range(s, 0, cb * (self.nl + 1))?)
    }

    /// Key switch `cb` native LWEs (under s_br) to compact LWEs under s_lwe (n_lwe + 1 words each) and download.
    pub fn native_to_lwe<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, lt_: &'a lt::Lt, src: *const c_void, cb: usize) -> Result<Vec<u32>> {
        self.native_ks_out(ctx, s, lt_, src, cb)?;
        self.download_lwe(s, cb)
    }

'''


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} <path/to/crates/pc-gpu/src/tfhe.rs>")
    p = Path(sys.argv[1])
    s = p.read_text()
    changed = False

    if "pub fn lwe_lin_c" not in s:
        anchor = "    /// p0 (the native LWEs' modulus).\n"
        assert s.count(anchor) == 1, f"anchor not found uniquely in {p}: {anchor!r}"
        s = s.replace(anchor, ADD_LWE_PBS + anchor)
        changed = True

    if "pub fn native_ks_out" not in s:
        anchor = "    /// The LWE key switch of `cb` LWEs `src` [cb][n_in + 1] into `lwe` [cb][n_lwe + 1]:"
        assert s.count(anchor) == 1, f"anchor not found uniquely in {p}: {anchor!r}"
        s = s.replace(anchor, ADD_COMPACT_OUT + anchor)
        changed = True

    if changed:
        p.write_text(s)
        print(f"Patched {p}")
    else:
        print(f"Already patched: {p}")


if __name__ == "__main__":
    main()
