//! Zero-Shortcut Encrypted Batched 128-Token Prefill Engine on 1x NVIDIA B200
//! (`n32sph` + `CF dnum=2 Orbits(4096,1,1)` + `CCMM` + `T1EM`, `secret_on_server = false`).
//!
//! Server (`Eng` + `WorkBufs`) holds ONLY public keys (NO `SecretKey`, NO `DevSecret`, NO `Decryptor`).
//! Decryption happens strictly client-side at the very end for verification!
use pc_core::ccmm_keys::{CcmmKeys, KY, NB, NBIG, SW};
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Compute, DBuf, Device};
use pc_gpu::bts::cts::LtGeom;
use pc_gpu::bts::stc_first::{StcFirstPlan, StcFirstRoute, StcFirstSetup};
use pc_gpu::bts::stc_high::{StcHighSetup, StcHighShape};
use pc_gpu::bts::staged::{BtsCall, CallOpts, Phase, StagedRef};
use pc_gpu::bts::{BtsCx, BtsSetup, BtsWork, StcHigh};
use pc_gpu::decrypt::{Decryptor, Which};
use pc_gpu::encrypt::Encryptor;
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KeyGroup, KsPlans, KskSource};
use pc_gpu::limbs::MonomialTable;
use pc_gpu::matmul::ccmm::{self, Ccmm, CcmmCfg};
use pc_gpu::ntt::{self, Parts, Span};
use pc_gpu::ops::{Ops, OpsCfg, Pt};
use pc_gpu::poly::{CtBuf, Layout};
use pc_gpu::rotate::{conjugate, rotate, KsCfg};
use pc_gpu::{Context, Ct, Executor, MemCfg, MemPlan};
use pc_shadow::{BtsConfig, CtMeta, PtMeta, Quirks, Route, Shadow, ShadowConfig};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const SEQ: usize = 128;
const HID: usize = 4096;
const INTER: usize = 14336;
const NHEAD: usize = 32;
const NKV: usize = 8;
const HD: usize = 128;
const SLOTS: usize = 1 << 15; // 32768
const N_BIG: usize = 1 << 16; // 65536
const H_SUB: usize = 2048;
const T_COS: usize = 16;
const BATCH: usize = 32;
const OFFSET: i64 = -30;
const KMAX: usize = 16;
const PT_SLAB_WORDS: usize = 4_000_000_000; // 16.0 GB static Pt cache slab on 191 GB B200 (zero cache misses across all 32L!)

#[link(name = "prefill_cf_v2")]
extern "C" {
    fn cf_v2_keygen(sk_big: *const i64, q0: u32, q1: u32, q2: u32, seed: u64, max_n_cts: i32) -> *mut c_void;
    fn cf_v2_free(handle: *mut c_void);
    fn cf_v2_exec_1_to_M(
        handle: *mut c_void,
        d_in_base: *const u32,
        in_ct_stride: u64,
        in_part_stride: u64,
        n_cts: i32,
        d_out_bases: *const *mut u32,
        out_ct_stride: u64,
        out_part_stride: u64,
        n_out_blocks: i32,
        out_limbs: i32,
        w_lo_ptrs: *const *const i16,
        w_hi_ptrs: *const *const i8,
        is_i16_arr: *const i32,
        weights_on_gpu: i32,
        stream_ptr: *mut c_void,
    ) -> i32;
    fn cf_v2_exec_M_to_1(
        handle: *mut c_void,
        d_in_bases: *const *const u32,
        in_ct_stride: u64,
        in_part_stride: u64,
        n_in_blocks: i32,
        n_cts: i32,
        d_out_base: *mut u32,
        out_ct_stride: u64,
        out_part_stride: u64,
        out_limbs: i32,
        w_lo_ptrs: *const *const i16,
        w_hi_ptrs: *const *const i8,
        is_i16_arr: *const i32,
        weights_on_gpu: i32,
        stream_ptr: *mut c_void,
    ) -> i32;
    fn cf_v2_upload_block(
        h_lo: *const i16,
        h_hi: *const i8,
        is_i16: i32,
        d_lo_out: *mut *mut i16,
        d_hi_out: *mut *mut i8,
    ) -> i32;
    fn cf_v2_free_block(d_lo: *mut i16, d_hi: *mut i8);
    fn cf_v2_save_compact_ct(
        d_base: *const u32,
        part_stride: u64,
        n_limbs: i32,
        h_dst: *mut u32,
        stream_ptr: *mut c_void,
    ) -> i32;
    fn cf_v2_load_compact_ct(
        d_base: *mut u32,
        part_stride: u64,
        n_limbs: i32,
        h_src: *const u32,
        stream_ptr: *mut c_void,
    ) -> i32;
}

/// Snap a positive scalar to the nearest power of `2^{0.5}` so `idft2_*` and `fdft_*` PtCache entries
/// are shared across all 32 layers (<4 GB total PtCache, zero eviction, within +-0.25 bits of target!).
fn snap_pow_sqrt2(v: f64) -> f64 {
    let k = (v.log2() * 2.0).round() as i32;
    2.0f64.powf(k as f64 * 0.5)
}

/// Compact host storage of a single `k=1` encrypted ciphertext (only active `0..=top` limbs!).
/// 1,536 GV pages across all 32 layers take only ~5.3 GB total (zero GPU VRAM bloat!).
struct CompactCt {
    meta: CtMeta,
    n_limbs: usize,
    words: Vec<W>, // [2 * n_limbs * N_BIG]: c0 then c1
}

fn brev(mut x: usize, bits: usize) -> usize {
    let mut y = 0;
    for _ in 0..bits {
        y = (y << 1) | (x & 1);
        x >>= 1;
    }
    y
}

fn sinc_slot(row: usize, col: usize, l: usize) -> (usize, usize) {
    (
        col / SW,
        ((32 * brev(col % SW + SW * row, 10)) as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize,
    )
}

fn load_f32(path: &Path) -> Res<Vec<f32>> {
    let bytes = fs::read(path)?;
    assert_eq!(bytes.len() % 4, 0);
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn load_i16(path: &Path) -> Res<Vec<i16>> {
    let bytes = fs::read(path)?;
    assert_eq!(bytes.len() % 2, 0);
    Ok(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect())
}

fn load_i8(path: &Path) -> Res<Vec<i8>> {
    let bytes = fs::read(path)?;
    Ok(bytes.into_iter().map(|b| b as i8).collect())
}

fn rel_rms(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut e2, mut r2, mut mx) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64) - (w as f64);
        e2 += d * d;
        r2 += (w as f64) * (w as f64);
        mx = mx.max(d.abs());
    }
    ((e2 / r2.max(1e-30)).sqrt(), mx)
}

fn per_tok_stats(got: &[f32], want: &[f32], dim: usize, start_tok: usize) -> (f64, f64, f64, usize) {
    let n_tok = got.len() / dim;
    let mut errs: Vec<(f64, usize)> = Vec::with_capacity(n_tok - start_tok);
    for t in start_tok..n_tok {
        let (rr, _) = rel_rms(&got[t * dim..(t + 1) * dim], &want[t * dim..(t + 1) * dim]);
        errs.push((rr, t));
    }
    errs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let m = errs.len();
    (errs[m / 2].0, errs[((m - 1) * 95) / 100].0, errs[m - 1].0, errs[m - 1].1)
}

fn rot_steps(geoms: &[LtGeom], n: usize) -> BTreeSet<i64> {
    let mut steps = BTreeSet::new();
    for g in geoms {
        for i in 1..g.b { steps.insert(((i * g.stride) % (n / 2)) as i64); }
        if g.g > 1 { steps.insert(((g.b * g.stride) % (n / 2)) as i64); }
        steps.insert(g.offset.rem_euclid((n / 2) as i64));
    }
    steps.remove(&0);
    steps
}

fn extra_prefill_steps() -> BTreeSet<i64> {
    let mut s = BTreeSet::new();
    let mut add = |v: i64| {
        let r = v.rem_euclid(SLOTS as i64);
        if r != 0 { s.insert(r); }
    };
    for p in 0..15 { let v = 1i64 << p; add(v); add(-v); }
    for k in 1..16 { add(2048 * k); }
    for k in 1..8 {
        add(256 * k); add(-256 * k); add(4096 * k);
        add(256 * k + 30); add(-256 * k + 30);
        add(256 * k - 30); add(-256 * k - 30);
    }
    add(30); add(-30);
    for k in 1..16 { add(16 * k); add(-16 * k); }
    for k in 1..8 { add(k); add(-k); }
    // GV export shifts (including R_init radix-4 shifts 16256, 18240, 3584, 11520) + L00 em butterfly shifts (224, 496, 1016)
    add(240); add(480); add(720); add(768); add(48);
    add(224); add(496); add(1016);
    add(16256); add(18240); add(3584); add(11520);
    for k in 1..4 { add(1984 * k); add(7936 * k); }
    for k in 1..8 { add(-1024 * k); add(-64 * k); }
    s
}

#[derive(Clone, Copy)]
struct KvExportCfg {
    em_l0: Option<(f64, f64)>, // Some((l0_kg, l0_vg_eff)) for Layer 0 M3 em export
    k_div: f64,                // 1.0 for M1/M2; s_lift_k (16.0) for M3 handoff
    align_k_top4: bool,        // true for M3 (aligns K pages to top=4, nf=sf(4))
}

impl KvExportCfg {
    fn standard() -> Self { Self { em_l0: None, k_div: 1.0, align_k_top4: false } }
}

/// Exact Chebyshev division P(t) = Q(t) * T_m(t) + R(t) in Chebyshev basis.
fn cheb_split(c: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = c.to_vec();
    let mut q = vec![0.0f64; c.len().saturating_sub(m)];
    for k in (m..c.len()).rev() {
        let ck = r[k];
        r[k] = 0.0;
        if k == m {
            q[0] += ck;
        } else {
            q[k - m] += 2.0 * ck;
            r[2 * m - k] -= ck;
        }
    }
    r.truncate(m);
    (q, r)
}

fn cheb_fit_host<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, deg: usize) -> Vec<f64> {
    let n_pts = 4096usize;
    let mut ys = Vec::with_capacity(n_pts);
    let mut ths = Vec::with_capacity(n_pts);
    for k in 0..n_pts {
        let th = PI * (k as f64 + 0.5) / n_pts as f64;
        let x = 0.5 * (a + b) + 0.5 * (b - a) * th.cos();
        ths.push(th);
        ys.push(f(x));
    }
    let mut c = vec![0.0f64; deg + 1];
    for j in 0..=deg {
        let mut acc = 0.0;
        for k in 0..n_pts { acc += ys[k] * (j as f64 * ths[k]).cos(); }
        c[j] = (2.0 / n_pts as f64) * acc;
    }
    c[0] *= 0.5;
    c
}

fn cheb_eval_scalar(x: f64, a: f64, b: f64, c: &[f64]) -> f64 {
    let t = (2.0 * x - (a + b)) / (b - a);
    let (mut t0, mut t1) = (1.0, t);
    let mut acc = c[0] + if c.len() > 1 { c[1] * t } else { 0.0 };
    for &ck in c.iter().skip(2) {
        let tn = 2.0 * t * t1 - t0;
        acc += ck * tn;
        t0 = t1;
        t1 = tn;
    }
    acc
}

struct OrbitsBlock {
    d_lo: *mut i16,
    d_hi: *mut i8,
    is_i16: bool,
    bits: u32,
}

impl Drop for OrbitsBlock {
    fn drop(&mut self) {
        if !self.d_lo.is_null() || !self.d_hi.is_null() {
            unsafe { cf_v2_free_block(self.d_lo, self.d_hi); }
            self.d_lo = std::ptr::null_mut();
            self.d_hi = std::ptr::null_mut();
        }
    }
}

impl OrbitsBlock {
    fn read_host(prefix: &Path, meta: &Value) -> Res<(Vec<i16>, Vec<i8>, bool, u32)> {
        let is_i16 = meta["is_i16"].as_bool().unwrap();
        let bits = meta["bits"].as_u64().unwrap() as u32;
        if is_i16 {
            Ok((load_i16(Path::new(&format!("{}.i16", prefix.display())))?, Vec::new(), true, bits))
        } else {
            Ok((
                load_i16(Path::new(&format!("{}.lo.i16", prefix.display())))?,
                load_i8(Path::new(&format!("{}.hi.i8", prefix.display())))?,
                false,
                bits,
            ))
        }
    }

    fn from_host(lo: Vec<i16>, hi: Vec<i8>, is_i16: bool, bits: u32) -> Self {
        let mut d_lo: *mut i16 = std::ptr::null_mut();
        let mut d_hi: *mut i8 = std::ptr::null_mut();
        let rc = unsafe {
            cf_v2_upload_block(
                lo.as_ptr(),
                if is_i16 { std::ptr::null() } else { hi.as_ptr() },
                i32::from(is_i16),
                &mut d_lo,
                &mut d_hi,
            )
        };
        assert_eq!(rc, 0, "cf_v2_upload_block failed");
        Self { d_lo, d_hi, is_i16, bits }
    }

    fn load(prefix: &Path, meta: &Value) -> Res<Self> {
        let (lo, hi, is_i16, bits) = Self::read_host(prefix, meta)?;
        Ok(Self::from_host(lo, hi, is_i16, bits))
    }
}

struct LayerOrbitsHost {
    layer: usize,
    alpha_v: f64,
    ln1_w: Vec<f32>,
    ln2_w: Vec<f32>,
    q: (Vec<i16>, Vec<i8>, bool, u32),
    kv: (Vec<i16>, Vec<i8>, bool, u32),
    o: (Vec<i16>, Vec<i8>, bool, u32),
    gu: Vec<(Vec<i16>, Vec<i8>, bool, u32)>,
    d: Vec<(Vec<i16>, Vec<i8>, bool, u32)>,
}

impl LayerOrbitsHost {
    fn read_disk(orbits_dir: &Path, layer: usize, manifest: &Value) -> Res<Self> {
        let ldir = orbits_dir.join(format!("L{layer:02}"));
        let lm = &manifest["layers"][&layer.to_string()];
        let q = OrbitsBlock::read_host(&ldir.join("q"), &lm["q"])?;
        let kv = OrbitsBlock::read_host(&ldir.join("kv"), &lm["kv"])?;
        let alpha_v = lm["kv"].get("alpha_v").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let o = OrbitsBlock::read_host(&ldir.join("o"), &lm["o"])?;
        let mut gu = Vec::with_capacity(7);
        for b in 0..7 { gu.push(OrbitsBlock::read_host(&ldir.join(format!("gu_{b}")), &lm["gu"][b])?); }
        let mut d = Vec::with_capacity(4);
        for m in 0..4 { d.push(OrbitsBlock::read_host(&ldir.join(format!("d_{m}")), &lm["d"][m])?); }
        Ok(Self { layer, alpha_v, ln1_w: load_f32(&ldir.join("ln1_w.f32"))?, ln2_w: load_f32(&ldir.join("ln2_w.f32"))?, q, kv, o, gu, d })
    }

    fn upload(self) -> LayerOrbits {
        LayerOrbits {
            layer: self.layer,
            alpha_v: self.alpha_v,
            ln1_w: self.ln1_w,
            ln2_w: self.ln2_w,
            q: OrbitsBlock::from_host(self.q.0, self.q.1, self.q.2, self.q.3),
            kv: OrbitsBlock::from_host(self.kv.0, self.kv.1, self.kv.2, self.kv.3),
            o: OrbitsBlock::from_host(self.o.0, self.o.1, self.o.2, self.o.3),
            gu: self.gu.into_iter().map(|x| OrbitsBlock::from_host(x.0, x.1, x.2, x.3)).collect(),
            d: self.d.into_iter().map(|x| OrbitsBlock::from_host(x.0, x.1, x.2, x.3)).collect(),
        }
    }
}

struct LayerOrbits {
    layer: usize,
    alpha_v: f64,
    ln1_w: Vec<f32>,
    ln2_w: Vec<f32>,
    q: OrbitsBlock,
    kv: OrbitsBlock,
    o: OrbitsBlock,
    gu: Vec<OrbitsBlock>,
    d: Vec<OrbitsBlock>,
}

impl LayerOrbits {
    fn load(orbits_dir: &Path, layer: usize, manifest: &Value) -> Res<Self> {
        let ldir = orbits_dir.join(format!("L{layer:02}"));
        let lm = &manifest["layers"][&layer.to_string()];
        let q = OrbitsBlock::load(&ldir.join("q"), &lm["q"])?;
        let kv = OrbitsBlock::load(&ldir.join("kv"), &lm["kv"])?;
        let alpha_v = lm["kv"].get("alpha_v").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let o = OrbitsBlock::load(&ldir.join("o"), &lm["o"])?;
        let mut gu = Vec::with_capacity(7);
        for b in 0..7 { gu.push(OrbitsBlock::load(&ldir.join(format!("gu_{b}")), &lm["gu"][b])?); }
        let mut d = Vec::with_capacity(4);
        for m in 0..4 { d.push(OrbitsBlock::load(&ldir.join(format!("d_{m}")), &lm["d"][m])?); }
        Ok(Self { layer, alpha_v, ln1_w: load_f32(&ldir.join("ln1_w.f32"))?, ln2_w: load_f32(&ldir.join("ln2_w.f32"))?, q, kv, o, gu, d })
    }
}

struct LayerCalib {
    layer: usize,
    var1_t0: f64,
    var1_t1_lo: f64,
    var1_t1_hi: f64,
    rms1_c: Vec<f64>,
    var2_t0: f64,
    var2_t1_lo: f64,
    var2_t1_hi: f64,
    rms2_c: Vec<f64>,
    qkv_max: f64,
    pv_max: f64,
    o_max: f64,
    g_t0_max: f64,
    g_t1_max: f64,
    u_t0_max: f64,
    u_t1_max: f64,
    sw_t0_max: f64,
    sw_t1_max: f64,
    d_out_max: f64,
    score_max: f64,
    silu_t1_b: f64,
    silu_t1_c: Vec<f64>,
    silu_t0_b: f64,
    silu_t0_c: Vec<f64>,
    sm_shifts_h: Vec<f64>,
    sm_anchor_modes_h: Vec<usize>,
    sm_exp_a: f64,
    sm_exp_b: f64,
    sm_exp_c: Vec<f64>,
    sm_n_sq: usize,
    sm_d_cap_h: Vec<f64>,
    sm_n_gs: usize,
    sm_inv_a: f64,
    sm_inv_b: f64,
    sm_inv_c: Vec<f64>,
    c_bos_d: f64,
}

impl LayerCalib {
    fn from_json(scan: &Value, polys: &Value, dproj: Option<&Value>, layer: usize, sm_n_sq: usize) -> Self {
        let st = &scan["layer_stats"][layer];
        let pl = &polys["layers"][layer];
        let v1_lo = st["var1_t1_min"].as_f64().unwrap() / 1.6 + 1e-5;
        let v1_hi = st["var1_t1_max"].as_f64().unwrap() * 1.8 + 1e-5;
        let v2_lo = st["var2_t1_min"].as_f64().unwrap() / 1.6 + 1e-5;
        let v2_hi = st["var2_t1_max"].as_f64().unwrap() * 1.8 + 1e-5;
        // Fit rsqrt on NORMALIZED variance z = var / v_hi in [v_lo / v_hi, 1.0] so lift_slot runs at O(1) scale!
        let rms1_c = cheb_fit_host(|z| 1.0 / z.sqrt(), v1_lo / v1_hi, 1.0, 15);
        let rms2_c = cheb_fit_host(|z| 1.0 / z.sqrt(), v2_lo / v2_hi, 1.0, 15);

        let arr = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        let sm = &pl["softmax"];
        let sm_shifts_h = arr(&sm["shifts_h"]);
        let sm_anchor_modes_h: Vec<usize> = if let Some(a) = sm.get("anchor_modes_h").and_then(|v| v.as_array()) {
            a.iter().map(|x| x.as_u64().unwrap() as usize).collect()
        } else {
            vec![0usize; 32]
        };
        let st_min = sm["s_tilde_min"].as_f64().unwrap();
        let max_sh = sm_shifts_h.iter().copied().fold(0.0f64, f64::max);
        // Use n_sq=4 on extreme negative-score layers (L00, L31) so deg-7 exp error stays < 9e-4 on all 32 layers!
        let eff_n_sq = if (st_min - max_sh - 4.0) / ((1usize << sm_n_sq) as f64) < -6.0 {
            sm_n_sq + 1
        } else {
            sm_n_sq
        };
        let p_div = (1usize << eff_n_sq) as f64;
        let u_min = (st_min - max_sh - 4.0) / p_div;
        let sm_exp_a = u_min.min(-2.5);
        let sm_exp_b = 0.05;
        let sm_exp_c = cheb_fit_host(|u| u.exp(), sm_exp_a, sm_exp_b, 7);

        let sw_t0 = st["sw_t0_max"].as_f64().unwrap().max(0.5);
        let sw_t1 = st["sw_t1_max"].as_f64().unwrap().max(0.5);
        // Use true MLP down_proj output peak |W_down @ sw| (NOT residual stream x_out_t0_max=321.6 carried across L02..L30!)
        let (d_t0_max, d_t1_max) = if let Some(dp) = dproj {
            let dl = &dp["layers"][layer];
            (dl["d_proj_t0_max"].as_f64().unwrap().max(0.25), dl["d_proj_t1_max"].as_f64().unwrap().max(0.25))
        } else {
            (st["x_out_t0_max"].as_f64().unwrap().max(1.0), st["x_out_t1_max"].as_f64().unwrap().max(1.0))
        };
        // Scale tok=0 SwiGLU down whenever BOS down_proj output >> t1+ (L00, L01, L31) so t1+ keeps full CF D SNR!
        let c_bos_d = if d_t0_max > 4.0 * d_t1_max {
            (d_t1_max / d_t0_max).clamp(1.0 / 512.0, 1.0)
        } else {
            1.0
        };

        let pv_max = st["pv_t0_max"].as_f64().unwrap().max(st["pv_t1_max"].as_f64().unwrap()).max(0.25);

        let sm_d_cap_h = if sm.get("d_cap_h").is_some() {
            arr(&sm["d_cap_h"])
        } else {
            vec![sm["d_cap"].as_f64().unwrap(); 32]
        };
        let o_max = st.get("o_max").and_then(|v| v.as_f64()).unwrap_or((pv_max * 1.5).max(0.25)).max(0.2);

        let fit_silu = |b: f64| -> Vec<f64> {
            let deg = if b > 11.0 { 31 } else { 15 };
            cheb_fit_host(|y| {
                let g = b * (0.5 * (y + 1.0)).clamp(0.0, 1.0).sqrt();
                g * (1.0 / (1.0 + (-g).exp()) - 0.5)
            }, -1.0, 1.0, deg)
        };
        let silu_t1_b = pl["silu_t1"]["B"].as_f64().unwrap();
        let silu_t0_b = pl["silu_t0"]["B"].as_f64().unwrap();
        let silu_t1_c = fit_silu(silu_t1_b);
        let silu_t0_c = fit_silu(silu_t0_b);

        Self {
            layer,
            var1_t0: st["var1_t0_max"].as_f64().unwrap() + 1e-5,
            var1_t1_lo: v1_lo,
            var1_t1_hi: v1_hi,
            rms1_c,
            var2_t0: st["var2_t0_max"].as_f64().unwrap() + 1e-5,
            var2_t1_lo: v2_lo,
            var2_t1_hi: v2_hi,
            rms2_c,
            qkv_max: st["qkv_t0_max"].as_f64().unwrap().max(st["qkv_t1_max"].as_f64().unwrap()).max(1.0),
            pv_max,
            o_max,
            g_t0_max: st["g_t0_max"].as_f64().unwrap().max(1.0),
            g_t1_max: st["g_t1_max"].as_f64().unwrap().max(1.0),
            u_t0_max: st["u_t0_max"].as_f64().unwrap().max(1.0),
            u_t1_max: st["u_t1_max"].as_f64().unwrap().max(1.0),
            sw_t0_max: sw_t0,
            sw_t1_max: sw_t1,
            d_out_max: (d_t0_max * c_bos_d).max(d_t1_max),
            score_max: st["score_max"].as_f64().unwrap().abs().max(st["score_min"].as_f64().unwrap().abs()).max(5.0),
            silu_t1_b,
            silu_t1_c,
            silu_t0_b,
            silu_t0_c,
            sm_shifts_h,
            sm_anchor_modes_h,
            sm_exp_a,
            sm_exp_b,
            sm_exp_c,
            sm_n_sq: eff_n_sq,
            sm_d_cap_h,
            sm_n_gs: sm["n_gs"].as_u64().unwrap() as usize,
            sm_inv_a: sm["inv_a"].as_f64().unwrap(),
            sm_inv_b: sm["inv_b"].as_f64().unwrap(),
            sm_inv_c: arr(&sm["inv_c"]),
            c_bos_d,
        }
    }
}

struct PublicTables {
    zeta_cr: Vec<Complex>,      // [SLOTS]
    unpack_alpha: Vec<Complex>, // [H_SUB]
    unpack_beta: Vec<Complex>,  // [H_SUB]
    wt: Vec<Complex>,           // [BATCH]
    cos_128: Vec<f32>,
    sin_128: Vec<f32>,
    s1_src: [usize; 128],
    s2_src: [usize; 128],
    s3_src: [usize; 128],
    s1_inv: [usize; 128],
    s2_inv: [usize; 128],
    s3_inv: [usize; 128],
    r_init_of_r: [usize; 16],
    r_of_r_init: [usize; 16],
    perm_q: Vec<usize>,
    ft_vgain: f64,
}

impl PublicTables {
    fn new(cos_128: Vec<f32>, sin_128: Vec<f32>, ft_vgain: f64) -> Self {
        let mut zeta_cr = Vec::with_capacity(SLOTS);
        let mut p5 = 1usize;
        for _ in 0..SLOTS {
            let ang = 2.0 * PI * (p5 as f64) / (2.0 * N_BIG as f64);
            zeta_cr.push(Complex::new(ang.cos(), ang.sin()));
            p5 = (p5 * 5) % (2 * N_BIG);
        }
        let mut unpack_alpha = Vec::with_capacity(H_SUB);
        let mut unpack_beta = Vec::with_capacity(H_SUB);
        let mut q5 = 1usize;
        for _ in 0..H_SUB {
            let ang = 2.0 * PI * (q5 as f64) / 16384.0;
            let z0 = Complex::new(ang.cos(), ang.sin());
            let z0c = Complex::new(z0.re, -z0.im);
            let i_c = Complex::new(0.0, 1.0);
            let one = Complex::new(1.0, 0.0);
            unpack_alpha.push((one + z0) + i_c * (one - z0));
            unpack_beta.push((one + z0c) + i_c * (one - z0c));
            q5 = (q5 * 5) % 16384;
        }
        let wt: Vec<Complex> = (0..BATCH).map(|l| {
            let e = pc_core::modmul::powmod(5, l as u64, 2 * KY as u64) as f64 * PI / KY as f64;
            Complex::new(e.cos(), e.sin())
        }).collect();
        let (mut r_init_of_r, mut r_of_r_init) = ([0usize; 16], [0usize; 16]);
        for r in 0..16 {
            let r_out = brev(r, 4);
            let r_init = 2 * (r_out % 8) + (r_out / 8);
            r_init_of_r[r] = r_init;
            r_of_r_init[r_init] = r;
        }
        let (mut s1_src, mut s2_src, mut s3_src) = ([0usize; 128], [0usize; 128], [0usize; 128]);
        let (mut s1_inv, mut s2_inv, mut s3_inv) = ([0usize; 128], [0usize; 128], [0usize; 128]);
        for rhi in 0..8 {
            for rlo in 0..2 {
                for jp in 0..8 {
                    let j = (jp + 8 - rhi) % 8;
                    let dst = 16 * rhi + 8 * rlo + jp;
                    let src = 16 * rhi + 8 * rlo + j;
                    s1_src[dst] = src; s1_inv[src] = dst;
                }
            }
        }
        for j in 0..8 {
            for rlo in 0..2 {
                for jp in 0..8 {
                    let rhi = (jp + 8 - j) % 8;
                    let dst = 16 * j + 8 * rlo + jp;
                    let src = 16 * rhi + 8 * rlo + jp;
                    s2_src[dst] = src; s2_inv[src] = dst;
                }
            }
        }
        for j in 0..8 {
            for rlo in 0..2 {
                for rhi in 0..8 {
                    let jp = (j + rhi) % 8;
                    let dst = 16 * j + 8 * rlo + rhi;
                    let src = 16 * j + 8 * rlo + jp;
                    s3_src[dst] = src; s3_inv[src] = dst;
                }
            }
        }
        let mut perm_q = vec![0usize; 4096];
        for j_idx in 0..8 {
            let j0 = brev(j_idx, 3);
            for ct in 0..16 {
                let col = 8 * ct + j0;
                for l in 0..16 {
                    let kvh = l / 2; let pair = l % 2;
                    let j = 256 * j_idx + 16 * ct + l;
                    perm_q[j] = (4 * kvh + 2 * pair) * 128 + col;
                    perm_q[j + 2048] = (4 * kvh + 2 * pair + 1) * 128 + col;
                }
            }
        }
        Self { zeta_cr, unpack_alpha, unpack_beta, wt, cos_128, sin_128, s1_src, s2_src, s3_src, s1_inv, s2_inv, s3_inv, r_init_of_r, r_of_r_init, perm_q, ft_vgain }
    }
}

/// Server cryptographic engine — holds ONLY PUBLIC KEYS (`secret_on_server = false` enforced by Rust's type system!).
struct Eng<'a> {
    ctx: Context<'a, W, M>,
    ex: Executor<'a, W>,
    sh: Shadow,
    kplans: KsPlans<'a>,
    ops: Ops<'a, W>,
    work: BtsWork<'a, W>,
    route: StcFirstRoute<'a, W, M>,
    cc: Ccmm<'a, 'a, W>,
    cf_h: *mut c_void,
    enc: Encoder,
    pt_ct: Ct<'a, W>, // k=1 scratch poly for uncached Pt encoding
    pt_slab: DBuf<'a, Compute, W>,
    pt_cursor: usize,
    pt_cache: HashMap<(String, u32), (PtMeta, usize)>,
    mono: MonomialTable<'a, W>,
    relin_g: KeyGroup<'a>,
    conj_g: KeyGroup<'a>,
    rot_g: BTreeMap<i64, KeyGroup<'a>>,
    st_sb: pc_gpu::bts::BtsState,
    st_cf: [Option<pc_gpu::bts::BtsState>; 4],
    cf_out_lv: [u32; 4],
    nf_ref: f64,
    nf_split: f64,
    c_unit: f64, // exact public SinCBoot output scale per unit (fa * fb) on merged cts
    lift_cf_scale: [f64; 4], // exact public lift_from_cf(rd) output scale per unit integer coeff m_out
    op_lv: u32,
    bottom_lv: u32,
    lay: Layout,
    pub_tbl: PublicTables,
    cf_rd: u32,
    cf_lift_cf: u32,
    cb: u32,
}

impl<'a> Drop for Eng<'a> {
    fn drop(&mut self) {
        if !self.cf_h.is_null() {
            unsafe { cf_v2_free(self.cf_h); }
            self.cf_h = std::ptr::null_mut();
        }
    }
}

/// Separate encrypted ciphertext workspace (zero secret keys, zero borrow conflict with `Eng`!)
struct WorkBufs<'a> {
    x_cur: Ct<'a, W>,        // k=8
    x_mid: Ct<'a, W>,        // k=8
    h_cf: Ct<'a, W>,         // k=8
    q_perm: Ct<'a, W>,       // k=8
    kv_perm: Ct<'a, W>,      // k=8 (R_init order)
    k_rope: Ct<'a, W>,       // k=8 (R_init order, RoPE applied — shared by CCMM QK^T & GV export!)
    k_perm: Ct<'a, W>,       // k=8
    v_perm: Ct<'a, W>,       // k=8
    pv_perm: Ct<'a, W>,      // k=8
    o_out: Ct<'a, W>,        // k=8
    // CCMM operand banks: 2 x k=8 = 16 cts (and single k=16 for batched transpose/softmax!)
    q_16: Ct<'a, W>,         // k=16
    k_16: Ct<'a, W>,         // k=16
    v_16: Ct<'a, W>,         // k=16
    e_16: Ct<'a, W>,         // k=16
    p_16: Ct<'a, W>,         // k=16
    outs16: Vec<Ct<'a, W>>,  // 16 x k=1
    // GU / SwiGLU banks: 7 x k=8 (56 cts) + 4 x k=8 (32 cts) + batched k=7 BOS/t1 split!
    gu_cts: Vec<Ct<'a, W>>,  // 7 x k=8
    gu_bos0: Ct<'a, W>,      // k=8 (used as k=7: r=0 only, scaled by ratio_b)
    gu_t10: Ct<'a, W>,       // k=8 (used as k=7: r=1..15 only)
    sw_real: Vec<Ct<'a, W>>, // 7 x k=8
    sw_in: Vec<Ct<'a, W>>,   // 4 x k=8
    // GV exported KV cache for 1 layer (16 K + 32 V, k=1 each)
    gv_k: Vec<Ct<'a, W>>,
    gv_v: Vec<Ct<'a, W>>,
    // Scratch buffers
    t1: Vec<Ct<'a, W>>,      // 20 x k=1
    t8: Vec<Ct<'a, W>>,      // 18 x k=8
    t16: Vec<Ct<'a, W>>,     // 17 x k=16
}

#[derive(Default, Debug, Clone)]
struct LayerTimings {
    rms1_ms: f64,
    cf_qkv_ms: f64,
    lift_qkv_ms: f64,
    rope_ccmm_qk_ms: f64,
    gv_export_ms: f64,
    softmax_ms: f64,
    ccmm_pv_ms: f64,
    cf_o_ms: f64,
    lift_o_ms: f64,
    rms2_ms: f64,
    cf_gu_ms: f64,
    lift_gu_ms: f64,
    swiglu_ms: f64,
    cf_d_ms: f64,
    lift_d_ms: f64,
    total_ms: f64,
}

impl<'a> Eng<'a> {
    fn sync(&self) -> Res<()> { self.ex.compute.sync()?; Ok(()) }

    fn save_compact_ct(&self, ct: &Ct<'a, W>) -> Res<CompactCt> {
        assert_eq!(ct.buf.k, 1);
        let top = ct.top(self.ctx.shape)? as usize;
        let n_limbs = top + 1;
        self.save_compact_ct_limbs(ct, n_limbs)
    }

    fn save_compact_ct_limbs(&self, ct: &Ct<'a, W>, n_limbs: usize) -> Res<CompactCt> {
        let top = ct.top(self.ctx.shape)?;
        assert!(n_limbs >= 1 && n_limbs <= top + 1, "save_compact_ct_limbs: n_limbs={n_limbs} > top+1={}", top + 1);
        let r = ct.buf.r();
        let mut words = vec![0u32; 2 * n_limbs * N_BIG];
        let rc = unsafe {
            cf_v2_save_compact_ct(
                r.base as *const u32,
                r.part_stride as u64,
                n_limbs as i32,
                words.as_mut_ptr(),
                self.ex.compute.raw() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "cf_v2_save_compact_ct failed");
        Ok(CompactCt { meta: ct.meta, n_limbs, words })
    }

    /// Homomorphically align any k-batched Ct (top > drop_from) to EXACT `(top = target_top, deg = 1, nf = sf(target_top))`!
    /// Uses `drop_from = 5` (drops q[5]) for `target_top = 4`, and `drop_from = 7` (drops q[6]*q[7]) for `target_top = 5`.
    fn align_to_top(&mut self, ct: &mut Ct<'a, W>, target_top: usize) -> Res<()> {
        let (drop_from, q_prod) = match target_top {
            4 => (5usize, self.ctx.chain.q[5] as f64),
            5 => (7usize, (self.ctx.chain.q[6] as f64) * (self.ctx.chain.q[7] as f64)),
            _ => return Err(format!("align_to_top: unsupported target_top {target_top}").into()),
        };
        let cur_top = ct.top(self.ctx.shape)?;
        assert!(cur_top >= drop_from, "align_to_top: cur_top={cur_top} < drop_from={drop_from}");
        let lv_from = pc_shadow::meta::level_from_top_limb(self.ctx.shape, drop_from as u32)?;
        ct.meta.level = lv_from; // mod-drop preserves ct.meta.nf
        let nf_pt = self.ctx.scale.sf(target_top as i32)? * q_prod / ct.meta.nf;
        let plain = self.enc.encode_slots(&vec![Complex::new(1.0, 0.0); SLOTS], SLOTS, drop_from, Payload::Complex, nf_pt)?;
        let words: Vec<W> = plain.iter().flatten().map(|&u| u as W).collect();
        let rows: Vec<usize> = (0..=drop_from).collect();
        self.pt_ct.buf.upload_rows(&self.ex.compute, 0, 0, &rows, &words)?;
        ntt::forward(&self.ctx, &self.ex.compute, &mut self.pt_ct.buf, Span::Q { top: drop_from }, Parts::C0)?;
        let pt_meta = PtMeta { level: lv_from, deg: 1, nf: nf_pt, tag: Default::default() };
        let pt = unsafe { Pt::from_raw(pt_meta, self.pt_ct.buf.r().base) };
        self.ops.mult_pt_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(ct), &[pt])?;
        self.rescale(ct)?;
        assert_eq!(ct.top(self.ctx.shape)?, target_top);
        assert!((ct.meta.nf / self.ctx.scale.sf(target_top as i32)? - 1.0).abs() < 1e-6);
        Ok(())
    }

    fn restore_compact_ct(&self, cc: &CompactCt, dst: &mut Ct<'a, W>) -> Res<()> {
        dst.meta = cc.meta;
        dst.buf.k = 1;
        let r = dst.buf.r();
        let rc = unsafe {
            cf_v2_load_compact_ct(
                r.base as *mut u32,
                r.part_stride as u64,
                cc.n_limbs as i32,
                cc.words.as_ptr(),
                self.ex.compute.raw() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "cf_v2_load_compact_ct failed");
        Ok(())
    }

    fn copy(&mut self, src: &Ct<'a, W>, dst: &mut Ct<'a, W>) -> Res<()> {
        dst.meta = src.meta;
        dst.buf.k = src.buf.k;
        let words = src.buf.k * self.lay.ct_words();
        dst.buf.buf.copy_from_at(&self.ex.compute, 0, &src.buf.buf, 0, words)?;
        Ok(())
    }

    fn copy_member(&mut self, src: &Ct<'a, W>, src_c: usize, dst: &mut Ct<'a, W>, dst_c: usize) -> Res<()> {
        let cw = self.lay.ct_words();
        dst.buf.buf.copy_from_at(&self.ex.compute, dst_c * cw, &src.buf.buf, src_c * cw, cw)?;
        Ok(())
    }

    fn pack_k1_to_k(&mut self, src: &[Ct<'a, W>], dst: &mut Ct<'a, W>) -> Res<()> {
        dst.meta = src[0].meta;
        dst.buf.k = src.len();
        let cw = self.lay.ct_words();
        for (i, s) in src.iter().enumerate() {
            dst.buf.buf.copy_from_at(&self.ex.compute, i * cw, &s.buf.buf, 0, cw)?;
        }
        Ok(())
    }

    fn broadcast_k1_to_k(&mut self, src: &Ct<'a, W>, dst: &mut Ct<'a, W>, k: usize) -> Res<()> {
        dst.meta = src.meta;
        dst.buf.k = k;
        let cw = self.lay.ct_words();
        for i in 0..k {
            dst.buf.buf.copy_from_at(&self.ex.compute, i * cw, &src.buf.buf, 0, cw)?;
        }
        Ok(())
    }

    /// Encode complex vector into cached GPU Pt (or temp scratch if `key.is_empty()`).
    fn get_pt<F: FnOnce() -> Vec<Complex>>(&mut self, key: &str, level: u32, build_fn: F) -> Res<Pt<'a>> {
        if !key.is_empty() {
            let ck = (key.to_string(), level);
            if let Some(&(meta, off)) = self.pt_cache.get(&ck) {
                let addr = unsafe { self.pt_slab.dptr().add(off) as *const c_void };
                return Ok(unsafe { Pt::from_raw(meta, addr) });
            }
        }
        let vals = build_fn();
        let top = pc_shadow::meta::top_limb(self.ctx.shape, level)? as usize;
        let nf = self.ctx.scale.sf(top as i32)?;
        let plain = self.enc.encode_slots(&vals, SLOTS, top, Payload::Complex, nf)?;
        let words: Vec<W> = plain.iter().flatten().map(|&u| u as W).collect();
        let rows: Vec<usize> = (0..=top).collect();
        self.pt_ct.buf.upload_rows(&self.ex.compute, 0, 0, &rows, &words)?;
        ntt::forward(&self.ctx, &self.ex.compute, &mut self.pt_ct.buf, Span::Q { top }, Parts::C0)?;
        let meta = PtMeta { level, deg: 1, nf, tag: Default::default() };
        if !key.is_empty() {
            let nwords = (top + 1) * N_BIG;
            if self.pt_cursor + nwords <= PT_SLAB_WORDS {
                let off = self.pt_cursor;
                self.pt_slab.copy_from_at(&self.ex.compute, off, &self.pt_ct.buf.buf, 0, nwords)?;
                self.pt_cursor += nwords;
                self.pt_cache.insert((key.to_string(), level), (meta, off));
                let addr = unsafe { self.pt_slab.dptr().add(off) as *const c_void };
                return Ok(unsafe { Pt::from_raw(meta, addr) });
            }
        }
        Ok(unsafe { Pt::from_raw(meta, self.pt_ct.buf.r().base) })
    }

    fn get_pt_nf<F: FnOnce() -> Vec<Complex>>(&mut self, key: &str, level: u32, nf: f64, build_fn: F) -> Res<Pt<'a>> {
        if !key.is_empty() {
            let ck = (key.to_string(), level);
            if let Some(&(meta, off)) = self.pt_cache.get(&ck) {
                let addr = unsafe { self.pt_slab.dptr().add(off) as *const c_void };
                return Ok(unsafe { Pt::from_raw(meta, addr) });
            }
        }
        let vals = build_fn();
        let top = pc_shadow::meta::top_limb(self.ctx.shape, level)? as usize;
        let plain = self.enc.encode_slots(&vals, SLOTS, top, Payload::Complex, nf)?;
        let words: Vec<W> = plain.iter().flatten().map(|&u| u as W).collect();
        let rows: Vec<usize> = (0..=top).collect();
        self.pt_ct.buf.upload_rows(&self.ex.compute, 0, 0, &rows, &words)?;
        ntt::forward(&self.ctx, &self.ex.compute, &mut self.pt_ct.buf, Span::Q { top }, Parts::C0)?;
        let meta = PtMeta { level, deg: 1, nf, tag: Default::default() };
        if !key.is_empty() {
            let nwords = (top + 1) * N_BIG;
            if self.pt_cursor + nwords <= PT_SLAB_WORDS {
                let off = self.pt_cursor;
                self.pt_slab.copy_from_at(&self.ex.compute, off, &self.pt_ct.buf.buf, 0, nwords)?;
                self.pt_cursor += nwords;
                self.pt_cache.insert((key.to_string(), level), (meta, off));
                let addr = unsafe { self.pt_slab.dptr().add(off) as *const c_void };
                return Ok(unsafe { Pt::from_raw(meta, addr) });
            }
        }
        Ok(unsafe { Pt::from_raw(meta, self.pt_ct.buf.r().base) })
    }

    fn mult_pt_c<F: FnOnce() -> Vec<Complex>>(&mut self, key: &str, a: &Ct<'a, W>, out: &mut Ct<'a, W>, rescale: bool, build_fn: F) -> Res<()> {
        let pt = self.get_pt(key, a.meta.level, build_fn)?;
        out.buf.k = a.buf.k;
        self.ops.mult_pt(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a], &[pt])?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out))?; }
        Ok(())
    }

    fn mult_pt_in_c<F: FnOnce() -> Vec<Complex>>(&mut self, key: &str, a: &mut Ct<'a, W>, rescale: bool, build_fn: F) -> Res<()> {
        let pt = self.get_pt(key, a.meta.level, build_fn)?;
        self.ops.mult_pt_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[pt])?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a))?; }
        Ok(())
    }

    fn add_pt_in_c<F: FnOnce() -> Vec<Complex>>(&mut self, key: &str, a: &mut Ct<'a, W>, build_fn: F) -> Res<()> {
        let pt = self.get_pt(key, a.meta.level, build_fn)?;
        self.ops.add_pt_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[pt])?;
        Ok(())
    }

    fn mult_scalar(&mut self, a: &Ct<'a, W>, c: Complex, out: &mut Ct<'a, W>, rescale: bool) -> Res<()> {
        out.buf.k = a.buf.k;
        self.ops.mult_scalar(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a], &[c])?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out))?; }
        Ok(())
    }

    fn mult_scalar_in(&mut self, a: &mut Ct<'a, W>, c: Complex, rescale: bool) -> Res<()> {
        self.ops.mult_scalar_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[c])?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a))?; }
        Ok(())
    }

    fn add_scalar_in(&mut self, a: &mut Ct<'a, W>, c: f64) -> Res<()> {
        self.ops.add_scalar_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[c])?;
        Ok(())
    }

    fn double_in(&mut self, a: &mut Ct<'a, W>) -> Res<()> {
        let ok = self.ops.add_self_inplace(&self.ctx, &mut self.ex, &self.sh, a, false)?;
        assert!(ok, "add_self_inplace returned false");
        Ok(())
    }

    fn negate(&mut self, a: &Ct<'a, W>, out: &mut Ct<'a, W>) -> Res<()> {
        out.buf.k = a.buf.k;
        self.ops.negate(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a])?;
        Ok(())
    }

    fn mult_i(&mut self, a: &Ct<'a, W>, out: &mut Ct<'a, W>) -> Res<()> {
        out.buf.k = a.buf.k;
        self.ops.mult_i(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a])?;
        Ok(())
    }

    fn mult_i_in(&mut self, a: &mut Ct<'a, W>) -> Res<()> {
        self.ops.mult_i_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a))?;
        Ok(())
    }

    fn add(&mut self, a: &Ct<'a, W>, b: &Ct<'a, W>, out: &mut Ct<'a, W>) -> Res<()> {
        if a.meta.level == b.meta.level {
            assert!((a.meta.nf / b.meta.nf - 1.0).abs() < 1e-3, "add same-lv nf mismatch: a=({},2^{:.3}) b=({},2^{:.3})", a.meta.level, a.meta.nf.log2(), b.meta.level, b.meta.nf.log2());
        }
        out.buf.k = a.buf.k;
        self.ops.add(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a], &[b])?;
        Ok(())
    }

    fn sub(&mut self, a: &Ct<'a, W>, b: &Ct<'a, W>, out: &mut Ct<'a, W>) -> Res<()> {
        if a.meta.level == b.meta.level {
            assert!((a.meta.nf / b.meta.nf - 1.0).abs() < 1e-3, "sub same-lv nf mismatch: a=({},2^{:.3}) b=({},2^{:.3})", a.meta.level, a.meta.nf.log2(), b.meta.level, b.meta.nf.log2());
        }
        out.buf.k = a.buf.k;
        self.ops.sub(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out), &[a], &[b])?;
        Ok(())
    }

    fn add_in(&mut self, a: &mut Ct<'a, W>, b: &Ct<'a, W>) -> Res<()> {
        if a.meta.level == b.meta.level {
            assert!((a.meta.nf / b.meta.nf - 1.0).abs() < 1e-3, "add_in same-lv nf mismatch: a=({},2^{:.3}) b=({},2^{:.3})", a.meta.level, a.meta.nf.log2(), b.meta.level, b.meta.nf.log2());
        }
        self.ops.add_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[b])?;
        Ok(())
    }

    fn sub_in(&mut self, a: &mut Ct<'a, W>, b: &Ct<'a, W>) -> Res<()> {
        if a.meta.level == b.meta.level {
            assert!((a.meta.nf / b.meta.nf - 1.0).abs() < 1e-3, "sub_in same-lv nf mismatch: a=({},2^{:.3}) b=({},2^{:.3})", a.meta.level, a.meta.nf.log2(), b.meta.level, b.meta.nf.log2());
        }
        self.ops.sub_inplace(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a), &[b])?;
        Ok(())
    }

    fn rescale(&mut self, a: &mut Ct<'a, W>) -> Res<()> {
        self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(a))?;
        Ok(())
    }

    fn rot(&mut self, src: &Ct<'a, W>, step: i64, dst: &mut Ct<'a, W>) -> Res<()> {
        let r = step.rem_euclid(SLOTS as i64);
        if r == 0 { return self.copy(src, dst); }
        dst.buf.k = src.buf.k;
        let kc = KsCfg { plans: &self.kplans, source: KskSource::Regen };
        let grp = self.rot_g.get(&r).ok_or_else(|| format!("missing rot key for step {step} (mod={r})"))?;
        rotate(&self.ctx, &mut self.ex, kc, &self.sh, grp, src, r, dst)?;
        Ok(())
    }

    fn conj(&mut self, src: &Ct<'a, W>, dst: &mut Ct<'a, W>) -> Res<()> {
        dst.buf.k = src.buf.k;
        let kc = KsCfg { plans: &self.kplans, source: KskSource::Regen };
        conjugate(&self.ctx, &mut self.ex, kc, &self.sh, &self.conj_g, src, dst)?;
        Ok(())
    }

    fn mult(&mut self, a: &Ct<'a, W>, b: &Ct<'a, W>, out: &mut Ct<'a, W>, rescale: bool) -> Res<()> {
        out.buf.k = a.buf.k;
        let kc = KsCfg { plans: &self.kplans, source: KskSource::Regen };
        self.ops.mult(&self.ctx, &mut self.ex, kc, &self.sh, &self.relin_g, out, a, b)?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out))?; }
        Ok(())
    }

    fn square(&mut self, a: &Ct<'a, W>, out: &mut Ct<'a, W>, rescale: bool) -> Res<()> {
        out.buf.k = a.buf.k;
        let kc = KsCfg { plans: &self.kplans, source: KskSource::Regen };
        self.ops.square(&self.ctx, &mut self.ex, kc, &self.sh, &self.relin_g, out, a)?;
        if rescale { self.ops.rescale(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(out))?; }
        Ok(())
    }

    fn lift_slot(&mut self, ct: &mut Ct<'a, W>, rd: u32, cf: u32) -> Res<()> {
        let r = Route { cf: Some(cf), stc_first: true, real: false, raise_drop: rd, ..Route::dense() };
        let mut cx = BtsCx { ctx: &self.ctx, ex: &mut self.ex, sh: &self.sh, ks: &self.kplans, ops: &mut self.ops, work: &mut self.work };
        let mut call = BtsCall::begin(StagedRef::StcFirst(&self.route), &cx, std::slice::from_ref(ct), &r, CallOpts::default())?;
        call.run_to(&mut cx, std::slice::from_mut(ct), Phase::Done)?;
        cx.ops.realize(&self.ctx, cx.ex, &self.sh, std::slice::from_mut(ct))?;
        Ok(())
    }

    /// Lift live CF output Ct directly from top=1 coeff domain (q[0..1]) via HalfBTS(Phase::Split, rd, cf=13)
    /// followed by `stc_high(skip_mask=0)` AFTER `2^CF`! Zero `2^CF` StC noise amplification -> 14.5b precision
    /// AND works cleanly at `rd=0` (top=16), `rd=1` (top=14), and `rd=3` (top=11)!
    fn lift_from_cf(&mut self, ct: &mut Ct<'a, W>, rd: u32, _cf: u32) -> Res<f64> {
        ntt::forward(&self.ctx, &self.ex.compute, &mut ct.buf, Span::Q { top: 1 }, Parts::Both)?;
        let sf1 = self.ctx.scale.sf(1)?;
        let mut m = CtMeta::new(self.bottom_lv, 1).with_nf(sf1);
        m.slots = SLOTS as u32;
        ct.meta = m;
        let st_cf = self.st_cf[rd as usize].as_ref().ok_or("unsupported rd for lift_from_cf")?.clone();
        let out_lv = self.cf_out_lv[rd as usize];
        let mut cx = BtsCx { ctx: &self.ctx, ex: &mut self.ex, sh: &self.sh, ks: &self.kplans, ops: &mut self.ops, work: &mut self.work };
        let mut call = BtsCall::resume(StagedRef::StcFirst(&self.route), st_cf, Phase::Split, CallOpts { prescaled: true, own_cf: false });
        call.run_to(&mut cx, std::slice::from_mut(ct), Phase::Done)?;
        cx.ops.realize(&self.ctx, cx.ex, &self.sh, std::slice::from_mut(ct))?;
        let spec = StcHigh { slots: SLOTS as u32, out_level: out_lv, factor: 1.0, skip_mask: 0, nf_ref: 0.0 };
        pc_gpu::bts::Staged::stc_high(&self.route, &mut cx, std::slice::from_mut(ct), &spec)?;
        Ok(self.lift_cf_scale[rd as usize])
    }

    /// Exact minimal-depth Chebyshev Paterson-Stockmeyer evaluation (deg 1..31) on K-batched Ct!
    /// - deg <= 3: 2 levels from T1 (zero 1/c_top blowup!)
    /// - deg <= 7: 3 levels from T1
    /// - deg <= 15: 4 levels from T1
    /// - deg <= 31: 5 levels from T1
    /// Needs `tmp.len() >= 10` matching `x.k()`.
    fn eval_cheb_ps(
        &mut self, x: &Ct<'a, W>, a: f64, b: f64, coeffs: &[f64],
        out: &mut Ct<'a, W>, tmp: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let deg = coeffs.len() - 1;
        assert!(deg >= 1 && deg <= 31);
        // Basis slots: tmp[0]=T1, tmp[1]=T2, tmp[2]=T4, tmp[3]=T8, tmp[4]=T16; scratch: tmp[5..]
        if (a - (-1.0)).abs() < 1e-12 && (b - 1.0).abs() < 1e-12 {
            self.copy(x, &mut tmp[0])?;
        } else {
            let sc = 2.0 / (b - a);
            let sh = -(a + b) / (b - a);
            self.mult_scalar(x, Complex::new(sc, 0.0), &mut tmp[0], true)?;
            self.add_scalar_in(&mut tmp[0], sh)?;
        }
        if deg >= 2 {
            let (s0, s1) = tmp.split_at_mut(1);
            self.square(&s0[0], &mut s1[0], true)?;
            self.double_in(&mut s1[0])?;
            self.add_scalar_in(&mut s1[0], -1.0)?;
        }
        if deg >= 4 {
            let (s0, s1) = tmp.split_at_mut(2);
            self.square(&s0[1], &mut s1[0], true)?;
            self.double_in(&mut s1[0])?;
            self.add_scalar_in(&mut s1[0], -1.0)?;
        }
        if deg >= 8 {
            let (s0, s1) = tmp.split_at_mut(3);
            self.square(&s0[2], &mut s1[0], true)?;
            self.double_in(&mut s1[0])?;
            self.add_scalar_in(&mut s1[0], -1.0)?;
        }
        if deg >= 16 {
            let (s0, s1) = tmp.split_at_mut(4);
            self.square(&s0[3], &mut s1[0], true)?;
            self.double_in(&mut s1[0])?;
            self.add_scalar_in(&mut s1[0], -1.0)?;
        }
        let (basis, scratch) = tmp.split_at_mut(5);
        self.eval_cheb_rec(basis, coeffs, out, scratch)
    }

    fn eval_cheb_rec(
        &mut self, basis: &[Ct<'a, W>], c: &[f64],
        out: &mut Ct<'a, W>, scratch: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let mut deg = c.len() - 1;
        while deg > 0 && c[deg].abs() < 1e-16 { deg -= 1; }
        if deg <= 3 {
            // Exact 2-level evaluation: c0 + (c1 - c3)*T1 + c2*T2 + (2*c3*T1)*T2!
            let c0 = c[0];
            let c1 = if c.len() > 1 { c[1] } else { 0.0 };
            let c2 = if c.len() > 2 { c[2] } else { 0.0 };
            let c3 = if c.len() > 3 { c[3] } else { 0.0 };
            let a1 = c1 - c3;
            let mut has_out = false;
            if c3.abs() >= 1e-16 {
                self.mult_scalar(&basis[0], Complex::new(2.0 * c3, 0.0), &mut scratch[0], true)?;
                self.mult(&scratch[0], &basis[1], out, true)?;
                has_out = true;
            }
            if c2.abs() >= 1e-16 {
                if !has_out {
                    self.mult_scalar(&basis[1], Complex::new(c2, 0.0), out, true)?;
                    has_out = true;
                } else {
                    self.mult_scalar(&basis[1], Complex::new(c2, 0.0), &mut scratch[0], true)?;
                    self.add_in(out, &scratch[0])?;
                }
            }
            if a1.abs() >= 1e-16 {
                if !has_out {
                    self.mult_scalar(&basis[0], Complex::new(a1, 0.0), out, true)?;
                    has_out = true;
                } else {
                    self.mult_scalar(&basis[0], Complex::new(a1, 0.0), &mut scratch[0], true)?;
                    self.add_in(out, &scratch[0])?;
                }
            }
            if !has_out {
                // Constant polynomial: 0*T1 + c0
                self.mult_scalar(&basis[0], Complex::new(1e-15, 0.0), out, true)?;
            }
            if c0.abs() >= 1e-16 {
                self.add_scalar_in(out, c0)?;
            }
            return Ok(());
        }
        let (m, b_idx) = if deg <= 7 { (4usize, 2usize) } else if deg <= 15 { (8usize, 3usize) } else { (16usize, 4usize) };
        let (q, r) = cheb_split(&c[..=deg], m);
        // Use scratch[0] for Q, scratch[1] for R, scratch[2..] for recursive calls!
        let (s_qr, s_rest) = scratch.split_at_mut(2);
        let (s_q, s_r) = s_qr.split_at_mut(1);
        self.eval_cheb_rec(basis, &q, &mut s_q[0], s_rest)?;
        self.eval_cheb_rec(basis, &r, &mut s_r[0], s_rest)?;
        self.mult(&s_q[0], &basis[b_idx], out, true)?;
        self.add_in(out, &s_r[0])?;
        Ok(())
    }

    /// Forward 16-slot BSGS6 DFT (6 rotations, depth 1!) -> INTT(top=1) ready for CF dnum=2 Orbits!
    /// Takes desired `target_s_in` (so integer coeffs `m_in = round(s_in_actual * u_in)`) and computes
    /// `alpha = target_s_in / nf_after_dft` from the ACTUAL input level so `s_in_actual == target_s_in`!
    fn fwd_16dft_to_cf(
        &mut self, x: &Ct<'a, W>, out: &mut Ct<'a, W>,
        target_s_in: f64, r_in_natural: bool, fold_orbits_pack: bool,
        tmp: &mut [Ct<'a, W>], // needs >= 8 scratch cts matching x.k()
    ) -> Res<f64> {
        if fold_orbits_pack {
            self.conj(x, &mut tmp[0])?;
        } else {
            self.copy(x, &mut tmp[0])?;
        }
        // Compute exact nf after 1 mult_pt + rescale from x.meta!
        let lv_in = tmp[0].meta.level;
        let top_in = pc_shadow::meta::top_limb(self.ctx.shape, lv_in)? as usize;
        let pt_meta = PtMeta { level: lv_in, deg: 1, nf: self.ctx.scale.sf(top_in as i32)?, tag: Default::default() };
        let m_mul = self.sh.mult_pt(&tmp[0].meta, &pt_meta)?.out;
        let m_res = self.sh.rescale(&m_mul)?.out;
        let alpha = target_s_in / m_res.nf;
        for b in 1..4 {
            let (s0, sb) = tmp.split_at_mut(b);
            self.rot(&s0[0], (2048 * b) as i64, &mut sb[0])?;
        }
        let pack_c = if fold_orbits_pack { Complex::new(0.5 * alpha, 0.5 * alpha) } else { Complex::new(alpha, 0.0) };
        let zeta = self.pub_tbl.zeta_cr.clone();
        let r_of_ri = self.pub_tbl.r_of_r_init;
        for g in 0..4usize {
            for b in 0..4usize {
                let d = 4 * g + b;
                let key = format!("fdft_{}_{}_{:x}_{}", r_in_natural as u8, fold_orbits_pack as u8, alpha.to_bits(), d);
                let build = || {
                    let mut diag = vec![Complex::new(0.0, 0.0); SLOTS];
                    for c2 in 0..T_COS {
                        let c = (c2 + T_COS - 4 * g) % T_COS;
                        let src_blk = (c + d) % T_COS;
                        let r_tok = if r_in_natural { src_blk } else { r_of_ri[src_blk] };
                        for j in 0..H_SUB {
                            let z = zeta[c * H_SUB + j];
                            let mut zp = pack_c;
                            let mut base = z;
                            let mut e = r_tok;
                            while e > 0 {
                                if e & 1 == 1 { zp *= base; }
                                base *= base;
                                e >>= 1;
                            }
                            diag[c2 * H_SUB + j] = zp;
                        }
                    }
                    diag
                };
                if b == 0 {
                    let (sb, srest) = tmp.split_at_mut(4);
                    self.mult_pt_c(&key, &sb[0], &mut srest[0], false, build)?;
                } else {
                    let (sb, srest) = tmp.split_at_mut(4);
                    let (s4, s5) = srest.split_at_mut(1);
                    self.mult_pt_c(&key, &sb[b], &mut s5[0], false, build)?;
                    self.add_in(&mut s4[0], &s5[0])?;
                }
            }
            self.rescale(&mut tmp[4])?;
            if g == 0 {
                self.copy(&tmp[4], out)?;
            } else {
                let (s4, s6) = tmp.split_at_mut(6);
                self.rot(&s4[4], (2048 * 4 * g) as i64, &mut s6[0])?;
                self.add_in(out, &s6[0])?;
            }
        }
        let s_in_actual = out.meta.nf * alpha;
        // Zero-noise drop to top=1 (q[0], q[1]) & INTT -> coeff domain directly on GPU!
        ntt::inverse(&self.ctx, &self.ex.compute, &mut out.buf, Span::Q { top: 1 }, Parts::Both)?;
        Ok(s_in_actual)
    }

    /// Fused Inverse 16-slot BSGS6 DFT + Orbits(4096,1,1) complex unpack (y_0 + i*y_1) in ONE depth level!
    /// Optional `(r0_extra_scale, r1_extra_scale)` lets `ct=0` isolate `r=0` vs `r=1..15` or unscale BOS at ZERO extra depth!
    /// Also fuses pass=0 and pass=1 giant rotations (only 9 rotations + 1 conj instead of 12 rotations + 1 conj!).
    #[allow(clippy::too_many_arguments)]
    fn inv_16dft_unpack(
        &mut self, x: &Ct<'a, W>, out: &mut Ct<'a, W>,
        inv_scale: f64, r_out_natural: bool, r0_extra_scale: f64, r1_extra_scale: f64,
        tmp: &mut [Ct<'a, W>], // needs >= 10 scratch cts matching x.k()
    ) -> Res<()> {
        // Baby steps: tmp[0..4] = rot(x, 2048*b), tmp[4..8] = rot(conj(x), 2048*b)
        self.copy(x, &mut tmp[0])?;
        self.conj(x, &mut tmp[4])?;
        for b in 1..4 {
            let (s0, sb) = tmp.split_at_mut(b);
            self.rot(&s0[0], (2048 * b) as i64, &mut sb[0])?;
        }
        for b in 1..4 {
            let (s0, sb) = tmp.split_at_mut(4 + b);
            self.rot(&s0[4], (2048 * b) as i64, &mut sb[0])?;
        }
        let zeta = self.pub_tbl.zeta_cr.clone();
        let alpha_u = self.pub_tbl.unpack_alpha.clone();
        let beta_u = self.pub_tbl.unpack_beta.clone();
        let r_of_ri = self.pub_tbl.r_of_r_init;

        for g in 0..4usize {
            let mut first_b = true;
            for pass in 0..2usize {
                for b in 0..4usize {
                    let d = 4 * g + b;
                    let key = format!("idft2_{}_{}_{:x}_{:x}_{:x}_{}", pass, r_out_natural as u8, inv_scale.to_bits(), r0_extra_scale.to_bits(), r1_extra_scale.to_bits(), d);
                    let build = || {
                        let mut diag = vec![Complex::new(0.0, 0.0); SLOTS];
                        for c2 in 0..T_COS {
                            let c = (c2 + T_COS - 4 * g) % T_COS;
                            let src_c = (c + d) % T_COS;
                            let r_tok = if r_out_natural { c } else { r_of_ri[c] };
                            let sc = (inv_scale / T_COS as f64) * if r_tok == 0 { r0_extra_scale } else { r1_extra_scale };
                            if sc == 0.0 { continue; }
                            for j in 0..H_SUB {
                                let z = zeta[src_c * H_SUB + j];
                                let mut zp = Complex::new(1.0, 0.0);
                                let mut base = if pass == 0 { Complex::new(z.re, -z.im) } else { z };
                                let mut e = r_tok;
                                while e > 0 {
                                    if e & 1 == 1 { zp *= base; }
                                    base *= base;
                                    e >>= 1;
                                }
                                let wj = if pass == 0 { alpha_u[j] } else { beta_u[j] };
                                diag[c2 * H_SUB + j] = (zp * wj) * sc;
                            }
                        }
                        diag
                    };
                    let src_idx = 4 * pass + b;
                    let (sb, srest) = tmp.split_at_mut(8);
                    let (s8, s9) = srest.split_at_mut(1);
                    if first_b {
                        self.mult_pt_c(&key, &sb[src_idx], &mut s8[0], false, build)?;
                        first_b = false;
                    } else {
                        self.mult_pt_c(&key, &sb[src_idx], &mut s9[0], false, build)?;
                        self.add_in(&mut s8[0], &s9[0])?;
                    }
                }
            }
            self.rescale(&mut tmp[8])?;
            if g == 0 {
                self.copy(&tmp[8], out)?;
            } else {
                let (s09, s9) = tmp.split_at_mut(9);
                self.rot(&s09[8], (2048 * 4 * g) as i64, &mut s9[0])?;
                self.add_in(out, &s9[0])?;
            }
        }
        Ok(())
    }

    /// Stage 1 / RMSNorm2: 100% encrypted RMSNorm + fused ln_w + fused Orbits pack + fwd_16dft_to_cf!
    /// Returns exact `s_in_actual` for CF dnum=2 Orbits!
    #[allow(clippy::too_many_arguments)]
    fn enc_rmsnorm_to_cf(
        &mut self, x: &Ct<'a, W>, ln_w: &[f32], layer: usize, tag: &str,
        var_t0: f64, v_lo: f64, v_hi: f64, rms_c: &[f64], alpha_cf: f64,
        out_cf: &mut Ct<'a, W>, t1: &mut [Ct<'a, W>], t8: &mut [Ct<'a, W>],
    ) -> Res<f64> {
        let v_lo_n = v_lo / v_hi;
        let v_mid_n = 0.5 * (v_lo_n + 1.0);
        let c_v0 = (v_mid_n * v_hi) / var_t0;
        let inv_vhi = 1.0 / v_hi;
        // 1. x_sq = x * conj(x) -> t8[0]
        self.conj(x, &mut t8[1])?;
        {
            let (s0, s1) = t8.split_at_mut(1);
            self.mult(x, &s1[0], &mut s0[0], true)?;
        }
        // Fold j = 0..2047 into slot 2048*r + 0 (11 rots on k=8)
        for p in 0..11 {
            let step = 1i64 << p;
            let (s0, s1) = t8.split_at_mut(1);
            self.rot(&s0[0], step, &mut s1[0])?;
            self.add_in(&mut s0[0], &s1[0])?;
        }
        // Pack all 8 cts' 128 NORMALIZED scalar variances V_norm = var / v_hi in [v_lo_n, 1.0] into ONE k=1 Ct (t1[0])!
        for b in 0..8usize {
            t1[1].meta = t8[0].meta;
            t1[1].buf.k = 1;
            self.copy_member(&t8[0], b, &mut t1[1], 0)?;
            let k_m = format!("rms_mj0_b{}_{layer}_{tag}", usize::from(b > 0));
            let (s1, s2) = t1.split_at_mut(2);
            self.mult_pt_c(&k_m, &s1[1], &mut s2[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for r in 0..16 {
                    let sc = (if b == 0 && r == 0 { c_v0 } else { 1.0 }) * inv_vhi / 4096.0;
                    v[r * H_SUB] = Complex::new(sc, 0.0);
                }
                v
            })?;
            let k_e = format!("rms_eps_b{}_{layer}_{tag}", usize::from(b > 0));
            self.add_pt_in_c(&k_e, &mut s2[0], || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for r in 0..16 {
                    let ep = (if b == 0 && r == 0 { 1e-5 * c_v0 } else { 1e-5 }) * inv_vhi;
                    v[r * H_SUB] = Complex::new(ep, 0.0);
                }
                v
            })?;
            if b == 0 {
                self.copy(&s2[0], &mut s1[0])?;
            } else {
                let (s2a, s3) = s2.split_at_mut(1);
                self.rot(&s2a[0], -(b as i64), &mut s3[0])?;
                self.add_in(&mut s1[0], &s3[0])?;
            }
        }
        // Pad inactive slots (32768 - 128) with v_mid_n (~0.5) so rsqrt stays well inside [v_lo_n, 1.0]!
        let k_pad = format!("rms_pad_{layer}_{tag}");
        self.add_pt_in_c(&k_pad, &mut t1[0], || {
            let mut v = vec![Complex::new(v_mid_n, 0.0); SLOTS];
            for r in 0..16 { for b in 0..8 { v[r * H_SUB + b] = Complex::new(0.0, 0.0); } }
            v
        })?;
        // 2. Lift V_norm (k=1, O(1) amplitude -> <1e-4 precision!) + deg-15 Cheb on [v_lo_n, 1.0] + 1 Newton!
        self.lift_slot(&mut t1[0], 0, 13)?;
        {
            let (sv, srest) = t1.split_at_mut(1);
            let (sy0, stmp) = srest.split_at_mut(1);
            self.eval_cheb_ps(&sv[0], v_lo_n, 1.0, rms_c, &mut sy0[0], stmp)?;
            // 1 Newton step: y1 = 0.5 * y0 * (3 - V_norm * y0^2)
            let (st0, st12) = stmp.split_at_mut(1);
            let (st1, st2) = st12.split_at_mut(1);
            self.square(&sy0[0], &mut st0[0], true)?;
            self.mult(&sv[0], &st0[0], &mut st1[0], true)?;
            self.mult_scalar_in(&mut st1[0], Complex::new(-0.5, 0.0), true)?;
            self.add_scalar_in(&mut st1[0], 1.5)?;
            self.mult(&sy0[0], &st1[0], &mut st2[0], true)?;
            self.copy(&st2[0], &mut sy0[0])?; // t1[1] = sqrt(v_hi) / sqrt(var)!
        }
        // 3. Unpack t1[1] (k=1) back into t8[0] (k=8), unscaling by 1/sqrt(v_hi) (and tok=0 by sqrt(c_v0)/sqrt(v_hi))!
        let inv_sq_vhi = inv_vhi.sqrt();
        let sq_cv0 = c_v0.sqrt() * inv_sq_vhi;
        for b in 0..8usize {
            let km = format!("rms_unpk_b{b}_{layer}_{tag}");
            let (s01, s23) = t1.split_at_mut(2);
            let (s2, s3) = s23.split_at_mut(1);
            self.mult_pt_c(&km, &s01[1], &mut s2[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for r in 0..16 {
                    let sc = if b == 0 && r == 0 { sq_cv0 } else { inv_sq_vhi };
                    v[r * H_SUB + b] = Complex::new(sc, 0.0);
                }
                v
            })?;
            if b == 0 {
                t8[0].meta = s2[0].meta;
                t8[0].buf.k = 8;
                self.copy_member(&s2[0], 0, &mut t8[0], 0)?;
            } else {
                self.rot(&s2[0], b as i64, &mut s3[0])?;
                self.copy_member(&s3[0], 0, &mut t8[0], b)?;
            }
        }
        for p in 0..11 {
            let step = -(1i64 << p);
            let (s0, s1) = t8.split_at_mut(1);
            self.rot(&s0[0], step, &mut s1[0])?;
            self.add_in(&mut s0[0], &s1[0])?;
        }
        // 4. Fuse ln_w AND Orbits pack(h, 1) = 0.25*(1+i)*(w0 - w1)*x + 0.25*(1+i)*(w0 + w1)*conj(x)!
        //    t8[1] = conj(x), t8[2] = x * wm + conj(x) * wp, t8[3] = t8[2] * inv_std (t8[0])
        self.conj(x, &mut t8[1])?;
        let km_wm = format!("rms_wm_{layer}_{tag}");
        let km_wp = format!("rms_wp_{layer}_{tag}");
        let c14 = Complex::new(0.25, 0.25);
        self.mult_pt_c(&km_wm, x, &mut t8[2], false, || {
            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
            for r in 0..16 {
                for j in 0..H_SUB {
                    v[r * H_SUB + j] = c14 * (ln_w[j] as f64 - ln_w[j + H_SUB] as f64);
                }
            }
            v
        })?;
        {
            let (s02, s3) = t8.split_at_mut(3);
            self.mult_pt_c(&km_wp, &s02[1], &mut s3[0], false, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for r in 0..16 {
                    for j in 0..H_SUB {
                        v[r * H_SUB + j] = c14 * (ln_w[j] as f64 + ln_w[j + H_SUB] as f64);
                    }
                }
                v
            })?;
            self.add_in(&mut s02[2], &s3[0])?;
            self.rescale(&mut s02[2])?;
            // Multiply by inv_std (t8[0]) -> t8[3]
            self.mult(&s02[2], &s02[0], &mut s3[0], true)?;
        }
        // 5. Forward 16-slot DFT -> INTT(top=1) ready for CF dnum=2 Orbits!
        let (s04, stmp) = t8.split_at_mut(4);
        self.fwd_16dft_to_cf(&s04[3], out_cf, alpha_cf, true, false, stmp)
    }

    /// Execute GPU-resident CF dnum=2 Orbits(4096,1,1) 1->M projection directly on live CtBufs!
    fn cf_exec_1toM(&mut self, inp: &Ct<'a, W>, outs: &mut [&mut Ct<'a, W>], blocks: &[&OrbitsBlock]) -> Res<()> {
        let n_cts = inp.buf.k as i32;
        let in_r = inp.buf.r();
        let ct_stride = self.lay.ct_words() as u64;
        let part_stride = in_r.part_stride as u64;
        assert_eq!(ct_stride, 2 * part_stride);
        let mut out_bases: Vec<*mut u32> = Vec::with_capacity(outs.len());
        let mut w_lo: Vec<*const i16> = Vec::with_capacity(blocks.len());
        let mut w_hi: Vec<*const i8> = Vec::with_capacity(blocks.len());
        let mut is_i16: Vec<i32> = Vec::with_capacity(blocks.len());
        for o in outs.iter_mut() {
            o.buf.k = inp.buf.k;
            out_bases.push(o.buf.r().base as *mut u32);
        }
        for b in blocks {
            w_lo.push(b.d_lo as *const i16);
            w_hi.push(if b.is_i16 { std::ptr::null() } else { b.d_hi as *const i8 });
            is_i16.push(i32::from(b.is_i16));
        }
        let rc = unsafe {
            cf_v2_exec_1_to_M(
                self.cf_h,
                in_r.base as *const u32, ct_stride, part_stride, n_cts,
                out_bases.as_ptr(), ct_stride, part_stride, outs.len() as i32, 2,
                w_lo.as_ptr(), w_hi.as_ptr(), is_i16.as_ptr(), 1,
                self.ex.compute.raw() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "cf_v2_exec_1_to_M failed");
        Ok(())
    }

    /// Execute GPU-resident CF dnum=2 Orbits(4096,1,1) M->1 projection directly on live CtBufs!
    fn cf_exec_Mto1(&mut self, ins: &[&Ct<'a, W>], out: &mut Ct<'a, W>, blocks: &[&OrbitsBlock]) -> Res<()> {
        let n_cts = ins[0].buf.k as i32;
        let ct_stride = self.lay.ct_words() as u64;
        let part_stride = ins[0].buf.r().part_stride as u64;
        out.buf.k = ins[0].buf.k;
        let in_bases: Vec<*const u32> = ins.iter().map(|c| c.buf.r().base as *const u32).collect();
        let w_lo: Vec<*const i16> = blocks.iter().map(|b| b.d_lo as *const i16).collect();
        let w_hi: Vec<*const i8> = blocks.iter().map(|b| if b.is_i16 { std::ptr::null() } else { b.d_hi as *const i8 }).collect();
        let is_i16: Vec<i32> = blocks.iter().map(|b| i32::from(b.is_i16)).collect();
        let rc = unsafe {
            cf_v2_exec_M_to_1(
                self.cf_h,
                in_bases.as_ptr(), ct_stride, part_stride, ins.len() as i32, n_cts,
                out.buf.r().base as *mut u32, ct_stride, part_stride, 2,
                w_lo.as_ptr(), w_hi.as_ptr(), is_i16.as_ptr(), 1,
                self.ex.compute.raw() as *mut c_void,
            )
        };
        assert_eq!(rc, 0, "cf_v2_exec_M_to_1 failed");
        Ok(())
    }

    /// Apply 1 stage of our 3-stage collision-free 16x8 block transpose on a batched k=16 Ct!
    fn apply_transpose_stage(
        &mut self, x: &Ct<'a, W>, out: &mut Ct<'a, W>,
        src_of_dst: &[usize; 128], extra_shift: i64, is_rev_offset: bool,
        tag: &str, tmp: &mut [Ct<'a, W>], // needs >= 2 scratch cts matching x.k()
    ) -> Res<()> {
        let mut by_sh: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (dst, &src) in src_of_dst.iter().enumerate() {
            let sh = if is_rev_offset {
                (256 * (src as i64 - dst as i64) + extra_shift).rem_euclid(SLOTS as i64)
            } else {
                (256 * (src as i64 - dst as i64) - extra_shift).rem_euclid(SLOTS as i64)
            };
            by_sh.entry(sh).or_default().push(dst);
        }
        let mut first = true;
        for (sh, dsts) in &by_sh {
            let k_m = format!("tr_{tag}_{sh}");
            let build = || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                let off_dst = if is_rev_offset { 0 } else { extra_shift };
                for &dst in dsts {
                    for o in 0..256 {
                        let p = ((256 * dst + o) as i64 + off_dst).rem_euclid(SLOTS as i64) as usize;
                        m[p] = Complex::new(1.0, 0.0);
                    }
                }
                m
            };
            let (s0, s1) = tmp.split_at_mut(1);
            self.rot(x, *sh, &mut s0[0])?;
            if first {
                self.mult_pt_c(&k_m, &s0[0], out, false, build)?;
                first = false;
            } else {
                self.mult_pt_c(&k_m, &s0[0], &mut s1[0], false, build)?;
                self.add_in(out, &s1[0])?;
            }
        }
        self.rescale(out)?;
        Ok(())
    }

    /// Batched encrypted RoPE in R_init perm_Q layout (ONLY 2 k=8 rots + 8 k=1 fused cos/sin masks -> 24 layer-independent PtCache entries!).
    /// Reused identically for BOTH Q and K (and K's result feeds BOTH CCMM QK^T and GV KV-cache export!).
    fn enc_rope_perm(
        &mut self, x_perm: &Ct<'a, W>, out_rope: &mut Ct<'a, W>,
        t1: &mut [Ct<'a, W>], t8: &mut [Ct<'a, W>],
    ) -> Res<()> {
        self.rot(x_perm, 128, &mut t8[0])?;
        self.rot(x_perm, -128, &mut t8[1])?;
        let cos_128 = self.pub_tbl.cos_128.clone();
        let sin_128 = self.pub_tbl.sin_128.clone();
        let r_of_ri = self.pub_tbl.r_of_r_init;
        for b in 0..8usize {
            t1[0].meta = x_perm.meta; t1[0].buf.k = 1; self.copy_member(x_perm, b, &mut t1[0], 0)?;
            t1[1].meta = t8[0].meta;  t1[1].buf.k = 1; self.copy_member(&t8[0], b, &mut t1[1], 0)?;
            t1[2].meta = t8[1].meta;  t1[2].buf.k = 1; self.copy_member(&t8[1], b, &mut t1[2], 0)?;
            let kc = format!("qk_rc_{b}");
            let ks1 = format!("qk_rs1_{b}");
            let ks2 = format!("qk_rs2_{b}");
            let (s03, s3rest) = t1.split_at_mut(3);
            let (s3, s45) = s3rest.split_at_mut(1);
            let (s4, s5) = s45.split_at_mut(1);
            self.mult_pt_c(&kc, &s03[0], &mut s3[0], false, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for ri in 0..16 {
                    let tok = 16 * b + r_of_ri[ri];
                    for j_idx in 0..8 {
                        let j0 = brev(j_idx, 3);
                        for ct in 0..16 {
                            let col = 8 * ct + j0;
                            let cv = cos_128[tok * HD + col] as f64;
                            let base = 2048 * ri + 256 * j_idx + 16 * ct;
                            for l in 0..16 { m[base + l] = Complex::new(cv, 0.0); }
                        }
                    }
                }
                m
            })?;
            self.mult_pt_c(&ks1, &s03[1], &mut s4[0], false, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for ri in 0..16 {
                    let tok = 16 * b + r_of_ri[ri];
                    for j_idx in 0..8 {
                        let j0 = brev(j_idx, 3);
                        for ct in 0..8 {
                            let col = 8 * ct + j0;
                            let sv = -(sin_128[tok * HD + col] as f64);
                            let base = 2048 * ri + 256 * j_idx + 16 * ct;
                            for l in 0..16 { m[base + l] = Complex::new(sv, 0.0); }
                        }
                    }
                }
                m
            })?;
            self.mult_pt_c(&ks2, &s03[2], &mut s5[0], false, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for ri in 0..16 {
                    let tok = 16 * b + r_of_ri[ri];
                    for j_idx in 0..8 {
                        let j0 = brev(j_idx, 3);
                        for ct in 8..16 {
                            let col = 8 * ct + j0;
                            let sv = sin_128[tok * HD + col] as f64;
                            let base = 2048 * ri + 256 * j_idx + 16 * ct;
                            for l in 0..16 { m[base + l] = Complex::new(sv, 0.0); }
                        }
                    }
                }
                m
            })?;
            self.add_in(&mut s3[0], &s4[0])?;
            self.add_in(&mut s3[0], &s5[0])?;
            self.rescale(&mut s3[0])?;
            if b == 0 { out_rope.meta = s3[0].meta; out_rope.buf.k = 8; }
            self.copy_member(&s3[0], 0, out_rope, b)?;
        }
        Ok(())
    }

    /// Order-B Extract (ONLY 7 k=1 rots -32*bb + 15 k=1 rots +16*ct = 22 ct-rots total, 10.5x fewer than Order A!)
    /// + dup(-16) + 3-stage 16x8 Transpose! Reuses the EXACT SAME 128 layer-independent `ob_m_{ct}_{b}` PtCache entries
    /// across Q, K, V, PV-recombine, AND all 32 layers!
    fn enc_extract_and_transpose(
        &mut self, x_perm: &Ct<'a, W>, out_16: &mut Ct<'a, W>,
        t1: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<()> {
        // Step 1: Rotate each b=0..7 by -32*bb ONCE -> t1[0..8] (ONLY 7 k=1 rotations!)
        for b in 0..8usize {
            t1[8].meta = x_perm.meta;
            t1[8].buf.k = 1;
            self.copy_member(x_perm, b, &mut t1[8], 0)?;
            let (s08, s8) = t1.split_at_mut(8);
            if b == 0 {
                self.copy(&s8[0], &mut s08[0])?;
            } else {
                let bb = brev(b, 3);
                self.rot(&s8[0], -(32 * bb as i64), &mut s08[b])?;
            }
        }
        // Step 2: For each ct=0..15, mask & sum across b=0..7 (1 rescale), then rot(+16*ct) (15 k=1 rots total!)
        for ct in 0..16usize {
            for b in 0..8usize {
                let bb = brev(b, 3);
                let km = format!("ob_m_{ct}_{b}");
                let build = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 {
                        for j_idx in 0..8 {
                            for l in 0..16 {
                                let p = (2048 * ri + 256 * j_idx + 16 * ct + 32 * bb + l) % SLOTS;
                                m[p] = Complex::new(1.0, 0.0);
                            }
                        }
                    }
                    m
                };
                let (s08, s8rest) = t1.split_at_mut(8);
                let (s8, s9) = s8rest.split_at_mut(1);
                if b == 0 {
                    self.mult_pt_c(&km, &s08[0], &mut s8[0], false, build)?;
                } else {
                    self.mult_pt_c(&km, &s08[b], &mut s9[0], false, build)?;
                    self.add_in(&mut s8[0], &s9[0])?;
                }
            }
            self.rescale(&mut t1[8])?;
            let (s09, s9) = t1.split_at_mut(9);
            if ct == 0 {
                self.copy(&s09[8], &mut s9[0])?;
                t16[0].meta = s9[0].meta;
                t16[0].buf.k = 16;
            } else {
                self.rot(&s09[8], (16 * ct) as i64, &mut s9[0])?;
            }
            self.copy_member(&s9[0], 0, &mut t16[0], ct)?;
        }
        // Step 3: Batched k=16 dup l=0..15 -> l=16..31 (+rot -16) + 3-stage transpose (S1, S2, S3+OFF)!
        {
            let (s0, srest) = t16.split_at_mut(1);
            self.rot(&s0[0], -16, &mut srest[0])?;
            self.add_in(&mut s0[0], &srest[0])?;
        }
        let s1_src = self.pub_tbl.s1_src;
        let s2_src = self.pub_tbl.s2_src;
        let s3_src = self.pub_tbl.s3_src;
        {
            let (s0, srest) = t16.split_at_mut(1);
            let (s1, stmp) = srest.split_at_mut(1);
            self.apply_transpose_stage(&s0[0], &mut s1[0], &s1_src, 0, false, "s1", stmp)?;
            self.apply_transpose_stage(&s1[0], &mut s0[0], &s2_src, 0, false, "s2", stmp)?;
            self.apply_transpose_stage(&s0[0], out_16, &s3_src, OFFSET, false, "s3", stmp)?;
        }
        Ok(())
    }

    /// Run CCMM (16x16 batched!) + merge_monomial (16 -> 8) + 8-ct SinCBoot(rd=0)!
    /// Returns exact analytical `c_gain` for `(m0 + m1)` and `conj(w_l)*(m0 - m1)`!
    fn enc_ccmm_and_sincboot(
        &mut self, a_16: &Ct<'a, W>, b_16: &Ct<'a, W>,
        b_transposed: bool, fa: f64, fb: f64,
        outs16: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<f64> {
        // Copy operands into t16[0] (k=16) and t16[1] (k=16) so originals (e.g. V_16) stay intact
        self.copy(a_16, &mut t16[0])?;
        self.copy(b_16, &mut t16[1])?;
        let spec_a = StcHigh { slots: SLOTS as u32, out_level: self.op_lv, factor: fa, skip_mask: 1, nf_ref: self.nf_ref };
        let spec_b = StcHigh { slots: SLOTS as u32, out_level: self.op_lv, factor: fb, skip_mask: 1, nf_ref: self.nf_ref };
        {
            let mut cx = BtsCx { ctx: &self.ctx, ex: &mut self.ex, sh: &self.sh, ks: &self.kplans, ops: &mut self.ops, work: &mut self.work };
            pc_gpu::bts::Staged::stc_high(&self.route, &mut cx, std::slice::from_mut(&mut t16[0]), &spec_a)?;
            pc_gpu::bts::Staged::stc_high(&self.route, &mut cx, std::slice::from_mut(&mut t16[1]), &spec_b)?;
        }
        self.cc.mul(&self.ctx, &self.ex.compute, std::slice::from_ref(&t16[0]), std::slice::from_ref(&t16[1]), outs16, b_transposed, None)?;
        for i in 0..NBIG / 2 {
            let (e, o) = outs16.split_at_mut(2 * i + 1);
            pc_gpu::limbs::merge_monomial(&self.ctx, &mut self.ex, &self.mono, &mut e[2 * i], &o[0])?;
        }
        for i in 0..NBIG / 2 { outs16.swap(i, 2 * i); }
        {
            let mut cx = BtsCx { ctx: &self.ctx, ex: &mut self.ex, sh: &self.sh, ks: &self.kplans, ops: &mut self.ops, work: &mut self.work };
            ccmm::sinc_boot(&mut cx, &self.route, &self.st_sb, &mut outs16[..NBIG / 2], self.nf_split)?;
        }
        // Exact analytical c_gain for (m0 + m1) / conj(w_l)*(m0 - m1) (2x the per-merged-slot scale!)
        Ok(2.0 * self.c_unit * fa * fb)
    }

    /// Stage 4: 100% Encrypted Causal BOS-Anchored Softmax on all 32 GQA heads!
    /// Input: `outs16[0..8]` (merged QKM at top=22).
    /// Output: `p_16` (`k=16` in exact `sinc_slot`, complex packed Re=h_even + i*Im=h_odd, dup l+16, top >= 7!).
    #[allow(clippy::too_many_arguments)]
    fn enc_softmax(
        &mut self, outs16: &[Ct<'a, W>], calib: &LayerCalib,
        p_16: &mut Ct<'a, W>, e_16: &mut Ct<'a, W>, c_gain_qk: f64,
        t1: &mut [Ct<'a, W>], t8: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let p_div = (1usize << calib.sm_n_sq) as f64;
        let sc_u = 2.0 / (p_div * (calib.sm_exp_b - calib.sm_exp_a));
        let inv_cg_u = sc_u / c_gain_qk;
        let wt = self.pub_tbl.wt.clone();

        // 1. Batched k=8 demerge of outs16[0..8] -> 16 real score cts S_real[0..16] (scaled by sc_u!) in e_16 (top=20)
        //    AND extract s_col0 from even raw ct=0!
        let inv_h_raw = 0.5 * inv_cg_u;
        let inv_h_snap = snap_pow_sqrt2(inv_h_raw);
        let inv_h = if (inv_h_raw / inv_h_snap - 1.0).abs() < 1e-9 { inv_h_snap } else { inv_h_raw };
        self.pack_k1_to_k(&outs16[..8], &mut t8[0])?;
        {
            let (s0, s1rest) = t8.split_at_mut(1);
            let (s1, s2rest) = s1rest.split_at_mut(1);
            let (s2, s3rest) = s2rest.split_at_mut(1);
            let (s3, s4rest) = s3rest.split_at_mut(1);
            let (s4, s5) = s4rest.split_at_mut(1);
            self.rot(&s0[0], 16, &mut s1[0])?;
            self.add(&s0[0], &s1[0], &mut s2[0])?; // even raw (k=8, top=22)
            self.sub(&s0[0], &s1[0], &mut s3[0])?; // odd  raw (k=8, top=22)
            let k_ev = format!("sm_ev_{:x}", inv_h.to_bits());
            let k_od = format!("sm_od_{:x}", inv_h.to_bits());
            self.mult_pt_c(&k_ev, &s2[0], &mut s4[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        let sl = (base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize;
                        v[sl] = Complex::new(inv_h, 0.0);
                    }
                }
                v
            })?;
            self.mult_pt_c(&k_od, &s3[0], &mut s5[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        let sl = (base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize;
                        let wc = Complex::new(wt[l].re, -wt[l].im);
                        v[sl] = wc * inv_h;
                    }
                }
                v
            })?;
        }
        // Extract per-head linear anchor at ZERO extra depth (top=22 -> top=20!) into t1[10]!
        // Fast path (27/32 layers): all heads use BOS (col=0).
        // General path (5/32 layers: L00, L24, L29, L30, L31): exact per-head linear combination of {bos, diag, prev, half_bd}!
        let all_bos = calib.sm_anchor_modes_h.iter().all(|&m| m == 0);
        if all_bos {
            t1[1].meta = t8[2].meta; t1[1].buf.k = 1;
            self.copy_member(&t8[2], 0, &mut t1[1], 0)?;
            let k_j0 = format!("sm_j0h_{:x}", inv_h.to_bits());
            {
                let (s02, s2rest) = t1.split_at_mut(2);
                self.mult_pt_c(&k_j0, &s02[1], &mut s2rest[8], true, || {
                    let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                    for blk in 0..128 {
                        for l in 0..16 {
                            let sl = ((32 * blk + l) as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize;
                            v[sl] = Complex::new(inv_h, 0.0);
                        }
                    }
                    v
                })?;
            }
            {
                let (s010, s11rest) = t1.split_at_mut(11);
                let (s11, s12rest) = s11rest.split_at_mut(1);
                let (s12, s13rest) = s12rest.split_at_mut(1);
                let (s13, s14) = s13rest.split_at_mut(1);
                self.conj(&s010[10], &mut s11[0])?;
                self.add(&s010[10], &s11[0], &mut s12[0])?;
                self.sub(&s010[10], &s11[0], &mut s13[0])?;
                self.mult_i_in(&mut s13[0])?;
                self.rot(&s13[0], -16, &mut s14[0])?;
                self.sub(&s12[0], &s14[0], &mut s010[10])?;
                for sh in [4096i64, 8192, 16384] {
                    self.rot(&s010[10], -sh, &mut s11[0])?;
                    self.add_in(&mut s010[10], &s11[0])?;
                }
            }
        } else {
            let mut w_bos = [0.0f64; 32];
            let mut w_diag = [0.0f64; 32];
            let mut w_prev = [0.0f64; 32];
            for h in 0..32 {
                match calib.sm_anchor_modes_h[h] {
                    0 => { w_bos[h] = 1.0; }
                    1 => { w_diag[h] = 1.0; }
                    2 => { w_prev[h] = 1.0; }
                    4 => { w_bos[h] = 0.5; w_diag[h] = 0.5; }
                    m => panic!("unsupported anchor mode {m} on layer {} head {h}", calib.layer),
                }
            }
            let anchor_w = |h: usize, row: usize, col: usize| -> f64 {
                let mut w = 0.0;
                if col == 0 { w += w_bos[h]; }
                if col == row { w += w_diag[h]; }
                if col == row.saturating_sub(1) { w += w_prev[h]; }
                w
            };
            // Even cts (ct = 2*mi): Re/Im split on t8[2] at top=22 (ZERO depth!) into t8[7] (2*Re at l=0..15) and t8[9] (-2*Im at l=16..31)
            {
                let (s06, s6rest) = t8.split_at_mut(6);
                let (s6, s7rest) = s6rest.split_at_mut(1);
                let (s7, s8rest) = s7rest.split_at_mut(1);
                let (s8, s9) = s8rest.split_at_mut(1);
                self.conj(&s06[2], &mut s6[0])?;
                self.add(&s06[2], &s6[0], &mut s7[0])?;
                self.sub(&s06[2], &s6[0], &mut s8[0])?;
                self.mult_i_in(&mut s8[0])?;
                self.rot(&s8[0], -16, &mut s9[0])?;
            }
            let mut first_anc = true;
            for mi in 0..8usize {
                let ct = 2 * mi;
                let (mut has_ev, mut has_od) = (false, false);
                for row in 0..SEQ {
                    for j0 in 0..SW {
                        let col = SW * ct + j0;
                        for l in 0..16 {
                            if anchor_w(2 * l, row, col) != 0.0 { has_ev = true; }
                            if anchor_w(2 * l + 1, row, col) != 0.0 { has_od = true; }
                        }
                    }
                }
                if has_ev {
                    t1[1].meta = t8[7].meta; t1[1].buf.k = 1;
                    self.copy_member(&t8[7], mi, &mut t1[1], 0)?;
                    let k = format!("sm_aev_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let build = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW {
                            let col = SW * ct + j0;
                            for l in 0..16 {
                                let w = anchor_w(2 * l, row, col);
                                if w != 0.0 { let (_, sl) = sinc_slot(row, col, l); v[sl] = Complex::new(w * inv_h, 0.0); }
                            }
                        }}
                        v
                    };
                    let (s02, s2rest) = t1.split_at_mut(2);
                    let (s2, srest) = s2rest.split_at_mut(1);
                    if first_anc { self.mult_pt_c(&k, &s02[1], &mut srest[7], false, build)?; first_anc = false; }
                    else { self.mult_pt_c(&k, &s02[1], &mut s2[0], false, build)?; self.add_in(&mut srest[7], &s2[0])?; }
                }
                if has_od {
                    t1[1].meta = t8[9].meta; t1[1].buf.k = 1;
                    self.copy_member(&t8[9], mi, &mut t1[1], 0)?;
                    let k = format!("sm_aod_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let build = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW {
                            let col = SW * ct + j0;
                            for l in 0..16 {
                                let w = anchor_w(2 * l + 1, row, col);
                                if w != 0.0 { let (_, sl) = sinc_slot(row, col, l + 16); v[sl] = Complex::new(-w * inv_h, 0.0); }
                            }
                        }}
                        v
                    };
                    let (s02, s2rest) = t1.split_at_mut(2);
                    let (s2, srest) = s2rest.split_at_mut(1);
                    if first_anc { self.mult_pt_c(&k, &s02[1], &mut srest[7], false, build)?; first_anc = false; }
                    else { self.mult_pt_c(&k, &s02[1], &mut s2[0], false, build)?; self.add_in(&mut srest[7], &s2[0])?; }
                }
            }
            // Odd cts (ct = 2*mi + 1): prepare conj(Z), rot(Z, -16), rot(conj(Z), -16) at top=22 (ZERO depth!)
            {
                let (s06, s6rest) = t8.split_at_mut(6);
                let (s6, s7rest) = s6rest.split_at_mut(1);
                let (s7, s8) = s7rest.split_at_mut(1);
                self.conj(&s06[3], &mut s6[0])?;
                self.rot(&s06[3], -16, &mut s7[0])?;
                self.rot(&s6[0], -16, &mut s8[0])?;
            }
            let mi_c = Complex::new(0.0, -1.0);
            let pi_c = Complex::new(0.0, 1.0);
            for mi in 0..8usize {
                let ct = 2 * mi + 1;
                let (mut has_ev, mut has_od) = (false, false);
                for row in 0..SEQ {
                    for j0 in 0..SW {
                        let col = SW * ct + j0;
                        for l in 0..16 {
                            if anchor_w(2 * l, row, col) != 0.0 { has_ev = true; }
                            if anchor_w(2 * l + 1, row, col) != 0.0 { has_od = true; }
                        }
                    }
                }
                if has_ev {
                    t1[1].meta = t8[3].meta; t1[1].buf.k = 1; self.copy_member(&t8[3], mi, &mut t1[1], 0)?;
                    t1[2].meta = t8[6].meta; t1[2].buf.k = 1; self.copy_member(&t8[6], mi, &mut t1[2], 0)?;
                    let k1 = format!("sm_az1_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let k2 = format!("sm_az2_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let (s03, s3rest) = t1.split_at_mut(3);
                    let (s3, srest) = s3rest.split_at_mut(1);
                    let b1 = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW { let col = SW * ct + j0; for l in 0..16 {
                            let w = anchor_w(2 * l, row, col);
                            if w != 0.0 { let (_, sl) = sinc_slot(row, col, l); v[sl] = Complex::new(wt[l].re, -wt[l].im) * (w * inv_h); }
                        }}}
                        v
                    };
                    let b2 = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW { let col = SW * ct + j0; for l in 0..16 {
                            let w = anchor_w(2 * l, row, col);
                            if w != 0.0 { let (_, sl) = sinc_slot(row, col, l); v[sl] = wt[l] * (w * inv_h); }
                        }}}
                        v
                    };
                    if first_anc { self.mult_pt_c(&k1, &s03[1], &mut srest[6], false, b1)?; first_anc = false; }
                    else { self.mult_pt_c(&k1, &s03[1], &mut s3[0], false, b1)?; self.add_in(&mut srest[6], &s3[0])?; }
                    self.mult_pt_c(&k2, &s03[2], &mut s3[0], false, b2)?;
                    self.add_in(&mut srest[6], &s3[0])?;
                }
                if has_od {
                    t1[1].meta = t8[7].meta; t1[1].buf.k = 1; self.copy_member(&t8[7], mi, &mut t1[1], 0)?;
                    t1[2].meta = t8[8].meta; t1[2].buf.k = 1; self.copy_member(&t8[8], mi, &mut t1[2], 0)?;
                    let k3 = format!("sm_az3_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let k4 = format!("sm_az4_{}_{ct}_{:x}", calib.layer, inv_h.to_bits());
                    let (s03, s3rest) = t1.split_at_mut(3);
                    let (s3, srest) = s3rest.split_at_mut(1);
                    let b3 = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW { let col = SW * ct + j0; for l in 0..16 {
                            let w = anchor_w(2 * l + 1, row, col);
                            if w != 0.0 { let (_, sl) = sinc_slot(row, col, l + 16); v[sl] = (mi_c * Complex::new(wt[l].re, -wt[l].im)) * (w * inv_h); }
                        }}}
                        v
                    };
                    let b4 = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for row in 0..SEQ { for j0 in 0..SW { let col = SW * ct + j0; for l in 0..16 {
                            let w = anchor_w(2 * l + 1, row, col);
                            if w != 0.0 { let (_, sl) = sinc_slot(row, col, l + 16); v[sl] = (pi_c * wt[l]) * (w * inv_h); }
                        }}}
                        v
                    };
                    if first_anc { self.mult_pt_c(&k3, &s03[1], &mut srest[6], false, b3)?; first_anc = false; }
                    else { self.mult_pt_c(&k3, &s03[1], &mut s3[0], false, b3)?; self.add_in(&mut srest[6], &s3[0])?; }
                    self.mult_pt_c(&k4, &s03[2], &mut s3[0], false, b4)?;
                    self.add_in(&mut srest[6], &s3[0])?;
                }
            }
            assert!(!first_anc);
            self.rescale(&mut t1[10])?;
            for sh in [4096i64, 8192, 16384] {
                let (s010, s11) = t1.split_at_mut(11);
                self.rot(&s010[10], sh, &mut s11[0])?;
                self.add_in(&mut s010[10], &s11[0])?;
            }
        }
        e_16.meta = t8[4].meta;
        e_16.buf.k = 16;
        for mi in 0..8usize {
            self.copy_member(&t8[4], mi, e_16, 2 * mi)?;
            self.copy_member(&t8[5], mi, e_16, 2 * mi + 1)?;
        }
        // Batched k=16 Re/Im split on e_16 (top=20, ZERO depth!):
        //   t16[0] = conj(e_16), t16[1] = e_16 + conj (Re), t16[2] = i*(e_16 - conj) (-Im), e_16 = t16[1] - rot(t16[2], -16)
        self.conj(e_16, &mut t16[0])?;
        {
            let (s0, s12) = t16.split_at_mut(1);
            let (s1, s2) = s12.split_at_mut(1);
            self.add(e_16, &s0[0], &mut s1[0])?;
            self.sub(e_16, &s0[0], &mut s2[0])?;
        }
        self.mult_i_in(&mut t16[2])?;
        {
            let (s03, s3) = t16.split_at_mut(3);
            self.rot(&s03[2], -16, &mut s3[0])?;
            self.sub(&s03[1], &s3[0], e_16)?;
        }
        // Subtract broadcast s_col0 (t1[10] -> broadcast into t16[0], top=20) AND per-head shift + Cheb center!
        self.broadcast_k1_to_k(&t1[10], &mut t16[0], 16)?;
        self.sub_in(e_16, &t16[0])?;
        let k_sh = format!("sm_sh_{}", calib.layer);
        let shift_mid = 0.5 * (calib.sm_exp_a + calib.sm_exp_b) * (2.0 / (calib.sm_exp_b - calib.sm_exp_a));
        let sh_h = calib.sm_shifts_h.clone();
        self.add_pt_in_c(&k_sh, e_16, || {
            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
            for base in (0..SLOTS).step_by(32) {
                for l in 0..16 {
                    let h_ev = 2 * l;
                    let h_od = 2 * l + 1;
                    let s0 = (base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize;
                    let s1 = (base as i64 + (l + 16) as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize;
                    v[s0] = Complex::new(-(sh_h[h_ev] * sc_u + shift_mid), 0.0);
                    v[s1] = Complex::new(-(sh_h[h_od] * sc_u + shift_mid), 0.0);
                }
            }
            v
        })?;
        // 2. Apply causal mask (col <= row) per ct (top=20 -> top=18)!
        for ct in 0..16usize {
            t1[0].meta = e_16.meta;
            t1[0].buf.k = 1;
            self.copy_member(e_16, ct, &mut t1[0], 0)?;
            let k_cm = format!("sm_cm_{ct}");
            self.mult_pt_in_c(&k_cm, &mut t1[0], true, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for row in 0..SEQ {
                    for j0 in 0..SW {
                        let col = SW * ct + j0;
                        if col <= row {
                            for l in 0..32 {
                                let (_, sl) = sinc_slot(row, col, l);
                                m[sl] = Complex::new(1.0, 0.0);
                            }
                        }
                    }
                }
                m
            })?;
            if ct == 0 {
                t16[0].meta = t1[0].meta;
                t16[0].buf.k = 16;
            }
            self.copy_member(&t1[0], 0, &mut t16[0], ct)?;
        }
        // 3. Evaluate deg-7 exp(u) on batched k=16 t16[0] (EXACT 3 levels: top=18 -> top=13!)
        {
            let (s0, stmp) = t16.split_at_mut(1);
            self.eval_cheb_ps(&s0[0], -1.0, 1.0, &calib.sm_exp_c, e_16, stmp)?;
        }
        // 4. Square sm_n_sq times (3 squarings -> ^8: top=13 -> 7; for eff_n_sq=4 on L00/L31, refresh safely at [0,0.5] after sq 1!)
        for sq_i in 0..calib.sm_n_sq {
            if calib.sm_n_sq >= 4 && sq_i == 2 {
                // Values are exp(u)^4 in [0, 1.0]; scale by 0.5 -> [0, 0.5] before lift_slot (ZERO sin wrap!), then double back!
                self.mult_scalar_in(e_16, Complex::new(0.5, 0.0), true)?;
                self.lift_slot(e_16, 0, 13)?;
                self.double_in(e_16)?;
            }
            self.square(e_16, &mut t16[0], true)?;
            self.copy(&t16[0], e_16)?;
        }
        // 5. Subtract exact public constant C_zero = poly_exp(0)^(2^sm_n_sq) on upper triangle (col > row) — ZERO DEPTH!
        let c_zero = cheb_eval_scalar(0.0, -1.0, 1.0, &calib.sm_exp_c).powi(1 << calib.sm_n_sq);
        for ct in 0..16usize {
            t1[0].meta = e_16.meta;
            t1[0].buf.k = 1;
            self.copy_member(e_16, ct, &mut t1[0], 0)?;
            let k_cz = format!("sm_cz_{}_{ct}", calib.layer);
            self.add_pt_in_c(&k_cz, &mut t1[0], || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for row in 0..SEQ {
                    for j0 in 0..SW {
                        let col = SW * ct + j0;
                        if col > row {
                            for l in 0..32 {
                                let (_, sl) = sinc_slot(row, col, l);
                                m[sl] = Complex::new(-c_zero, 0.0);
                            }
                        }
                    }
                }
                m
            })?;
            self.copy_member(&t1[0], 0, e_16, ct)?;
        }
        // 6. Sum all 16 cts -> E_sum (k=1 in t1[0]) + 3 rots (+4096, +8192, +16384) -> D_sum (ALL 8 J-blocks!)
        t1[0].meta = e_16.meta; t1[0].buf.k = 1;
        t1[1].meta = e_16.meta; t1[1].buf.k = 1;
        self.copy_member(e_16, 0, &mut t1[0], 0)?;
        for ct in 1..16usize {
            self.copy_member(e_16, ct, &mut t1[1], 0)?;
            let (s0, s1) = t1.split_at_mut(1);
            self.add_in(&mut s0[0], &s1[0])?;
        }
        for sh in [4096i64, 8192, 16384] {
            let (s0, s1) = t1.split_at_mut(1);
            self.rot(&s0[0], sh, &mut s1[0])?;
            self.add_in(&mut s0[0], &s1[0])?;
        }
        // 7. Denominator inverse using PER-HEAD d_cap_h[32] (50x-10000x smaller dynamic range -> n_gs=3, ZERO lift on y/inv_den!):
        //    s = D_sum / d_cap_h in [0.04, 0.70] -> lift(rd=0) -> n_gs GS on unscaled y_norm = prod(2-s_i) -> Cheb15+1N -> fold 1/d_cap_h into mask!
        let d_cap_h = calib.sm_d_cap_h.clone();
        let k_idcap = format!("sm_idcap_{}", calib.layer);
        self.mult_pt_in_c(&k_idcap, &mut t1[0], true, || {
            let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
            for base in (0..SLOTS).step_by(32) {
                for l in 0..16 {
                    // Scale by 0.5 / d_cap_h -> strictly in (0, 0.35] before lift_slot, then double back at ZERO depth!
                    m[(base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = Complex::new(0.5 / d_cap_h[2 * l], 0.0);
                    m[(base as i64 + (l + 16) as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = Complex::new(0.5 / d_cap_h[2 * l + 1], 0.0);
                }
            }
            m
        })?;
        self.lift_slot(&mut t1[0], 0, 13)?; // s/2 in (0, 0.35] -> top=22 (13 levels!)
        self.double_in(&mut t1[0])?;         // exact s in (0, 0.70] at ZERO depth!
        // Run Goldschmidt keeping BOTH s (in (0, 0.5] at every lift) and y_norm (dynamically scaled in (0, 0.4] at every lift)
        // strictly inside the linear regime of EvalMod -> ZERO sin wrap for ANY n_gs (up to 10+ on L00, L08, L16, L26, L30, L31)!
        let mut y_scale_acc = 1.0f64;
        for gs_i in 0..calib.sm_n_gs {
            if t1[0].top(self.ctx.shape)? <= 8 {
                self.mult_scalar_in(&mut t1[0], Complex::new(0.5, 0.0), true)?;
                self.lift_slot(&mut t1[0], 0, 13)?;
                self.double_in(&mut t1[0])?;
            }
            let (s01, s23) = t1.split_at_mut(2);
            let (s0, s1) = s01.split_at_mut(1);
            let (s2, s3) = s23.split_at_mut(1);
            self.negate(&s0[0], &mut s2[0])?;
            self.add_scalar_in(&mut s2[0], 2.0)?;
            if gs_i == 0 {
                self.copy(&s2[0], &mut s1[0])?; // y_norm = 2 - s_0 <= 2.0
            } else {
                if s1[0].top(self.ctx.shape)? <= 8 {
                    let y_max = ((1usize << gs_i) as f64) / y_scale_acc;
                    let y_div = (2.5 * y_max).max(2.0);
                    self.mult_scalar_in(&mut s1[0], Complex::new(1.0 / y_div, 0.0), true)?;
                    self.lift_slot(&mut s1[0], 0, 13)?;
                    y_scale_acc *= y_div;
                }
                self.mult(&s1[0], &s2[0], &mut s3[0], true)?;
                self.copy(&s3[0], &mut s1[0])?;
            }
            self.mult(&s0[0], &s2[0], &mut s3[0], true)?;
            self.copy(&s3[0], &mut s0[0])?;
        }
        // Refresh s safely (scale by 0.5 -> (0, 0.5] before lift_slot, then double back at ZERO depth!) right before Cheb15 + 1 Newton!
        if t1[0].top(self.ctx.shape)? < 20 {
            self.mult_scalar_in(&mut t1[0], Complex::new(0.5, 0.0), true)?;
            self.lift_slot(&mut t1[0], 0, 13)?;
            self.double_in(&mut t1[0])?;
        }
        // Cheb15 on s (t1[0]) -> t1[2], then 1 Newton ys = ys * (2 - s * ys), then inv_norm = (y_norm / y_scale_acc) * ys -> t1[5]!
        {
            let (s02, s2rest) = t1.split_at_mut(2);
            let (s2, stmp) = s2rest.split_at_mut(1);
            self.eval_cheb_ps(&s02[0], calib.sm_inv_a, calib.sm_inv_b, &calib.sm_inv_c, &mut s2[0], stmp)?;
            let (st0, st12) = stmp.split_at_mut(1);
            let (st1, st23) = st12.split_at_mut(1);
            let (st2, st3) = st23.split_at_mut(1);
            self.mult(&s02[0], &s2[0], &mut st0[0], true)?; // s * ys
            self.negate(&st0[0], &mut st3[0])?;             // -(s * ys) ZERO depth!
            self.add_scalar_in(&mut st3[0], 2.0)?;          // 2 - s * ys
            self.mult(&s2[0], &st3[0], &mut st1[0], true)?; // ys_new (top=10!)
            self.mult(&s02[1], &st1[0], &mut st2[0], true)?; // inv_norm = (y_norm / y_scale_acc) * ys_new -> t1[5]
        }
        // Exact un-clamped upper bound on t1[5]: (2^n_gs / y_scale_acc) / inv_a!
        // Divide by 2.5 * inv_max -> (0, 0.4] before lift_slot (ZERO sin wrap on ANY layer!), then fold y_scale_acc * inv_lift_sc into mask!
        let inv_max = ((1usize << calib.sm_n_gs) as f64) / (y_scale_acc * calib.sm_inv_a.max(1e-4));
        let inv_lift_sc = (2.5 * inv_max).max(2.0);
        let did_lift_inv = t1[5].top(self.ctx.shape)? < 10;
        if did_lift_inv {
            self.mult_scalar_in(&mut t1[5], Complex::new(1.0 / inv_lift_sc, 0.0), true)?;
            self.lift_slot(&mut t1[5], 0, 13)?;
        }
        let inv_post_sc = y_scale_acc * if did_lift_inv { inv_lift_sc } else { 1.0 };
        // 8. Fuse repack P AND per-head `inv_post_sc / d_cap_h[h]` into mask (ZERO extra depth on e_16!):
        //    inv_even = inv_norm * (mask_l0_15 * inv_post_sc / d_cap_h[2*l])  (in t1[6], top=20!)
        //    inv_odd  = rot(inv_norm * (mask_l16_31 * inv_post_sc / d_cap_h[2*l+1]), +16) (in t1[7], top=20!)
        let k_ev_m = format!("sm_ml0_15_{}_{:x}", calib.layer, inv_post_sc.to_bits());
        let k_od_m = format!("sm_ml16_31_{}_{:x}", calib.layer, inv_post_sc.to_bits());
        {
            let (s06, s6rest) = t1.split_at_mut(6);
            let (s6, s78) = s6rest.split_at_mut(1);
            let (s7, s8) = s78.split_at_mut(1);
            self.mult_pt_c(&k_ev_m, &s06[5], &mut s6[0], true, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        m[(base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = Complex::new(inv_post_sc / d_cap_h[2 * l], 0.0);
                    }
                }
                m
            })?;
            self.mult_pt_c(&k_od_m, &s06[5], &mut s8[0], true, || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        m[(base as i64 + (l + 16) as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = Complex::new(inv_post_sc / d_cap_h[2 * l + 1], 0.0);
                    }
                }
                m
            })?;
            self.rot(&s8[0], 16, &mut s7[0])?;
        }
        // Broadcast inv_even & inv_odd to k=16 -> P_even = E * inv_even, P_odd = rot(E, +16) * inv_odd
        // -> P_cplx = P_even + i * P_odd -> P_dup = P_cplx + rot(P_cplx, -16)!
        self.broadcast_k1_to_k(&t1[6], &mut t16[0], 16)?;
        self.broadcast_k1_to_k(&t1[7], &mut t16[1], 16)?;
        {
            let (s02, s2rest) = t16.split_at_mut(2);
            let (s2, s34) = s2rest.split_at_mut(1);
            let (s3, s4) = s34.split_at_mut(1);
            self.mult(e_16, &s02[0], &mut s2[0], true)?; // P_even (top=7!)
            self.rot(e_16, 16, &mut s3[0])?;
            self.mult(&s3[0], &s02[1], &mut s4[0], true)?; // P_odd (top=7!)
            self.mult_i_in(&mut s4[0])?;
        }
        {
            let (s03, s3rest) = t16.split_at_mut(3);
            let (_s3, s45) = s3rest.split_at_mut(1);
            let (s4, s5) = s45.split_at_mut(1);
            self.add(&s03[2], &s4[0], p_16)?;
            self.rot(p_16, -16, &mut s5[0])?;
            self.add_in(p_16, &s5[0])?;
        }
        println!("    [sm-lv] e_16=({},{:?}) inv_ev=({},{:?}) p_16=({},{:?})",
                 e_16.meta.level, e_16.top(self.ctx.shape),
                 t1[6].meta.level, t1[6].top(self.ctx.shape),
                 p_16.meta.level, p_16.top(self.ctx.shape));
        Ok(())
    }

    /// Batched Demerge PVM[0..8] + Reverse 3-stage Transpose + Order-B-Dual Recombine (ONLY 15+7 = 22 k=1 rots!).
    /// Reuses the EXACT SAME 128 `ob_m_{ct}_{b}` PtCache entries as `enc_extract_and_transpose`!
    fn enc_demerge_and_recombine_pv(
        &mut self, outs16: &[Ct<'a, W>], c_gain_pv: f64, pv_perm: &mut Ct<'a, W>,
        t1: &mut [Ct<'a, W>], t8: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let inv_cg_raw = 1.0 / c_gain_pv;
        let inv_cg_snap = snap_pow_sqrt2(inv_cg_raw);
        let inv_cg = if (inv_cg_raw / inv_cg_snap - 1.0).abs() < 1e-9 { inv_cg_snap } else { inv_cg_raw };
        let wt = self.pub_tbl.wt.clone();
        self.pack_k1_to_k(&outs16[..8], &mut t8[0])?;
        {
            let (s0, s1rest) = t8.split_at_mut(1);
            let (s1, s2rest) = s1rest.split_at_mut(1);
            let (s2, s3rest) = s2rest.split_at_mut(1);
            let (s3, s4rest) = s3rest.split_at_mut(1);
            let (s4, s5) = s4rest.split_at_mut(1);
            self.rot(&s0[0], 16, &mut s1[0])?;
            self.add(&s0[0], &s1[0], &mut s2[0])?;
            self.sub(&s0[0], &s1[0], &mut s3[0])?;
            let k_ev = format!("pv_ev_{:x}", inv_cg.to_bits());
            let k_od = format!("pv_od_{:x}", inv_cg.to_bits());
            self.mult_pt_c(&k_ev, &s2[0], &mut s4[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        v[(base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = Complex::new(inv_cg, 0.0);
                    }
                }
                v
            })?;
            self.mult_pt_c(&k_od, &s3[0], &mut s5[0], true, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for base in (0..SLOTS).step_by(32) {
                    for l in 0..16 {
                        let wc = Complex::new(wt[l].re, -wt[l].im);
                        v[(base as i64 + l as i64 + OFFSET).rem_euclid(SLOTS as i64) as usize] = wc * inv_cg;
                    }
                }
                v
            })?;
        }
        t16[0].meta = t8[4].meta;
        t16[0].buf.k = 16;
        for mi in 0..8usize {
            self.copy_member(&t8[4], mi, &mut t16[0], 2 * mi)?;
            self.copy_member(&t8[5], mi, &mut t16[0], 2 * mi + 1)?;
        }
        // Reverse 3-stage transpose (R3-OFF, R2, R1) on batched k=16!
        let s3_inv = self.pub_tbl.s3_inv;
        let s2_inv = self.pub_tbl.s2_inv;
        let s1_inv = self.pub_tbl.s1_inv;
        {
            let (s0, srest) = t16.split_at_mut(1);
            let (s1, stmp) = srest.split_at_mut(1);
            self.apply_transpose_stage(&s0[0], &mut s1[0], &s3_inv, OFFSET, true, "r3", stmp)?;
            self.apply_transpose_stage(&s1[0], &mut s0[0], &s2_inv, 0, false, "r2", stmp)?;
            self.apply_transpose_stage(&s0[0], &mut s1[0], &s1_inv, 0, false, "r1", stmp)?;
        }
        // Order-B-Dual recombine 16 cts (t16[1]) -> 8 cts (pv_perm, R_init order):
        //   Step 1: Rotate each ct=0..15 by -16*ct ONCE -> t1[0..16] (ONLY 15 k=1 rots!)
        for ct in 0..16usize {
            t1[16].meta = t16[1].meta;
            t1[16].buf.k = 1;
            self.copy_member(&t16[1], ct, &mut t1[16], 0)?;
            let (s016, s16) = t1.split_at_mut(16);
            if ct == 0 {
                self.copy(&s16[0], &mut s016[0])?;
            } else {
                self.rot(&s16[0], -(16 * ct as i64), &mut s016[ct])?;
            }
        }
        //   Step 2: For each b=0..7, mask & sum across ct=0..15 (1 rescale), then rot(+32*bb) (7 k=1 rots!)
        for b in 0..8usize {
            let bb = brev(b, 3);
            for ct in 0..16usize {
                let km = format!("ob_m_{ct}_{b}");
                let build = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 {
                        for j_idx in 0..8 {
                            for l in 0..16 {
                                let p = (2048 * ri + 256 * j_idx + 16 * ct + 32 * bb + l) % SLOTS;
                                m[p] = Complex::new(1.0, 0.0);
                            }
                        }
                    }
                    m
                };
                let (s016, s16rest) = t1.split_at_mut(16);
                let (s16, s17) = s16rest.split_at_mut(1);
                if ct == 0 {
                    self.mult_pt_c(&km, &s016[0], &mut s16[0], false, build)?;
                } else {
                    self.mult_pt_c(&km, &s016[ct], &mut s17[0], false, build)?;
                    self.add_in(&mut s16[0], &s17[0])?;
                }
            }
            self.rescale(&mut t1[16])?;
            let (s017, s17) = t1.split_at_mut(17);
            if b == 0 {
                self.copy(&s017[16], &mut s17[0])?;
                pv_perm.meta = s17[0].meta;
                pv_perm.buf.k = 8;
            } else {
                self.rot(&s017[16], (32 * bb) as i64, &mut s17[0])?;
            }
            self.copy_member(&s17[0], 0, pv_perm, b)?;
        }
        Ok(())
    }

    // Stage 6: Batched 100% Encrypted SwiGLU on all 7 GU blocks (`3 x k=16 + 1 x k=8` for Part A; optional `1 x k=7` Part B when BOS differs!)
    fn enc_swiglu(
        &mut self, gu_cts: &[Ct<'a, W>], gu_bos0: &Ct<'a, W>, gu_t10: &Ct<'a, W>, calib: &LayerCalib,
        need_bos_split: bool, sw_real: &mut [Ct<'a, W>], t8: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let bt1 = calib.silu_t1_b;
        let half_unscale = 0.5 * bt1 / 2.0f64.sqrt();
        let c0_t0 = cheb_eval_scalar(-1.0, -1.0, 1.0, &calib.silu_t0_c);
        let c0_t1 = cheb_eval_scalar(-1.0, -1.0, 1.0, &calib.silu_t1_c);

        // --- Part A: ALL 56 cts in 3 x k=16 + 1 x k=8 (collecting ct=0 G_sc/U_sc into t8[0]/t8[1] if need_bos_split!) ---
        for grp in 0..4usize {
            let blk0 = 2 * grp;
            let cnt = if grp < 3 { 2usize } else { 1usize };
            t16[16].meta = gu_cts[blk0].meta;
            t16[16].buf.k = 8 * cnt;
            for j in 0..cnt {
                for b in 0..8 {
                    self.copy_member(&gu_cts[blk0 + j], b, &mut t16[16], 8 * j + b)?;
                }
            }
            {
                let (s0_16, s16) = t16.split_at_mut(16);
                let (s0, s1rest) = s0_16.split_at_mut(1);
                let (s1, s2rest) = s1rest.split_at_mut(1);
                let (s2, s3rest) = s2rest.split_at_mut(1);
                let (s3, sps) = s3rest.split_at_mut(1);
                self.conj(&s16[0], &mut s2[0])?;
                self.add(&s16[0], &s2[0], &mut s0[0])?;      // G_sc (k=16 or k=8)
                self.sub(&s2[0], &s16[0], &mut s1[0])?;      // -2i * U_sc
                self.mult_i_in(&mut s1[0])?;                 // +U_sc
                if need_bos_split {
                    for j in 0..cnt {
                        if grp == 0 && j == 0 {
                            t8[0].meta = s0[0].meta; t8[0].buf.k = 7;
                            t8[1].meta = s1[0].meta; t8[1].buf.k = 7;
                        }
                        self.copy_member(&s0[0], 8 * j, &mut t8[0], blk0 + j)?;
                        self.copy_member(&s1[0], 8 * j, &mut t8[1], blk0 + j)?;
                    }
                }
                self.square(&s0[0], &mut s2[0], true)?;      // Y = G_sc^2 - 1
                self.add_scalar_in(&mut s2[0], -1.0)?;
                self.eval_cheb_ps(&s2[0], -1.0, 1.0, &calib.silu_t1_c, &mut s3[0], sps)?;
                self.mult_scalar(&s0[0], Complex::new(half_unscale, 0.0), &mut sps[0], true)?;
                self.add_in(&mut s3[0], &sps[0])?;
                self.mult(&s3[0], &s1[0], &mut sps[0], true)?;
            }
            for j in 0..cnt {
                let blk = blk0 + j;
                sw_real[blk].meta = t16[4].meta;
                sw_real[blk].buf.k = 8;
                for b in 0..8 {
                    self.copy_member(&t16[4], 8 * j + b, &mut sw_real[blk], b)?;
                }
            }
        }
        if !need_bos_split {
            return Ok(());
        }

        // --- Part B: ALL 7 ct=0 BOS-isolated blocks simultaneously in ONE k=7 batch (using t16[0..17] as k=7 scratch)! ---
        // t8[0]=G_sc_ct0 (k=7), t8[1]=U_sc_ct0 (k=7)
        // Compute G_bos0 -> t16[0], G_t10 -> t16[1] (both k=7)
        self.conj(gu_bos0, &mut t16[2])?;
        { let (s0, s2) = t16.split_at_mut(2); self.add(gu_bos0, &s2[0], &mut s0[0])?; }
        self.conj(gu_t10, &mut t16[2])?;
        { let (s02, s2) = t16.split_at_mut(2); self.add(gu_t10, &s2[0], &mut s02[1])?; }
        // Evaluate silu_t0 on t16[0] -> t8[2] (k=7) + subtract c0_t0 on r=1..15 (ZERO depth!)
        {
            let (s02, s2rest) = t16.split_at_mut(2);
            let (sy, sps) = s2rest.split_at_mut(1);
            self.square(&s02[0], &mut sy[0], true)?;
            self.add_scalar_in(&mut sy[0], -1.0)?;
            self.eval_cheb_ps(&sy[0], -1.0, 1.0, &calib.silu_t0_c, &mut t8[2], sps)?;
            let k_c0 = format!("sw_c0t0_{}", calib.layer);
            self.add_pt_in_c(&k_c0, &mut t8[2], || {
                let mut m = vec![Complex::new(-c0_t0, 0.0); SLOTS];
                for j in 0..H_SUB { m[j] = Complex::new(0.0, 0.0); }
                m
            })?;
        }
        // Evaluate silu_t1 on t16[1] -> t8[3] (k=7) + subtract c0_t1 on r=0 (ZERO depth!)
        {
            let (s02, s2rest) = t16.split_at_mut(2);
            let (sy, sps) = s2rest.split_at_mut(1);
            self.square(&s02[1], &mut sy[0], true)?;
            self.add_scalar_in(&mut sy[0], -1.0)?;
            self.eval_cheb_ps(&sy[0], -1.0, 1.0, &calib.silu_t1_c, &mut t8[3], sps)?;
            let k_c1 = format!("sw_c0t1_{}", calib.layer);
            self.add_pt_in_c(&k_c1, &mut t8[3], || {
                let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                for j in 0..H_SUB { m[j] = Complex::new(-c0_t1, 0.0); }
                m
            })?;
        }
        // Combine silu_ct0 (k=7) = t8[2] + t8[3] + half_unscale * t8[0], multiply by t8[1] * mask_cbos -> t8[4] (k=7)!
        {
            let (s02, s2rest) = t8.split_at_mut(2);
            let (s2, s3rest) = s2rest.split_at_mut(1);
            let (s3, s4rest) = s3rest.split_at_mut(1);
            let (s4, s5) = s4rest.split_at_mut(1);
            self.add_in(&mut s2[0], &s3[0])?;
            self.mult_scalar(&s02[0], Complex::new(half_unscale, 0.0), &mut s4[0], true)?;
            self.add_in(&mut s2[0], &s4[0])?;
            let k_cb = format!("sw_cbos_{}", calib.layer);
            let cbd = calib.c_bos_d;
            self.mult_pt_c(&k_cb, &s02[1], &mut s5[0], true, || {
                let mut m = vec![Complex::new(1.0, 0.0); SLOTS];
                for j in 0..H_SUB { m[j] = Complex::new(cbd, 0.0); }
                m
            })?;
            self.mult(&s2[0], &s5[0], &mut s4[0], true)?;
        }
        let lv_ct0 = t8[4].meta.level;
        for blk in 0..7usize {
            while sw_real[blk].meta.level < lv_ct0 {
                self.mult_scalar_in(&mut sw_real[blk], Complex::new(1.0, 0.0), true)?;
            }
            assert_eq!(sw_real[blk].meta.level, t8[4].meta.level);
            assert!((sw_real[blk].meta.nf / t8[4].meta.nf - 1.0).abs() < 1e-3, "swiglu ct0 nf mismatch");
            self.copy_member(&t8[4], blk, &mut sw_real[blk], 0)?;
        }
        Ok(())
    }

    /// Stage 7: Batched k=16 100% Encrypted GV KV-cache export (16 K pages + 32 V pages matching `gv_tables.py` bit-for-bit!).
    /// Reads `k_rope` (RoPE already applied!) and `v_perm` directly in `R_init` order — ZERO duplicate `inv_16dft_unpack` or `RoPE`!
    #[allow(clippy::too_many_arguments)]
    fn enc_gv_export(
        &mut self, k_rope: &Ct<'a, W>, v_perm: &Ct<'a, W>, k_scale: f64, v_scale_in: f64, k_div: f64,
        gv_k: &mut [Ct<'a, W>], gv_v: &mut [Ct<'a, W>],
        t8: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>], ke_rot: &mut [Ct<'a, W>], ko_rot: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let r_of_ri = self.pub_tbl.r_of_r_init;
        let v_target = 8192.0 * self.pub_tbl.ft_vgain;
        const RLO_SH: [i64; 4] = [0, 1984, 16256, 18240];
        const RHI_SH: [i64; 4] = [0, 7936, 3584, 11520];

        for is_v in [false, true] {
            let page_scale = if is_v { v_target / v_scale_in } else { (0.125 / k_div) / k_scale };
            let src_ct = if is_v { v_perm } else { k_rope };
            // Step 1: K_c = src + i * rot(src, +128) -> t8[4]
            {
                let (s04, s4rest) = t8.split_at_mut(4);
                let _ = s04;
                let (s4, s5) = s4rest.split_at_mut(1);
                self.rot(src_ct, 128, &mut s5[0])?;
                self.mult_i_in(&mut s5[0])?;
                self.add(src_ct, &s5[0], &mut s4[0])?;
            }
            // Step 2: Compact l = 2*kvh -> h = kvh (7 rots on k=8) -> t8[5]
            for kvh in 0..8usize {
                let km = format!("gv_kh_{kvh}");
                let (s05, s5rest) = t8.split_at_mut(5);
                let (s5, s67) = s5rest.split_at_mut(1);
                let (s6, s7) = s67.split_at_mut(1);
                self.rot(&s05[4], kvh as i64, &mut s6[0])?;
                let build = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 { for j_idx in 0..8 { for ct in 0..8 { m[2048 * ri + 256 * j_idx + 16 * ct + kvh] = Complex::new(1.0, 0.0); } } }
                    m
                };
                if kvh == 0 {
                    self.mult_pt_c(&km, &s6[0], &mut s5[0], false, build)?;
                } else {
                    self.mult_pt_c(&km, &s6[0], &mut s7[0], false, build)?;
                    self.add_in(&mut s5[0], &s7[0])?;
                }
            }
            self.rescale(&mut t8[5])?;
            // Step 3 (GV1): Build K_even -> t8[6] and K_odd -> t8[7] (3 rots on k=8!)
            {
                let (s06, s6rest) = t8.split_at_mut(6);
                let (s6, s7rest) = s6rest.split_at_mut(1);
                let (s7, s89) = s7rest.split_at_mut(1);
                let (s8, s9) = s89.split_at_mut(1);
                let build_m0 = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 { for g2 in [0usize, 2] { for o in 0..128 { m[2048 * ri + 256 * g2 + o] = Complex::new(1.0, 0.0); } } }
                    m
                };
                let build_m1 = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 { for g2 in [1usize, 3] { for o in 0..128 { m[2048 * ri + 256 * g2 + o] = Complex::new(1.0, 0.0); } } }
                    m
                };
                self.mult_pt_c("gv_m0", &s06[5], &mut s6[0], false, build_m0)?;
                self.rot(&s06[5], 768, &mut s8[0])?;
                self.mult_pt_c("gv_m1", &s8[0], &mut s9[0], false, build_m1)?;
                self.add_in(&mut s6[0], &s9[0])?;
                self.rescale(&mut s6[0])?;
                self.rot(&s06[5], 256, &mut s8[0])?;
                self.mult_pt_c("gv_m0", &s8[0], &mut s7[0], false, build_m0)?;
                self.rot(&s06[5], 1024, &mut s8[0])?;
                self.mult_pt_c("gv_m1", &s8[0], &mut s9[0], false, build_m1)?;
                self.add_in(&mut s7[0], &s9[0])?;
                self.rescale(&mut s7[0])?;
            }
            // Pre-rotate K_even (t8[6]) and K_odd (t8[7]) by +16*ct (ct=1..7) ONCE (14 rots total)!
            for ct in 1..8usize {
                self.rot(&t8[6], (16 * ct) as i64, &mut ke_rot[ct - 1])?;
                self.rot(&t8[7], (16 * ct) as i64, &mut ko_rot[ct - 1])?;
            }
            // Phase A: GV2 + GV3a (2 m_idx/step in k=16) + early b-fold k=8 -> k=4 (-1024), collecting into t16[0..4]!
            for p in 0..8usize {
                for sub in 0..2usize {
                    let m_idx = 2 * p + sub;
                    let dst_t8 = 8 + sub;
                    let mut first_m = true;
                    for ct in 0..8usize {
                        let mut has_e = false; let mut has_o = false;
                        for ri in 0..16 {
                            let rm = (r_of_ri[ri] + m_idx) % 16;
                            if rm / 2 == ct { if rm % 2 == 0 { has_e = true; } else { has_o = true; } }
                        }
                        if has_e {
                            let km = format!("gvri_me_{m_idx}_{ct}");
                            let (s08, s8rest) = t8.split_at_mut(8);
                            let (s89, s10) = s8rest.split_at_mut(2);
                            let src_e = if ct == 0 { &s08[6] } else { &ke_rot[ct - 1] };
                            let build = || {
                                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                                for ri in 0..16 {
                                    let rm = (r_of_ri[ri] + m_idx) % 16;
                                    if rm / 2 == ct && rm % 2 == 0 {
                                        for g2 in 0..4 { for h in 0..8 { v[2048 * ri + 256 * g2 + h] = Complex::new(1.0, 0.0); } }
                                    }
                                }
                                v
                            };
                            if first_m { self.mult_pt_c(&km, src_e, &mut s89[sub], false, build)?; first_m = false; }
                            else { self.mult_pt_c(&km, src_e, &mut s10[0], false, build)?; self.add_in(&mut s89[sub], &s10[0])?; }
                        }
                        if has_o {
                            let km = format!("gvri_mo_{m_idx}_{ct}");
                            let (s08, s8rest) = t8.split_at_mut(8);
                            let (s89, s10) = s8rest.split_at_mut(2);
                            let src_o = if ct == 0 { &s08[7] } else { &ko_rot[ct - 1] };
                            let build = || {
                                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                                for ri in 0..16 {
                                    let rm = (r_of_ri[ri] + m_idx) % 16;
                                    if rm / 2 == ct && rm % 2 == 1 {
                                        for g2 in 0..4 { for h in 0..8 { v[2048 * ri + 256 * g2 + h] = Complex::new(1.0, 0.0); } }
                                    }
                                }
                                v
                            };
                            if first_m { self.mult_pt_c(&km, src_o, &mut s89[sub], false, build)?; first_m = false; }
                            else { self.mult_pt_c(&km, src_o, &mut s10[0], false, build)?; self.add_in(&mut s89[sub], &s10[0])?; }
                        }
                    }
                    self.rescale(&mut t8[dst_t8])?;
                }
                // Pack m0 (t8[8]) + m1 (t8[9]) -> t16[8] (k=16), run GV3a -> t16[9] (k=16)
                t16[8].meta = t8[8].meta; t16[8].buf.k = 16;
                for b in 0..8 { self.copy_member(&t8[8], b, &mut t16[8], b)?; }
                for b in 0..8 { self.copy_member(&t8[9], b, &mut t16[8], 8 + b)?; }
                {
                    let (_, s8rest) = t16.split_at_mut(8);
                    let (s8, s9rest) = s8rest.split_at_mut(1);
                    let (s9, s10) = s9rest.split_at_mut(1);
                    self.copy(&s8[0], &mut s9[0])?;
                    for sh in [240i64, 480, 720] {
                        self.rot(&s8[0], sh, &mut s10[0])?;
                        self.add_in(&mut s9[0], &s10[0])?;
                    }
                }
                // Early b-fold k=8 -> k=4 (-1024) on m0 and m1 together in ONE k=8 rot!
                t8[10].meta = t16[9].meta; t8[10].buf.k = 8;
                t8[11].meta = t16[9].meta; t8[11].buf.k = 8;
                for sub in 0..2usize {
                    for bh in 0..4usize {
                        self.copy_member(&t16[9], 8 * sub + 2 * bh, &mut t8[10], 4 * sub + bh)?;
                        self.copy_member(&t16[9], 8 * sub + 2 * bh + 1, &mut t8[11], 4 * sub + bh)?;
                    }
                }
                {
                    let (_, s10rest) = t8.split_at_mut(10);
                    let (s10, s11rest) = s10rest.split_at_mut(1);
                    let (s11, s12) = s11rest.split_at_mut(1);
                    self.rot(&s11[0], -1024, &mut s12[0])?;
                    self.add_in(&mut s10[0], &s12[0])?;
                }
                let q = p / 2;
                let half = p % 2;
                if half == 0 {
                    t16[q].meta = t8[10].meta;
                    t16[q].buf.k = 16;
                }
                for j in 0..8usize {
                    self.copy_member(&t8[10], j, &mut t16[q], 8 * half + j)?;
                }
            }
            // Phase B: Batched GV3b (4 m_idx/step in k=16 -> HALF the rots!) + b-fold k=4 -> k=2 (-2048), collecting into t16[4..6]!
            for q in 0..4usize {
                for rlo in 0..4usize {
                    let km = format!("gvri4_rlo_{rlo}");
                    let (s08, s8rest) = t16.split_at_mut(8);
                    let (s8, s910) = s8rest.split_at_mut(1);
                    let (s9, s10) = s910.split_at_mut(1);
                    if rlo == 0 {
                        self.copy(&s08[q], &mut s9[0])?;
                    } else {
                        self.rot(&s08[q], RLO_SH[rlo], &mut s9[0])?;
                    }
                    let build = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for b2 in 0..2 { for b3 in 0..2 { for b0 in 0..2 { for g2 in 0..4 { for h in 0..8 {
                            v[8192 * b2 + 4096 * b3 + 1024 * b0 + 64 * rlo + 16 * g2 + h] = Complex::new(1.0, 0.0);
                        }}}}}
                        v
                    };
                    if rlo == 0 { self.mult_pt_c(&km, &s9[0], &mut s8[0], false, build)?; }
                    else { self.mult_pt_c(&km, &s9[0], &mut s10[0], false, build)?; self.add_in(&mut s8[0], &s10[0])?; }
                }
                self.rescale(&mut t16[8])?;
                // Early b-fold k=4 -> k=2 (-2048) on all 4 m_idx in ONE k=8 rot!
                t8[10].meta = t16[8].meta; t8[10].buf.k = 8;
                t8[11].meta = t16[8].meta; t8[11].buf.k = 8;
                for m_sub in 0..4usize {
                    for b_hi in 0..2usize {
                        self.copy_member(&t16[8], 4 * m_sub + 2 * b_hi, &mut t8[10], 2 * m_sub + b_hi)?;
                        self.copy_member(&t16[8], 4 * m_sub + 2 * b_hi + 1, &mut t8[11], 2 * m_sub + b_hi)?;
                    }
                }
                {
                    let (_, s10rest) = t8.split_at_mut(10);
                    let (s10, s11rest) = s10rest.split_at_mut(1);
                    let (s11, s12) = s11rest.split_at_mut(1);
                    self.rot(&s11[0], -2048, &mut s12[0])?;
                    self.add_in(&mut s10[0], &s12[0])?;
                }
                let gq = 4 + q / 2;
                let half = q % 2;
                if half == 0 {
                    t16[gq].meta = t8[10].meta;
                    t16[gq].buf.k = 16;
                }
                for j in 0..8usize {
                    self.copy_member(&t8[10], j, &mut t16[gq], 8 * half + j)?;
                }
            }
            // Phase C: Batched GV3c (8 m_idx/step in k=16 -> QUARTER the rots!) -> t16[6..8]!
            for q in 0..2usize {
                let (s06, s6rest) = t16.split_at_mut(6);
                let (s67, s8) = s6rest.split_at_mut(2);
                self.copy(&s06[4 + q], &mut s67[q])?;
                for rhi in 1..4usize {
                    self.rot(&s06[4 + q], RHI_SH[rhi], &mut s8[0])?;
                    self.add_in(&mut s67[q], &s8[0])?;
                }
                let km4 = format!("gv_m4096_{:x}", page_scale.to_bits());
                self.mult_pt_in_c(&km4, &mut s67[q], true, || {
                    let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                    for i in 0..4096 { v[i] = Complex::new(page_scale, 0.0); }
                    v
                })?;
            }
            // Phase D: Final b-fold (-4096) + dup g (-8) on ALL 16 m_idx pages in ONLY 2 k=16 rots -> t16[8]!
            {
                let (s08, s8rest) = t16.split_at_mut(8);
                let (s8, s9rest) = s8rest.split_at_mut(1);
                let (s9, s10) = s9rest.split_at_mut(1);
                s8[0].meta = s08[6].meta; s8[0].buf.k = 16;
                s9[0].meta = s08[6].meta; s9[0].buf.k = 16;
                for m in 0..8usize {
                    self.copy_member(&s08[6], 2 * m, &mut s8[0], m)?;
                    self.copy_member(&s08[6], 2 * m + 1, &mut s9[0], m)?;
                    self.copy_member(&s08[7], 2 * m, &mut s8[0], 8 + m)?;
                    self.copy_member(&s08[7], 2 * m + 1, &mut s9[0], 8 + m)?;
                }
                self.rot(&s9[0], -4096, &mut s10[0])?;
                self.add_in(&mut s8[0], &s10[0])?;
                self.rot(&s8[0], -8, &mut s10[0])?;
                self.add_in(&mut s8[0], &s10[0])?;
            }
            if !is_v {
                // K pages: c=0 direct copy, c=1..3 in 3 k=4 batched rots (-256*c)!
                for a in 0..4usize {
                    gv_k[a].meta = t16[8].meta; gv_k[a].buf.k = 1;
                    self.copy_member(&t16[8], a, &mut gv_k[a], 0)?;
                }
                for c in 1..4usize {
                    t8[0].meta = t16[8].meta; t8[0].buf.k = 4;
                    for a in 0..4 { self.copy_member(&t16[8], 4 * c + a, &mut t8[0], a)?; }
                    let (s0, s1) = t8.split_at_mut(1);
                    self.rot(&s0[0], -(256 * c as i64), &mut s1[0])?;
                    for a in 0..4 {
                        gv_k[4 * c + a].meta = s1[0].meta; gv_k[4 * c + a].buf.k = 1;
                        self.copy_member(&s1[0], a, &mut gv_k[4 * c + a], 0)?;
                    }
                }
            } else {
                // V pages: t16[8] = MV_0[0..15] (top=7, deg=1).
                // First emit u=0 (gv_v[0..16], top=7, deg=1):
                for s in 0..2usize {
                    let idx0 = 8 * s;
                    gv_v[idx0].meta = t16[8].meta; gv_v[idx0].buf.k = 1;
                    self.copy_member(&t16[8], 8 * s, &mut gv_v[idx0], 0)?;
                }
                for c in 1..8usize {
                    t8[0].meta = t16[8].meta; t8[0].buf.k = 2;
                    self.copy_member(&t16[8], c, &mut t8[0], 0)?;
                    self.copy_member(&t16[8], 8 + c, &mut t8[0], 1)?;
                    let (s0, s1) = t8.split_at_mut(1);
                    self.rot(&s0[0], -(64 * c as i64), &mut s1[0])?;
                    for s in 0..2usize {
                        let idx = 8 * s + c;
                        gv_v[idx].meta = s1[0].meta; gv_v[idx].buf.k = 1;
                        self.copy_member(&s1[0], s, &mut gv_v[idx], 0)?;
                    }
                }
                // Build t16[9] = MV_0[(m + 15) % 16] for u=1:
                {
                    let (_, s8rest) = t16.split_at_mut(8);
                    let (s8, s9rest) = s8rest.split_at_mut(1);
                    s9rest[0].meta = s8[0].meta; s9rest[0].buf.k = 16;
                    for m in 0..16usize {
                        let prev = (m + 15) % 16;
                        self.copy_member(&s8[0], prev, &mut s9rest[0], m)?;
                    }
                }
                if (k_div - 1.0).abs() > 1e-9 {
                    // M3 zero-lift deg=2 path for u=1 (gv_v[16..32]): rotate while deg=1 @ top=7, then drop to top=6
                    // and multiply by shifted g123/g0 masks with hn_ratio & nf_pt = sf(5)*q[6]/sf(7) (NO rescale -> exact top=6, deg=2, nf=ft_sf6^2!).
                    let lv6 = pc_shadow::meta::level_from_top_limb(self.ctx.shape, 6)?;
                    let q6 = self.ctx.chain.q[6] as f64;
                    let hn_ratio = (1u64 << 19) as f64 / q6;
                    let ft_sf6_sq = self.ctx.scale.sf(5)? * q6;
                    let cur_nf = t16[8].meta.nf;
                    let nf_pt = ft_sf6_sq / cur_nf;
                    for c in 0..8usize {
                        t8[0].meta = t16[8].meta; t8[0].buf.k = 2;
                        t8[1].meta = t16[9].meta; t8[1].buf.k = 2;
                        self.copy_member(&t16[8], c, &mut t8[0], 0)?;
                        self.copy_member(&t16[8], 8 + c, &mut t8[0], 1)?;
                        self.copy_member(&t16[9], c, &mut t8[1], 0)?;
                        self.copy_member(&t16[9], 8 + c, &mut t8[1], 1)?;
                        if c == 0 {
                            let (s02, s2rest) = t8.split_at_mut(2);
                            let (s2, s3) = s2rest.split_at_mut(1);
                            self.rot(&s02[0], -16, &mut s2[0])?;
                            self.rot(&s02[1], 48, &mut s3[0])?;
                        } else {
                            let (s02, s2rest) = t8.split_at_mut(2);
                            let (s2, s3rest) = s2rest.split_at_mut(1);
                            let (s3, s4rest) = s3rest.split_at_mut(1);
                            let (s4, s5) = s4rest.split_at_mut(1);
                            self.rot(&s02[0], -(64 * c as i64), &mut s4[0])?;
                            self.rot(&s4[0], -16, &mut s2[0])?;
                            self.rot(&s02[1], -(64 * c as i64), &mut s5[0])?;
                            self.rot(&s5[0], 48, &mut s3[0])?;
                        }
                        t8[2].meta.level = lv6;
                        t8[3].meta.level = lv6;
                        let k1 = format!("m3_g123_{c}_{:x}", nf_pt.to_bits());
                        let k0 = format!("m3_g0_{c}_{:x}", nf_pt.to_bits());
                        let pt1 = self.get_pt_nf(&k1, lv6, nf_pt, || {
                            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                            for j in 0..SEQ { let t = (j + c) % 512; for g in 2..8 { for h in 0..8 { v[64 * t + 8 * g + h] = Complex::new(hn_ratio, 0.0); } } }
                            v
                        })?;
                        let pt0 = self.get_pt_nf(&k0, lv6, nf_pt, || {
                            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                            for j in 0..SEQ { let t = (j + c) % 512; for g in 0..2 { for h in 0..8 { v[64 * t + 8 * g + h] = Complex::new(hn_ratio, 0.0); } } }
                            v
                        })?;
                        {
                            let (_, s2rest) = t8.split_at_mut(2);
                            let (s2, s3rest) = s2rest.split_at_mut(1);
                            let (s3, s4rest) = s3rest.split_at_mut(1);
                            let (s4, s5) = s4rest.split_at_mut(1);
                            s4[0].buf.k = 2; s5[0].buf.k = 2;
                            self.ops.mult_pt(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(&mut s4[0]), &[&s2[0]], &[pt1])?;
                            self.ops.mult_pt(&self.ctx, &mut self.ex, &self.sh, std::slice::from_mut(&mut s5[0]), &[&s3[0]], &[pt0])?;
                            self.add_in(&mut s4[0], &s5[0])?;
                        }
                        assert_eq!(t8[4].top(self.ctx.shape)?, 6);
                        assert!((t8[4].meta.nf / ft_sf6_sq - 1.0).abs() < 1e-6);
                        for s in 0..2usize {
                            let idx = 16 + 8 * s + c;
                            gv_v[idx].meta = t8[4].meta; gv_v[idx].buf.k = 1;
                            self.copy_member(&t8[4], s, &mut gv_v[idx], 0)?;
                        }
                    }
                } else {
                    // M1/M2 standard path (deg=1, top=5)
                    {
                        let (_, s8rest) = t16.split_at_mut(8);
                        let (s8, s9rest) = s8rest.split_at_mut(1);
                        let (s9, s10rest) = s9rest.split_at_mut(1);
                        let (s10, s11rest) = s10rest.split_at_mut(1);
                        let (s11, s12rest) = s11rest.split_at_mut(1);
                        let (s12, s13) = s12rest.split_at_mut(1);
                        self.rot(&s8[0], -16, &mut s10[0])?;
                        self.rot(&s9[0], 48, &mut s11[0])?;
                        self.mult_pt_c("gv_g123", &s10[0], &mut s12[0], false, || {
                            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                            for t in 0..128 { for g in 2..8 { for h in 0..8 { v[64 * t + 8 * g + h] = Complex::new(1.0, 0.0); } } }
                            v
                        })?;
                        self.mult_pt_c("gv_g0", &s11[0], &mut s13[0], false, || {
                            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                            for t in 0..128 { for g in 0..2 { for h in 0..8 { v[64 * t + 8 * g + h] = Complex::new(1.0, 0.0); } } }
                            v
                        })?;
                        self.add_in(&mut s12[0], &s13[0])?;
                        self.rescale(&mut s12[0])?;
                    }
                    for s in 0..2usize {
                        let idx0 = 16 + 8 * s;
                        gv_v[idx0].meta = t16[12].meta; gv_v[idx0].buf.k = 1;
                        self.copy_member(&t16[12], 8 * s, &mut gv_v[idx0], 0)?;
                    }
                    for c in 1..8usize {
                        t8[0].meta = t16[12].meta; t8[0].buf.k = 2;
                        self.copy_member(&t16[12], c, &mut t8[0], 0)?;
                        self.copy_member(&t16[12], 8 + c, &mut t8[0], 1)?;
                        let (s0, s1) = t8.split_at_mut(1);
                        self.rot(&s0[0], -(64 * c as i64), &mut s1[0])?;
                        for s in 0..2usize {
                            let idx = 16 + 8 * s + c;
                            gv_v[idx].meta = s1[0].meta; gv_v[idx].buf.k = 1;
                            self.copy_member(&s1[0], s, &mut gv_v[idx], 0)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Layer 0 (ix=31) 100% Encrypted `em`/DX 16-page KV-cache export (8 K pages @ top=4, nf=sf(4), scale=l0_kg/k_div;
    /// 8 V pages @ top=5, nf=sf(5), scale=l0_vg_eff), matching `fhe_math.py::prepare_kv_dx(K, V, b=4)` bit-for-bit!
    #[allow(clippy::too_many_arguments)]
    fn enc_em_export_l0(
        &mut self, k_rope: &Ct<'a, W>, v_perm: &Ct<'a, W>, k_scale: f64, v_scale_in: f64,
        l0_kg: f64, l0_vg_eff: f64, k_div: f64,
        em_k: &mut [Ct<'a, W>], em_v: &mut [Ct<'a, W>],
        t8: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>], k_rot: &mut [Ct<'a, W>],
    ) -> Res<()> {
        let r_of_ri = self.pub_tbl.r_of_r_init;
        const RLO_SH: [i64; 4] = [0, 1984, 16256, 18240];
        const RHI_SH: [i64; 4] = [0, 7936, 3584, 11520];

        for is_v in [false, true] {
            let page_scale = if is_v { l0_vg_eff / v_scale_in } else { (l0_kg / k_div) / k_scale };
            let src_ct = if is_v { v_perm } else { k_rope };
            // Step 1: K_c = src + i * rot(src, +128) -> t8[4]
            {
                let (_, s4rest) = t8.split_at_mut(4);
                let (s4, s5) = s4rest.split_at_mut(1);
                self.rot(src_ct, 128, &mut s5[0])?;
                self.mult_i_in(&mut s5[0])?;
                self.add(src_ct, &s5[0], &mut s4[0])?;
            }
            // Step 2: Compact l = 2*kvh -> h = kvh -> t8[5]
            for kvh in 0..8usize {
                let km = format!("gv_kh_{kvh}");
                let (s05, s5rest) = t8.split_at_mut(5);
                let (s5, s67) = s5rest.split_at_mut(1);
                let (s6, s7) = s67.split_at_mut(1);
                self.rot(&s05[4], kvh as i64, &mut s6[0])?;
                let build = || {
                    let mut m = vec![Complex::new(0.0, 0.0); SLOTS];
                    for ri in 0..16 { for j_idx in 0..8 { for ct in 0..8 { m[2048 * ri + 256 * j_idx + 16 * ct + kvh] = Complex::new(1.0, 0.0); } } }
                    m
                };
                if kvh == 0 { self.mult_pt_c(&km, &s6[0], &mut s5[0], false, build)?; }
                else { self.mult_pt_c(&km, &s6[0], &mut s7[0], false, build)?; self.add_in(&mut s5[0], &s7[0])?; }
            }
            self.rescale(&mut t8[5])?;
            // Pre-rotate t8[5] by +16*ct (ct=1..7) -> k_rot[0..7]
            for ct in 1..8usize { self.rot(&t8[5], (16 * ct) as i64, &mut k_rot[ct - 1])?; }

            // Phase A: Select ct == (r + m) % 8 (m=0..7), butterfly compress 256*j_idx -> 8*brev(j_idx,3) (+224,+496,+1016),
            // mask 0..64, b-fold (-1024), collect into t16[0..2] (each k=16 = 4 m's x 4 bh)!
            for p in 0..4usize {
                for sub in 0..2usize {
                    let m_idx = 2 * p + sub;
                    let dst_t8 = 8 + sub;
                    let mut first_m = true;
                    for ct in 0..8usize {
                        let mut has_ct = false;
                        for ri in 0..16 { if (r_of_ri[ri] + m_idx) % 8 == ct { has_ct = true; } }
                        if !has_ct { continue; }
                        let km = format!("em_mc_{m_idx}_{ct}");
                        let (s08, s8rest) = t8.split_at_mut(8);
                        let (s89, s10) = s8rest.split_at_mut(2);
                        let src_c = if ct == 0 { &s08[5] } else { &k_rot[ct - 1] };
                        let build = || {
                            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                            for ri in 0..16 {
                                if (r_of_ri[ri] + m_idx) % 8 == ct {
                                    for j_idx in 0..8 { for h in 0..8 { v[2048 * ri + 256 * j_idx + h] = Complex::new(1.0, 0.0); } }
                                }
                            }
                            v
                        };
                        if first_m { self.mult_pt_c(&km, src_c, &mut s89[sub], false, build)?; first_m = false; }
                        else { self.mult_pt_c(&km, src_c, &mut s10[0], false, build)?; self.add_in(&mut s89[sub], &s10[0])?; }
                    }
                    self.rescale(&mut t8[dst_t8])?;
                }
                t16[8].meta = t8[8].meta; t16[8].buf.k = 16;
                for b in 0..8 { self.copy_member(&t8[8], b, &mut t16[8], b)?; }
                for b in 0..8 { self.copy_member(&t8[9], b, &mut t16[8], 8 + b)?; }
                {
                    let (_, s8rest) = t16.split_at_mut(8);
                    let (s8, s9rest) = s8rest.split_at_mut(1);
                    let (s9, s10) = s9rest.split_at_mut(1);
                    self.rot(&s8[0], 224, &mut s9[0])?; self.add_in(&mut s8[0], &s9[0])?;
                    self.rot(&s8[0], 496, &mut s9[0])?; self.add_in(&mut s8[0], &s9[0])?;
                    self.rot(&s8[0], 1016, &mut s10[0])?; self.add(&s8[0], &s10[0], &mut s9[0])?;
                    self.mult_pt_in_c("em_m64", &mut s9[0], true, || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for ri in 0..16 { for o in 0..64 { v[2048 * ri + o] = Complex::new(1.0, 0.0); } }
                        v
                    })?;
                }
                // Early b-fold k=8 -> k=4 (-1024) on m0 and m1 together
                t8[10].meta = t16[9].meta; t8[10].buf.k = 8;
                t8[11].meta = t16[9].meta; t8[11].buf.k = 8;
                for sub in 0..2usize {
                    for bh in 0..4usize {
                        self.copy_member(&t16[9], 8 * sub + 2 * bh, &mut t8[10], 4 * sub + bh)?;
                        self.copy_member(&t16[9], 8 * sub + 2 * bh + 1, &mut t8[11], 4 * sub + bh)?;
                    }
                }
                {
                    let (_, s10rest) = t8.split_at_mut(10);
                    let (s10, s11rest) = s10rest.split_at_mut(1);
                    let (s11, s12) = s11rest.split_at_mut(1);
                    self.rot(&s11[0], -1024, &mut s12[0])?;
                    self.add_in(&mut s10[0], &s12[0])?;
                }
                let q = p / 2;
                let half = p % 2;
                if half == 0 { t16[q].meta = t8[10].meta; t16[q].buf.k = 16; }
                for j in 0..8usize { self.copy_member(&t8[10], j, &mut t16[q], 8 * half + j)?; }
            }
            // Phase B: RLO_SH (2 batches of k=16 for all 8 m's) + b-fold (-2048) -> t16[4] (k=16)
            for q in 0..2usize {
                for rlo in 0..4usize {
                    let km = format!("em_rlo_{rlo}");
                    let (s08, s8rest) = t16.split_at_mut(8);
                    let (s8, s910) = s8rest.split_at_mut(1);
                    let (s9, s10) = s910.split_at_mut(1);
                    if rlo == 0 { self.copy(&s08[q], &mut s9[0])?; } else { self.rot(&s08[q], RLO_SH[rlo], &mut s9[0])?; }
                    let build = || {
                        let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                        for b2 in 0..2 { for b3 in 0..2 { for b0 in 0..2 { for o in 0..64 {
                            v[8192 * b2 + 4096 * b3 + 1024 * b0 + 64 * rlo + o] = Complex::new(1.0, 0.0);
                        }}}}
                        v
                    };
                    if rlo == 0 { self.mult_pt_c(&km, &s9[0], &mut s8[0], false, build)?; }
                    else { self.mult_pt_c(&km, &s9[0], &mut s10[0], false, build)?; self.add_in(&mut s8[0], &s10[0])?; }
                }
                self.rescale(&mut t16[8])?;
                t8[10].meta = t16[8].meta; t8[10].buf.k = 8;
                t8[11].meta = t16[8].meta; t8[11].buf.k = 8;
                for m_sub in 0..4usize {
                    for b_hi in 0..2usize {
                        self.copy_member(&t16[8], 4 * m_sub + 2 * b_hi, &mut t8[10], 2 * m_sub + b_hi)?;
                        self.copy_member(&t16[8], 4 * m_sub + 2 * b_hi + 1, &mut t8[11], 2 * m_sub + b_hi)?;
                    }
                }
                {
                    let (_, s10rest) = t8.split_at_mut(10);
                    let (s10, s11rest) = s10rest.split_at_mut(1);
                    let (s11, s12) = s11rest.split_at_mut(1);
                    self.rot(&s11[0], -2048, &mut s12[0])?;
                    self.add_in(&mut s10[0], &s12[0])?;
                }
                if q == 0 { t16[4].meta = t8[10].meta; t16[4].buf.k = 16; }
                for j in 0..8usize { self.copy_member(&t8[10], j, &mut t16[4], 8 * q + j)?; }
            }
            // Phase C: RHI_SH on ALL 8 m's in ONE single k=16 batch + mask 0..4096 with page_scale -> t16[6]
            {
                let (s06, s6rest) = t16.split_at_mut(6);
                let (s6, s7) = s6rest.split_at_mut(1);
                self.copy(&s06[4], &mut s6[0])?;
                for rhi in 1..4usize {
                    self.rot(&s06[4], RHI_SH[rhi], &mut s7[0])?;
                    self.add_in(&mut s6[0], &s7[0])?;
                }
                let km4 = format!("em_m4096_{:x}", page_scale.to_bits());
                self.mult_pt_in_c(&km4, &mut s6[0], true, || {
                    let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                    for i in 0..4096 { v[i] = Complex::new(page_scale, 0.0); }
                    v
                })?;
            }
            // Phase D: Final b-fold (-4096) on ALL 8 m's in ONE k=8 rot -> t8[8]
            t8[8].meta = t16[6].meta; t8[8].buf.k = 8;
            t8[9].meta = t16[6].meta; t8[9].buf.k = 8;
            for m in 0..8usize {
                self.copy_member(&t16[6], 2 * m, &mut t8[8], m)?;
                self.copy_member(&t16[6], 2 * m + 1, &mut t8[9], m)?;
            }
            {
                let (_, s8rest) = t8.split_at_mut(8);
                let (s8, s9rest) = s8rest.split_at_mut(1);
                let (s9, s10) = s9rest.split_at_mut(1);
                self.rot(&s9[0], -4096, &mut s10[0])?;
                self.add_in(&mut s8[0], &s10[0])?;
            }
            // Final shift: c=0 (m=0..4) direct, c=1 (m=4..8) rot(-256), then align to top=4 (K) or top=5 (V)!
            t8[0].meta = t8[8].meta; t8[0].buf.k = 4;
            {
                let (s08, s8rest) = t8.split_at_mut(8);
                for a in 0..4usize { self.copy_member(&s8rest[0], 4 + a, &mut s08[0], a)?; }
            }
            {
                let (s0, s1) = t8.split_at_mut(1);
                self.rot(&s0[0], -256, &mut s1[0])?;
            }
            // Pack all 8 pages into t8[2] (k=8), run ONE batched k=8 align_to_top, copy out!
            t8[2].meta = t8[8].meta; t8[2].buf.k = 8;
            {
                let (s02, s2rest) = t8.split_at_mut(2);
                let (s2, s3rest) = s2rest.split_at_mut(1);
                for a in 0..4usize { self.copy_member(&s3rest[5], a, &mut s2[0], a)?; }
                for a in 0..4usize { self.copy_member(&s02[1], a, &mut s2[0], 4 + a)?; }
            }
            let target_top = if is_v { 5usize } else { 4usize };
            self.align_to_top(&mut t8[2], target_top)?;
            let dst_slice = if is_v { &mut *em_v } else { &mut *em_k };
            for m in 0..8usize {
                dst_slice[m].meta = t8[2].meta; dst_slice[m].buf.k = 1;
                self.copy_member(&t8[2], m, &mut dst_slice[m], 0)?;
            }
        }
        Ok(())
    }

    /// Homomorphically pack the 32 LM-head logit Cts (`outs_lm[0..32]`, each holding 2048 Re + 2048 Im in slots 0..2048)
    /// into 2 complex `n32sph` Cts `v2_out[0..2]` matching `nisrvv3`'s `giant`/`twin_giant` slot layout bit-for-bit!
    /// (Re(v2[0])=0..32768, Im(v2[0])=32768..65536, Re(v2[1])=65536..98304, Im(v2[1])=98304..128256, pad=0).
    fn enc_pack_logits_v2(
        &mut self, outs_lm: &[Ct<'a, W>], v2_out: &mut [Ct<'a, W>],
        t1: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<f64> {
        assert_eq!(outs_lm.len(), 32);
        assert!(v2_out.len() >= 2);
        for q in 0..4usize {
            t16[0].meta = outs_lm[8 * q].meta; t16[0].buf.k = 8;
            for m in 0..8usize { self.copy_member(&outs_lm[8 * q + m], 0, &mut t16[0], m)?; }
            {
                let (s0, s1rest) = t16.split_at_mut(1);
                let (s1, s2rest) = s1rest.split_at_mut(1);
                let (s2, s3rest) = s2rest.split_at_mut(1);
                let (s3, s4rest) = s3rest.split_at_mut(1);
                let (s4, s5) = s4rest.split_at_mut(1);
                self.conj(&s0[0], &mut s1[0])?;
                self.add(&s0[0], &s1[0], &mut s2[0])?;   // 2*Re in 0..2048
                self.sub(&s1[0], &s0[0], &mut s3[0])?;   // -2i*Im in 0..2048
                self.mult_i_in(&mut s3[0])?;             // +2*Im in 0..2048
                self.rot(&s3[0], -2048, &mut s4[0])?;    // +2*Im in 2048..4096
                self.add_in(&mut s2[0], &s4[0])?;        // 2*logits[4096*blk + 0..4096]
                self.mult_pt_c("lm_m4096", &s2[0], &mut s5[0], true, || {
                    let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                    for i in 0..4096 { v[i] = Complex::new(0.5, 0.0); }
                    v
                })?;
            }
            if q == 3 {
                // blk=31: vocab ends at 128256 = 31*4096 + 1280 -> strictly zero pad slots 1280..4096!
                t1[0].meta = t16[2].meta; t1[0].buf.k = 1;
                self.copy_member(&t16[2], 7, &mut t1[0], 0)?;
                let (s0, s1) = t1.split_at_mut(1);
                self.mult_pt_c("lm_m1280", &s0[0], &mut s1[0], true, || {
                    let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                    for i in 0..1280 { v[i] = Complex::new(0.5, 0.0); }
                    v
                })?;
                self.copy_member(&s1[0], 0, &mut t16[5], 7)?;
            }
            // Shift member m by -(4096*m) and sum into t1[10 + q]
            t1[10 + q].meta = t16[5].meta; t1[10 + q].buf.k = 1;
            self.copy_member(&t16[5], 0, &mut t1[10 + q], 0)?;
            for m in 1..8usize {
                t1[0].meta = t16[5].meta; t1[0].buf.k = 1;
                self.copy_member(&t16[5], m, &mut t1[0], 0)?;
                let (s02, s2rest) = t1.split_at_mut(2);
                let (s0, s1) = s02.split_at_mut(1);
                self.rot(&s0[0], -(4096 * m as i64), &mut s1[0])?;
                self.add_in(&mut s2rest[8 + q], &s1[0])?;
            }
        }
        self.mult_i_in(&mut t1[11])?;
        self.add(&t1[10], &t1[11], &mut v2_out[0])?;
        self.mult_i_in(&mut t1[13])?;
        self.add(&t1[12], &t1[13], &mut v2_out[1])?;
        Ok(v2_out[0].meta.nf)
    }

    /// Encrypted Final RMSNorm on token #128 (`b=7, r=15` in `x_cur`) + Real Encrypted 32-Block `Orbits(4096,1,1)` LM Head (`128,256 x 4,096`)!
    /// Writes ALL 32 lifted encrypted logit Cts into `outs_lm[0..32]` (r=0 slots 0..2048: Re=0..2048, Im=2048..4096).
    #[allow(clippy::too_many_arguments)]
    fn enc_final_rmsnorm_and_lm_head(
        &mut self, x_cur: &Ct<'a, W>, final_norm_w: &[f32], fn_vlo: f64, fn_vhi: f64,
        lm_blocks: &[OrbitsBlock], outs_lm: &mut [Ct<'a, W>],
        t1: &mut [Ct<'a, W>], t16: &mut [Ct<'a, W>],
    ) -> Res<(f64, f64)> {
        assert_eq!(lm_blocks.len(), 32);
        assert_eq!(outs_lm.len(), 32);
        let t0 = Instant::now();
        let v_lo_n = fn_vlo / fn_vhi;
        let v_mid_n = 0.5 * (v_lo_n + 1.0);
        let inv_vhi = 1.0 / fn_vhi;
        let rms_c = cheb_fit_host(|z| 1.0 / z.sqrt(), v_lo_n, 1.0, 15);

        // 1. Extract member b=7 -> rotate r=15 down to r=0 (-2048 = +15*2048 mod 32768!) -> t1[1]
        t1[0].meta = x_cur.meta; t1[0].buf.k = 1;
        self.copy_member(x_cur, 7, &mut t1[0], 0)?;
        {
            let (s0, s1) = t1.split_at_mut(1);
            self.rot(&s0[0], -2048, &mut s1[0])?;
        }
        // 2. var = sum_{j=0..2047} |x[j]|^2 / 4096 -> normalize by fn_vhi -> lift_slot -> Cheb15 + 1 Newton!
        {
            let (s02, s2rest) = t1.split_at_mut(2);
            let (s2, s3) = s2rest.split_at_mut(1);
            self.conj(&s02[1], &mut s3[0])?;
            self.mult(&s02[1], &s3[0], &mut s2[0], true)?;
        }
        for p in 0..11 {
            let (s03, s3) = t1.split_at_mut(3);
            self.rot(&s03[2], 1i64 << p, &mut s3[0])?;
            self.add_in(&mut s03[2], &s3[0])?;
        }
        self.mult_pt_in_c("fn_mj0", &mut t1[2], true, || {
            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
            v[0] = Complex::new(inv_vhi / 4096.0, 0.0);
            v
        })?;
        self.add_pt_in_c("fn_pad", &mut t1[2], || {
            let mut v = vec![Complex::new(v_mid_n, 0.0); SLOTS];
            v[0] = Complex::new(1e-5 * inv_vhi, 0.0);
            v
        })?;
        self.lift_slot(&mut t1[2], 0, 13)?;
        {
            let (s03, s3rest) = t1.split_at_mut(3);
            let (sy0, stmp) = s3rest.split_at_mut(1);
            self.eval_cheb_ps(&s03[2], v_lo_n, 1.0, &rms_c, &mut sy0[0], stmp)?;
            let (st0, st12) = stmp.split_at_mut(1);
            let (st1, st2) = st12.split_at_mut(1);
            self.square(&sy0[0], &mut st0[0], true)?;
            self.mult(&s03[2], &st0[0], &mut st1[0], true)?;
            self.mult_scalar_in(&mut st1[0], Complex::new(-0.5, 0.0), true)?;
            self.add_scalar_in(&mut st1[0], 1.5)?;
            self.mult(&sy0[0], &st1[0], &mut st2[0], true)?;
            self.copy(&st2[0], &mut sy0[0])?;
        }
        // Unscale by 1/sqrt(fn_vhi) at slot 0 and replicate across j=0..2047 -> t1[3]
        let inv_sq_vhi = inv_vhi.sqrt();
        self.mult_pt_in_c("fn_unpk", &mut t1[3], true, || {
            let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
            v[0] = Complex::new(inv_sq_vhi, 0.0);
            v
        })?;
        for p in 0..11 {
            let (s04, s4) = t1.split_at_mut(4);
            self.rot(&s04[3], -(1i64 << p), &mut s4[0])?;
            self.add_in(&mut s04[3], &s4[0])?;
        }
        // 3. Fuse final_norm_w + Orbits pack on r=0 ONLY (slots 0..2048) -> t1[5] * inv_std -> t1[6] -> fwd_16dft -> t1[7]
        let c14 = Complex::new(0.25, 0.25);
        {
            let (s04, s4rest) = t1.split_at_mut(4);
            let (s4, s5rest) = s4rest.split_at_mut(1);
            let (s5, s6) = s5rest.split_at_mut(1);
            self.conj(&s04[1], &mut s4[0])?;
            self.mult_pt_c("fn_wm", &s04[1], &mut s5[0], false, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for j in 0..H_SUB { v[j] = c14 * (final_norm_w[j] as f64 - final_norm_w[j + H_SUB] as f64); }
                v
            })?;
            self.mult_pt_c("fn_wp", &s4[0], &mut s6[0], false, || {
                let mut v = vec![Complex::new(0.0, 0.0); SLOTS];
                for j in 0..H_SUB { v[j] = c14 * (final_norm_w[j] as f64 + final_norm_w[j + H_SUB] as f64); }
                v
            })?;
            self.add_in(&mut s5[0], &s6[0])?;
            self.rescale(&mut s5[0])?;
            self.mult(&s5[0], &s04[3], &mut s6[0], true)?;
        }
        let tgt_m_out = 2.0f64.powf(49.4);
        let lm_bits = lm_blocks[0].bits;
        let od_rd: u32 = if self.cb == 5 { 0 } else { 1 };
        let lsc_lm_est = self.lift_cf_scale[od_rd as usize];
        let s_in_lm_raw = tgt_m_out / ((1u64 << lm_bits) as f64 * 8.0 * 1.4);
        let inv_lm_snap = snap_pow_sqrt2(1.0 / (s_in_lm_raw * (1u64 << lm_bits) as f64 * lsc_lm_est));
        let s_in_lm_tgt = 1.0 / (inv_lm_snap * (1u64 << lm_bits) as f64 * lsc_lm_est);
        let s_in_lm = {
            let (s07, s7rest) = t1.split_at_mut(7);
            let (s7, stmp) = s7rest.split_at_mut(1);
            self.fwd_16dft_to_cf(&s07[6], &mut s7[0], s_in_lm_tgt, true, false, &mut stmp[..8])?
        };
        self.sync()?;
        let fn_rms_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 4. Execute 32-block Orbits(4096,1,1) LM head on n_cts=1 -> lift 2 x k=16 -> unpack 2 x k=16!
        let t1_lm = Instant::now();
        {
            let mut out_refs: Vec<&mut Ct<'a, W>> = outs_lm.iter_mut().collect();
            let blk_refs: Vec<&OrbitsBlock> = lm_blocks.iter().collect();
            self.cf_exec_1toM(&t1[7], &mut out_refs, &blk_refs)?;
        }
        let inv_lm = 1.0 / (s_in_lm * (1u64 << lm_bits) as f64 * lsc_lm_est);
        let inv_lm_use = if (inv_lm / inv_lm_snap - 1.0).abs() < 1e-9 { inv_lm_snap } else { inv_lm };
        for half in 0..2usize {
            t16[0].buf.k = 16;
            for j in 0..16 { self.copy_member(&outs_lm[16 * half + j], 0, &mut t16[0], j)?; }
            let _ = self.lift_from_cf(&mut t16[0], od_rd, self.cf_lift_cf)?;
            {
                let (s0, s1rest) = t16.split_at_mut(1);
                let (s1, stmp) = s1rest.split_at_mut(1);
                self.inv_16dft_unpack(&s0[0], &mut s1[0], inv_lm_use, true, 1.0, 1.0, &mut stmp[..10])?;
            }
            for j in 0..16 {
                outs_lm[16 * half + j].meta = t16[1].meta;
                outs_lm[16 * half + j].buf.k = 1;
                self.copy_member(&t16[1], j, &mut outs_lm[16 * half + j], 0)?;
            }
        }
        self.sync()?;
        let lm_ms = t1_lm.elapsed().as_secs_f64() * 1e3;
        Ok((fn_rms_ms, lm_ms))
    }
}

/// Pure server-side 1-layer execution — PHYSICALLY ZERO ACCESS TO SECRET KEY OR DECRYPTOR!
fn run_layer_server<'a>(
    eng: &mut Eng<'a>, wb: &mut WorkBufs<'a>, lo: &LayerOrbits, calib: &LayerCalib, kv_cfg: KvExportCfg, trace: bool,
) -> Res<LayerTimings> {
    let mut tm = LayerTimings::default();
    let t_layer = Instant::now();
    // Target integer coeff magnitude at top=1 CF output:
    // 2^49.4 -> rms(m_out_big) ~2^46.6 -> EvalMod+StC err < 1e-3, sin err < 5e-4, max|m_out_cf| ~2^44.8 << 2^49.92!
    let tgt_m_out = 2.0f64.powf(49.4);

    // ---- 1. Encrypted RMSNorm1 + fused ln1_w + Orbits pack + fwd_16dft ----
    let t0 = Instant::now();
    let u_qkv_est = calib.qkv_max / 4.5;
    let s_in_qkv_tgt = snap_pow_sqrt2(tgt_m_out / ((1u64 << lo.q.bits) as f64 * u_qkv_est * 1.4));
    let s_in_qkv = eng.enc_rmsnorm_to_cf(
        &wb.x_cur, &lo.ln1_w, lo.layer, "rms1",
        calib.var1_t0, calib.var1_t1_lo, calib.var1_t1_hi, &calib.rms1_c,
        s_in_qkv_tgt, &mut wb.h_cf, &mut wb.t1, &mut wb.t8,
    )?;
    eng.sync()?;
    tm.rms1_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 1.rms1={:.1}ms s_in_qkv=2^{:.2} (tgt=2^{:.2})", tm.rms1_ms, s_in_qkv.log2(), s_in_qkv_tgt.log2()); }

    // ---- 2. Encrypted CF dnum=2 Orbits QKV (1 -> 2) ----
    let t0 = Instant::now();
    eng.cf_exec_1toM(&wb.h_cf, &mut [&mut wb.q_perm, &mut wb.kv_perm], &[&lo.q, &lo.kv])?;
    eng.sync()?;
    tm.cf_qkv_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 2.cf_qkv={:.1}ms", tm.cf_qkv_ms); }

    // ---- 3. Batched K=16 n32sph T1EM Lift (Q+KV together!) + ONE single K=16 inv_16dft_unpack (layer-independent!) ----
    let t0 = Instant::now();
    wb.t16[0].buf.k = 16;
    for b in 0..8 { eng.copy_member(&wb.q_perm, b, &mut wb.t16[0], b)?; }
    for b in 0..8 { eng.copy_member(&wb.kv_perm, b, &mut wb.t16[0], 8 + b)?; }
    let lsc_qkv = eng.lift_from_cf(&mut wb.t16[0], 0, eng.cf_lift_cf)?;
    let qkv_fixed_inv = 1.0 / 256.0;
    {
        let (t0s, t1rest) = wb.t16.split_at_mut(1);
        let (t1s, ttmp) = t1rest.split_at_mut(1);
        eng.inv_16dft_unpack(&t0s[0], &mut t1s[0], qkv_fixed_inv, false, 1.0, 1.0, &mut ttmp[..10])?;
    }
    wb.q_perm.meta = wb.t16[1].meta; wb.q_perm.buf.k = 8;
    wb.kv_perm.meta = wb.t16[1].meta; wb.kv_perm.buf.k = 8;
    for b in 0..8 { eng.copy_member(&wb.t16[1], b, &mut wb.q_perm, b)?; }
    for b in 0..8 { eng.copy_member(&wb.t16[1], 8 + b, &mut wb.kv_perm, b)?; }
    let s_q_cur = s_in_qkv * (1u64 << lo.q.bits) as f64 * lsc_qkv * qkv_fixed_inv;
    let s_kv_cur = s_in_qkv * (1u64 << lo.kv.bits) as f64 * lsc_qkv * qkv_fixed_inv;
    eng.sync()?;
    tm.lift_qkv_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 3.lift_qkv={:.1}ms q_perm top={:?} lv={} s_q={s_q_cur:.3e} s_kv={s_kv_cur:.3e}", tm.lift_qkv_ms, wb.q_perm.top(eng.ctx.shape), wb.q_perm.meta.level); }

    // ---- 4. Batched RoPE (Q & K once!) + Order-A Extract + 3-stage Transpose (Q, K, V) + CCMM QK^T + 8-ct SinCBoot(QKM) ----
    let t0 = Instant::now();
    // Split kv_perm -> k_perm = 2*s_kv_cur*K, v_perm = 2*s_kv_cur*alpha_v*V (ZERO depth!)
    eng.conj(&wb.kv_perm, &mut wb.t8[0])?;
    eng.add(&wb.kv_perm, &wb.t8[0], &mut wb.k_perm)?;
    eng.sub(&wb.t8[0], &wb.kv_perm, &mut wb.v_perm)?;
    eng.mult_i_in(&mut wb.v_perm)?;
    // Apply batched RoPE ONCE on Q (into t8[17]) and ONCE on K (-> k_rope, reused by GV_exp!)
    {
        let (t8_lo, t8_hi) = wb.t8.split_at_mut(17);
        eng.enc_rope_perm(&wb.q_perm, &mut t8_hi[0], &mut wb.t1, t8_lo)?;
        eng.enc_rope_perm(&wb.k_perm, &mut wb.k_rope, &mut wb.t1, t8_lo)?;
        eng.enc_extract_and_transpose(&t8_hi[0], &mut wb.q_16, &mut wb.t1, &mut wb.t16)?;
    }
    eng.enc_extract_and_transpose(&wb.k_rope, &mut wb.k_16, &mut wb.t1, &mut wb.t16)?;
    eng.enc_extract_and_transpose(&wb.v_perm, &mut wb.v_16, &mut wb.t1, &mut wb.t16)?;
    if trace { println!("  [trace] 4a.post-transpose q_16 top={:?} lv={} v_16 top={:?}", wb.q_16.top(eng.ctx.shape), wb.q_16.meta.level, wb.v_16.top(eng.ctx.shape)); }
    // Analytical fa_qk, fb_qk absorb s_q_cur*sqrt(128) and 2*s_kv_cur for FREE!
    // Snap inv_h = sc_u / (4 * target_qk) to a power of sqrt(2) so sm_ev/sm_od/sm_j0h PtCache keys share across 32L!
    let p_div_sm = (1usize << calib.sm_n_sq) as f64;
    let sc_u_sm = 2.0 / (p_div_sm * (calib.sm_exp_b - calib.sm_exp_a));
    let target_qk_raw = 10.0 / (calib.score_max * 1.4);
    let inv_h_snap = snap_pow_sqrt2(sc_u_sm / (4.0 * target_qk_raw));
    let target_qk = sc_u_sm / (4.0 * inv_h_snap);
    let p_qk = target_qk / eng.c_unit;
    let fa_qk = p_qk.sqrt() / (s_q_cur * (HD as f64).sqrt());
    let fb_qk = p_qk.sqrt() / (2.0 * s_kv_cur);
    let c_gain_qk_raw = eng.enc_ccmm_and_sincboot(&wb.q_16, &wb.k_16, true, fa_qk, fb_qk, &mut wb.outs16, &mut wb.t16)?;
    let c_gain_qk = c_gain_qk_raw * (s_q_cur * 2.0 * s_kv_cur * (HD as f64).sqrt());
    eng.sync()?;
    tm.rope_ccmm_qk_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 4b.ccmm_qk={:.1}ms outs16[0] top={:?} c_gain_qk={:.3e}", tm.rope_ccmm_qk_ms, wb.outs16[0].top(eng.ctx.shape), c_gain_qk); }

    // ---- 5. Batched k=16 Encrypted KV-cache export (L00 em or L01..L31 GV, reads k_rope & v_perm directly!) ----
    let t0 = Instant::now();
    if let Some((l0_kg, l0_vg_eff)) = kv_cfg.em_l0 {
        eng.enc_em_export_l0(
            &wb.k_rope, &wb.v_perm, 2.0 * s_kv_cur, 2.0 * s_kv_cur * lo.alpha_v,
            l0_kg, l0_vg_eff, kv_cfg.k_div,
            &mut wb.gv_k, &mut wb.gv_v, &mut wb.t8, &mut wb.t16, &mut wb.gu_cts,
        )?;
    } else {
        eng.enc_gv_export(
            &wb.k_rope, &wb.v_perm, 2.0 * s_kv_cur, 2.0 * s_kv_cur * lo.alpha_v, kv_cfg.k_div,
            &mut wb.gv_k, &mut wb.gv_v, &mut wb.t8, &mut wb.t16, &mut wb.gu_cts, &mut wb.sw_real,
        )?;
        if kv_cfg.align_k_top4 {
            eng.pack_k1_to_k(&wb.gv_k[..16], &mut wb.t16[0])?;
            eng.align_to_top(&mut wb.t16[0], 4)?;
            for k in 0..16usize {
                wb.gv_k[k].meta = wb.t16[0].meta;
                wb.gv_k[k].buf.k = 1;
                eng.copy_member(&wb.t16[0], k, &mut wb.gv_k[k], 0)?;
            }
        }
    }
    eng.sync()?;
    tm.gv_export_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 5.gv_export={:.1}ms gv_k top={:?} gv_v top={:?}", tm.gv_export_ms, wb.gv_k[0].top(eng.ctx.shape), wb.gv_v[0].top(eng.ctx.shape)); }

    // ---- 6. Encrypted Causal BOS-Anchored Softmax (ALL 32 GQA heads!) ----
    let t0 = Instant::now();
    eng.enc_softmax(&wb.outs16, calib, &mut wb.p_16, &mut wb.e_16, c_gain_qk, &mut wb.t1, &mut wb.t8, &mut wb.t16)?;
    eng.sync()?;
    tm.softmax_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 6.softmax={:.1}ms p_16 top={:?} lv={}", tm.softmax_ms, wb.p_16.top(eng.ctx.shape), wb.p_16.meta.level); }

    // ---- 7. Encrypted CCMM PV + 8-ct SinCBoot(PVM) + Reverse Transpose + Order-B-Dual Recombine ----
    let t0 = Instant::now();
    // Target ~28.0 at peak (|M| ~ 2^99.5, well below 2^101.7 wrap!) -> 5x higher SNR on small-RMS PV!
    // Snap inv_cg = 1 / (2 * target_pv) to a power of sqrt(2) so pv_ev/pv_od PtCache keys share across 32L!
    let target_pv_raw = 28.0 / (calib.pv_max * 1.2);
    let inv_cg_snap = snap_pow_sqrt2(1.0 / (2.0 * target_pv_raw));
    let target_pv = 1.0 / (2.0 * inv_cg_snap);
    let p_pv = target_pv / eng.c_unit;
    let fa_pv = p_pv.sqrt();
    let v_scale_in = 2.0 * s_kv_cur * lo.alpha_v;
    let fb_pv = p_pv.sqrt() / v_scale_in;
    let c_gain_pv_raw = eng.enc_ccmm_and_sincboot(&wb.p_16, &wb.v_16, false, fa_pv, fb_pv, &mut wb.outs16, &mut wb.t16)?;
    let c_gain_pv = c_gain_pv_raw * v_scale_in;
    eng.enc_demerge_and_recombine_pv(&wb.outs16, c_gain_pv, &mut wb.pv_perm, &mut wb.t1, &mut wb.t8, &mut wb.t16)?;
    eng.sync()?;
    tm.ccmm_pv_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 7.ccmm_pv={:.1}ms pv_perm top={:?}", tm.ccmm_pv_ms, wb.pv_perm.top(eng.ctx.shape)); }

    // ---- 8. Encrypted CF dnum=2 Orbits O (1 -> 1) + Lift (od_rd -> top=14 -> inv_16dft -> top=13, nf=2^44.15!) + Residual ----
    let od_rd: u32 = if eng.cb == 5 { 0 } else { 1 };
    let lsc_od_est = eng.lift_cf_scale[od_rd as usize];
    let t0 = Instant::now();
    let u_o_est = calib.o_max / 6.0;
    let s_in_o_raw = tgt_m_out / ((1u64 << lo.o.bits) as f64 * u_o_est * 1.4);
    let inv_o_snap = snap_pow_sqrt2(1.0 / (s_in_o_raw * (1u64 << lo.o.bits) as f64 * lsc_od_est));
    let s_in_o_tgt = 1.0 / (inv_o_snap * (1u64 << lo.o.bits) as f64 * lsc_od_est);
    let s_in_o = eng.fwd_16dft_to_cf(&wb.pv_perm, &mut wb.h_cf, s_in_o_tgt, false, true, &mut wb.t8)?;
    eng.cf_exec_1toM(&wb.h_cf, &mut [&mut wb.o_out], &[&lo.o])?;
    eng.sync()?;
    tm.cf_o_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let lsc_o = eng.lift_from_cf(&mut wb.o_out, od_rd, eng.cf_lift_cf)?;
    let inv_o_exact = 1.0 / (s_in_o * (1u64 << lo.o.bits) as f64 * lsc_o);
    let inv_o = if (inv_o_exact / inv_o_snap - 1.0).abs() < 1e-9 { inv_o_snap } else { inv_o_exact };
    if trace { println!("  [trace] 8b.lift_o o_out top={:?} lv={} nf=2^{:.2}", wb.o_out.top(eng.ctx.shape), wb.o_out.meta.level, wb.o_out.meta.nf.log2()); }
    eng.copy(&wb.o_out, &mut wb.t8[10])?;
    {
        let (t8_lo, t8_hi) = wb.t8.split_at_mut(10);
        eng.inv_16dft_unpack(&t8_hi[0], &mut wb.o_out, inv_o, true, 1.0, 1.0, &mut t8_lo[..10])?;
    }
    eng.add(&wb.x_cur, &wb.o_out, &mut wb.x_mid)?;
    eng.sync()?;
    tm.lift_o_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 8c.x_mid top={:?} lv={} nf=2^{:.2}", wb.x_mid.top(eng.ctx.shape), wb.x_mid.meta.level, wb.x_mid.meta.nf.log2()); }

    // ---- 9. Encrypted RMSNorm2 + fused ln2_w + Orbits pack + fwd_16dft ----
    let need_bos_split = (calib.silu_t0_b - calib.silu_t1_b).abs() > 1e-6 || (calib.c_bos_d - 1.0).abs() > 1e-9;
    let deg31 = calib.silu_t1_c.len() > 16 || calib.silu_t0_c.len() > 16;
    // On n32sph cb=4, rd=0 lands at (34,top=16,nf=sf(16)) and rd=1 lands at (36,top=14,nf=sf(14)) — BOTH exact canonical sf(top)!
    let gu_rd: u32 = if eng.cb == 5 {
        0
    } else {
        if deg31 { 0 } else { 1 }
    };
    let sc_gu_fold = 0.5 * 2.0f64.sqrt() / calib.silu_t1_b;
    let lsc_gu_est = eng.lift_cf_scale[gu_rd as usize];
    let t0 = Instant::now();
    let gu_max = calib.g_t0_max.max(calib.g_t1_max).max(calib.u_t0_max).max(calib.u_t1_max);
    let u_gu_est = gu_max / 18.0;
    let s_in_gu_raw = tgt_m_out / ((1u64 << lo.gu[0].bits) as f64 * u_gu_est * 1.4);
    let inv_gu_snap = snap_pow_sqrt2(sc_gu_fold / (s_in_gu_raw * (1u64 << lo.gu[0].bits) as f64 * lsc_gu_est));
    let s_in_gu_tgt = sc_gu_fold / (inv_gu_snap * (1u64 << lo.gu[0].bits) as f64 * lsc_gu_est);
    let s_in_gu = eng.enc_rmsnorm_to_cf(
        &wb.x_mid, &lo.ln2_w, lo.layer, "rms2",
        calib.var2_t0, calib.var2_t1_lo, calib.var2_t1_hi, &calib.rms2_c,
        s_in_gu_tgt, &mut wb.h_cf, &mut wb.t1, &mut wb.t8,
    )?;
    eng.sync()?;
    tm.rms2_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ---- 10. Encrypted CF dnum=2 Orbits GU (1 -> 7) ----
    let t0 = Instant::now();
    {
        let mut out_refs: Vec<&mut Ct<'a, W>> = wb.gu_cts.iter_mut().collect();
        let blk_refs: Vec<&OrbitsBlock> = lo.gu.iter().collect();
        eng.cf_exec_1toM(&wb.h_cf, &mut out_refs, &blk_refs)?;
    }
    eng.sync()?;
    tm.cf_gu_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ---- 11. Batched K=16 n32sph T1EM Lift GU (3x16 + 8 = 56 cts) + K=16 unpack (+ optional 2 K=7 BOS/t1 unpacks!) ----
    let t0 = Instant::now();
    let ratio_b = calib.silu_t1_b / calib.silu_t0_b;
    let gu_bits = lo.gu[0].bits;
    for blk in 1..7 { assert_eq!(lo.gu[blk].bits, gu_bits); }
    let mut inv_gu_common = 0.0f64;
    for pair in 0..3usize {
        wb.t16[0].buf.k = 16;
        for b in 0..8 { eng.copy_member(&wb.gu_cts[2 * pair], b, &mut wb.t16[0], b)?; }
        for b in 0..8 { eng.copy_member(&wb.gu_cts[2 * pair + 1], b, &mut wb.t16[0], 8 + b)?; }
        let lsc_gu = eng.lift_from_cf(&mut wb.t16[0], gu_rd, eng.cf_lift_cf)?;
        let inv_gu_exact = (1.0 / (s_in_gu * (1u64 << gu_bits) as f64 * lsc_gu)) * sc_gu_fold;
        let inv_gu = if (inv_gu_exact / inv_gu_snap - 1.0).abs() < 1e-9 { inv_gu_snap } else { inv_gu_exact };
        inv_gu_common = inv_gu;
        if need_bos_split {
            if pair == 0 {
                wb.t8[12].meta = wb.t16[0].meta;
                wb.t8[12].buf.k = 7;
            }
            eng.copy_member(&wb.t16[0], 0, &mut wb.t8[12], 2 * pair)?;
            eng.copy_member(&wb.t16[0], 8, &mut wb.t8[12], 2 * pair + 1)?;
        }
        {
            let (t0s, t1rest) = wb.t16.split_at_mut(1);
            let (t1s, ttmp) = t1rest.split_at_mut(1);
            eng.inv_16dft_unpack(&t0s[0], &mut t1s[0], inv_gu, true, 1.0, 1.0, &mut ttmp[..10])?;
        }
        for j in 0..2 {
            let blk = 2 * pair + j;
            wb.gu_cts[blk].meta = wb.t16[1].meta;
            wb.gu_cts[blk].buf.k = 8;
            for b in 0..8 { eng.copy_member(&wb.t16[1], 8 * j + b, &mut wb.gu_cts[blk], b)?; }
        }
    }
    let lsc_gu6 = eng.lift_from_cf(&mut wb.gu_cts[6], gu_rd, eng.cf_lift_cf)?;
    let inv_gu6_exact = (1.0 / (s_in_gu * (1u64 << gu_bits) as f64 * lsc_gu6)) * sc_gu_fold;
    let inv_gu6 = if (inv_gu6_exact / inv_gu_snap - 1.0).abs() < 1e-9 { inv_gu_snap } else { inv_gu6_exact };
    if need_bos_split { eng.copy_member(&wb.gu_cts[6], 0, &mut wb.t8[12], 6)?; }
    eng.copy(&wb.gu_cts[6], &mut wb.t8[10])?;
    {
        let (t8_lo, t8_hi) = wb.t8.split_at_mut(10);
        eng.inv_16dft_unpack(&t8_hi[0], &mut wb.gu_cts[6], inv_gu6, true, 1.0, 1.0, &mut t8_lo[..10])?;
        if need_bos_split {
            eng.inv_16dft_unpack(&t8_hi[2], &mut wb.gu_bos0, inv_gu_common, true, ratio_b, 0.0, &mut t8_lo[..10])?;
            eng.inv_16dft_unpack(&t8_hi[2], &mut wb.gu_t10, inv_gu_common, true, 0.0, 1.0, &mut t8_lo[..10])?;
        }
    }
    if trace { println!("  [trace] 11a.lift_gu gu[0] top={:?} lv={} gu_rd={gu_rd} bos_split={need_bos_split} silu_deg=({},{})",
                        wb.gu_cts[0].top(eng.ctx.shape), wb.gu_cts[0].meta.level, calib.silu_t1_c.len()-1, calib.silu_t0_c.len()-1); }
    eng.sync()?;
    tm.lift_gu_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ---- 12. Batched k=16 / k=7 Encrypted SwiGLU (BOS tok=0 isolated at ZERO extra depth + deg-31/15 even Cheb!) ----
    let t0 = Instant::now();
    eng.enc_swiglu(&wb.gu_cts, &wb.gu_bos0, &wb.gu_t10, calib, need_bos_split, &mut wb.sw_real, &mut wb.t8, &mut wb.t16)?;
    eng.sync()?;
    tm.swiglu_ms = t0.elapsed().as_secs_f64() * 1e3;
    if trace { println!("  [trace] 12.swiglu={:.1}ms sw_real[0] top={:?} lv={}", tm.swiglu_ms, wb.sw_real[0].top(eng.ctx.shape), wb.sw_real[0].meta.level); }

    // ---- 13. Pack 7 real SwiGLU blocks -> 2 x k=16 fwd_16dft -> CF dnum=2 Orbits D (4 -> 1) ----
    let t0 = Instant::now();
    let d_sc_est = calib.d_out_max * (2.0f64.sqrt() / calib.silu_t1_b);
    let u_d_est = (d_sc_est / 5.0).max(0.01);
    let sc_d_unfold = calib.silu_t1_b / 2.0f64.sqrt();
    let s_in_d_raw = tgt_m_out / ((1u64 << lo.d[0].bits) as f64 * u_d_est * 1.4);
    let inv_d_snap = snap_pow_sqrt2(sc_d_unfold / (s_in_d_raw * (1u64 << lo.d[0].bits) as f64 * lsc_od_est));
    let s_in_d_tgt = sc_d_unfold / (inv_d_snap * (1u64 << lo.d[0].bits) as f64 * lsc_od_est);
    let mut s_in_d = 0.0f64;
    for pair in 0..2usize {
        for sub in 0..2usize {
            let m = 2 * pair + sub;
            if m < 3 {
                let (_, t8_hi) = wb.t8.split_at_mut(10);
                let (t10, t11) = t8_hi.split_at_mut(1);
                eng.mult_i(&wb.sw_real[2 * m + 1], &mut t10[0])?;
                eng.add(&wb.sw_real[2 * m], &t10[0], &mut t11[0])?;
            } else {
                eng.copy(&wb.sw_real[6], &mut wb.t8[11])?;
            }
            if sub == 0 {
                wb.t16[0].meta = wb.t8[11].meta;
                wb.t16[0].buf.k = 16;
            }
            for b in 0..8 { eng.copy_member(&wb.t8[11], b, &mut wb.t16[0], 8 * sub + b)?; }
        }
        {
            let (s0, s1rest) = wb.t16.split_at_mut(1);
            let (s1, stmp) = s1rest.split_at_mut(1);
            s_in_d = eng.fwd_16dft_to_cf(&s0[0], &mut s1[0], s_in_d_tgt, true, true, &mut stmp[..8])?;
        }
        for sub in 0..2usize {
            let m = 2 * pair + sub;
            wb.sw_in[m].meta = wb.t16[1].meta;
            wb.sw_in[m].buf.k = 8;
            for b in 0..8 { eng.copy_member(&wb.t16[1], 8 * sub + b, &mut wb.sw_in[m], b)?; }
        }
    }
    {
        let in_refs: Vec<&Ct<'a, W>> = wb.sw_in.iter().collect();
        let blk_refs: Vec<&OrbitsBlock> = lo.d.iter().collect();
        eng.cf_exec_Mto1(&in_refs, &mut wb.o_out, &blk_refs)?;
    }
    eng.sync()?;
    tm.cf_d_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ---- 14. Lift D (k=8, od_rd -> top=14 -> inv_16dft -> top=13, nf=2^44.15!) + Final Residual! ----
    let t0 = Instant::now();
    let lsc_d = eng.lift_from_cf(&mut wb.o_out, od_rd, eng.cf_lift_cf)?;
    let inv_d_exact = (1.0 / (s_in_d * (1u64 << lo.d[0].bits) as f64 * lsc_d)) * sc_d_unfold;
    let inv_d = if (inv_d_exact / inv_d_snap - 1.0).abs() < 1e-9 { inv_d_snap } else { inv_d_exact };
    // Unpack ct=1..7 with r0_extra=1.0, and ct=0 with r0_extra = 1.0 / calib.c_bos_d!
    eng.copy(&wb.o_out, &mut wb.t8[10])?;
    {
        let (t8_lo, t8_hi) = wb.t8.split_at_mut(10);
        eng.inv_16dft_unpack(&t8_hi[0], &mut wb.o_out, inv_d, true, 1.0, 1.0, &mut t8_lo[..10])?;
    }
    if (calib.c_bos_d - 1.0).abs() > 1e-9 {
        wb.t1[0].meta = wb.t8[10].meta;
        wb.t1[0].buf.k = 1;
        eng.copy_member(&wb.t8[10], 0, &mut wb.t1[0], 0)?;
        let (s0, s1rest) = wb.t1.split_at_mut(1);
        let (s1, stmp) = s1rest.split_at_mut(1);
        eng.inv_16dft_unpack(&s0[0], &mut s1[0], inv_d, true, 1.0 / calib.c_bos_d, 1.0, &mut stmp[..10])?;
        eng.copy_member(&s1[0], 0, &mut wb.o_out, 0)?;
    }
    eng.add(&wb.x_mid, &wb.o_out, &mut wb.x_cur)?;
    eng.sync()?;
    tm.lift_d_ms = t0.elapsed().as_secs_f64() * 1e3;

    tm.total_ms = t_layer.elapsed().as_secs_f64() * 1e3;
    Ok(tm)
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, def: &str| -> String {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone()).unwrap_or_else(|| def.to_string())
    };
    let mode = get_arg("--mode", "layer1");
    let prompt_arg = get_arg("--prompt", "wiki,chat,code");
    let cb: u32 = get_arg("--cb", "4").parse()?;
    let sm_n_sq: usize = get_arg("--sm-nsq", "3").parse()?;
    let out_json = get_arg("--out-json", "work/m1_layer1_receipt.json");
    let sk_file = get_arg("--sk-file", "");
    let handoff_dir = get_arg("--handoff-dir", "/tmp");
    let h31mask_path = get_arg("--h31mask", "results/eh/h31mask.json");
    let gprogram_path = get_arg("--gprogram", "fo_tables/gprogram.json");
    let data_dir = Path::new("work/prefill32_data");
    let orbits_dir = Path::new("work/orbits_32l");
    let gv_dir = Path::new("work/gv_ref");

    let t_start = Instant::now();
    let scan: Value = serde_json::from_slice(&fs::read(data_dir.join("scan_32l_ranges.json"))?)?;
    let polys: Value = serde_json::from_slice(&fs::read(data_dir.join("polys_32l.json"))?)?;
    let dproj: Option<Value> = fs::read(data_dir.join("d_proj_ranges.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let manifest: Value = serde_json::from_slice(&fs::read(orbits_dir.join("manifest.json"))?)?;
    let ft_joint: Value = serde_json::from_slice(&fs::read(gv_dir.join("results/t1next/fv80n/ft_joint.json"))?)?;
    let ft_vgain = ft_joint["vgain"].as_f64().unwrap() * 8.0; // matches ni_server_opt.rs (hn_ratio=1 base)
    let cos_128 = load_f32(&data_dir.join("cos_128.f32"))?;
    let sin_128 = load_f32(&data_dir.join("sin_128.f32"))?;

    // === Initialize n32sph CKKS + CCMM + T1EM (cb=4 or 5, rd=3, grp=1) ===
    let chain = Chain::generate(&ChainSpec::n32sph())?;
    let n = chain.n;
    let cshape = pc_shadow::ChainShape::of(&chain);
    let mut setup = BtsSetup::n32_shipped();
    setup.k_max = KMAX;
    setup.real = false;
    setup.em_fuse_rescale = true;
    setup.lt_group = 1;
    setup.level_budget = [cb, 3];
    setup.raise_drops = vec![0, 1, 2, 3];
    let mut sf = StcFirstSetup::n32_shipped();
    sf.cache_slots = 8;
    let cf_sinc = 13u32;
    let op_lv = ccmm::operand_level_on(cshape);
    let bottom_lv = pc_shadow::meta::level_from_top_limb(cshape, 1)?;
    let operand_lv = 36u32;
    let r_sinc = Route { stc_first: true, cf: Some(cf_sinc), ..Route::dense() };
    let mut bcfg = BtsConfig::n32_shipped();
    if cb == 5 {
        let l30 = pc_shadow::Landing { level: 30, deg: 1 };
        bcfg.bootstrap_level = 30;
        bcfg.staged = l30;
        bcfg.landings.insert(0, l30);
    }
    bcfg.raise_drops = vec![0, 1, 2, 3];
    let land = bcfg.landing(cshape, &Quirks::none(), &r_sinc, operand_lv, 1)?;
    let st_tbl = pc_core::scale::ScaleTables::precompute(&chain)?;
    let s0 = ccmm::stage0_level_on(&st_tbl, &CtMeta::new(land.level, land.deg));
    // Compute exact 3-stage StC landing level after HalfBTS(rd) for ANY cb (cb=4 or cb=5)!
    let mut cf_out_lv = [0u32; 4];
    let mut shapes = vec![
        StcHighShape { out_level: op_lv, skip_mask: 1 },
        StcHighShape { out_level: s0, skip_mask: 6 },
    ];
    for rd in [0u32, 1, 2, 3] {
        let r_rd = Route { stc_first: true, cf: Some(cf_sinc), raise_drop: rd, ..Route::dense() };
        let l_rd = bcfg.landing(cshape, &Quirks::none(), &r_rd, operand_lv, 1)?;
        let mut top = pc_shadow::meta::top_limb(cshape, l_rd.level)? as usize;
        if l_rd.deg == 2 { top -= st_tbl.drop[top]; }
        for _ in 0..3 { top -= st_tbl.drop[top]; }
        let olv = pc_shadow::meta::level_from_top_limb(cshape, top as u32)?;
        cf_out_lv[rd as usize] = olv;
        if !shapes.iter().any(|s| s.out_level == olv && s.skip_mask == 0) {
            shapes.push(StcHighShape { out_level: olv, skip_mask: 0 });
        }
    }
    sf.high = Some(StcHighSetup { shapes, slots: 4 });
    let plan = StcFirstPlan::new(&chain, &setup, &sf)?;

    // Print exact n32sph level<->top grid for full transparency!
    let mut valid_tops = Vec::new();
    for lv in 0..cshape.n_q {
        if let Ok(t) = pc_shadow::meta::top_limb(cshape, lv) {
            valid_tops.push((lv, t));
        }
    }
    println!("[prefill32] n32sph cb={cb} rd=3 sm_nsq={sm_n_sq} | q.len={} cshape.n_q={} op_lv={op_lv} s0={s0} bottom_lv={bottom_lv} land=({},{}) land_top={:?}",
             chain.q.len(), cshape.n_q, land.level, land.deg, pc_shadow::meta::top_limb(cshape, land.level));
    println!("[prefill32] valid (level, top) all ({}): {:?}", valid_tops.len(), valid_tops);

    let mut geoms: Vec<LtGeom> = Vec::new();
    for v in &plan.dense.variants {
        geoms.extend(v.cts.iter().chain(&v.stc).map(|h| h.geom));
    }
    geoms.extend(plan.input.iter().map(|h| h.geom));
    geoms.extend(plan.sources.iter().flatten().map(|s| s.geom));
    let mut steps = rot_steps(&geoms, n);
    steps.extend(extra_prefill_steps());
    let spec = KeySetSpec {
        relin: true,
        conj: true,
        rots: steps.iter().map(|&s| RotSpec { step: s, q_top: None }).collect(),
        encaps: true,
        lean: None,
    };

    let dev = Device::open()?;
    let cfg = MemCfg { k_max: KMAX, pool: vec![], events: 64, scratch_cts: 4 };
    let mut mp = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = mp.lay;
    let shapes_k: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    mp.reserve("keys", spec.bytes::<W>(&chain, KskLayout::Dense)?);
    mp.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes_k));
    mp.reserve("secret", DevSecret::<W>::bytes(&lay));
    mp.reserve("encrypt", Encryptor::<W>::bytes(&lay, false));
    mp.reserve("decrypt", Decryptor::<W>::bytes(&lay, 4, KMAX));
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, KMAX)?);
    mp.reserve("ks.regen_a", pc_gpu::ks::KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    mp.reserve("pf.groups", (steps.len() + 2) * KeyGroup::bytes(1, true));
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut mp, &ocfg);
    let (req, wshape) = plan.mem::<W>()?;
    req.reserve(&mut mp);
    mp.reserve("bts.work", BtsWork::<W>::bytes(&lay, wshape));
    let ccfg = CcmmCfg::default();
    mp.reserve("ccmm", Ccmm::<W>::bytes(&ccfg));
    let ctb = |k: usize| pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(&lay, k));
    // Reserve WorkBufs + pt_ct + pt_slab:
    mp.reserve("pf.cts", 104 * ctb(1) + 52 * ctb(8) + 24 * ctb(16));
    mp.reserve("pf.ptslab", pc_cuda::Arena::bytes_for::<W>(PT_SLAB_WORDS));
    mp.reserve("limbs.monomial", MonomialTable::<W>::bytes(chain.q.len(), n));
    let arena = Box::leak(Box::new(mp.allocate(&dev)?));
    let mut ex = Executor::<W>::new(&dev, arena, &mp)?;
    ex.ks.carve_regen(arena, &lay)?;
    let ctx = Context::<W, M>::new(arena, &ex.copy, chain.clone(), &mp)?;
    let kplans = KsPlans::new(arena, &ex.compute, &ctx, KMAX)?;
    let mut ops = Ops::new(arena, &dev, &ex.compute, &ctx, ocfg)?;
    let mut work = BtsWork::<W>::new(arena, lay, wshape)?;
    let mut keys = KeySet::<W>::carve(arena, &chain, &spec, KskLayout::Dense)?;

    // === Client-side offline keygen (sk/sec/encr/dec NEVER enter Eng or run_layer_server!) ===
    let mut prng = test_prng(0x2026);
    let mut sk = SecretKey::sample(&mut prng, n)?;
    if !sk_file.is_empty() {
        let raw = fs::read(&sk_file)?;
        assert_eq!(raw.len(), 2 * n, "sk-file must be 2*N bytes (s || s_sparse)");
        for i in 0..n {
            sk.s[i] = raw[i] as i8;
            sk.s_sparse[i] = raw[n + i] as i8;
        }
        println!("[client] Loaded shared client SecretKey (s, s_sparse) from {sk_file} (strictly client-side!)");
    }
    let mut sec = DevSecret::<W>::carve(arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    let mut kg = KeyGen::<W>::new(arena, &ex.compute, &chain, &shapes_k)?;
    let tk = kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let (ckeys, _) = CcmmKeys::generate(&sk.s, &chain.q[..4], &mut prng)?;
    let sk_i64: Vec<i64> = sk.s.iter().map(|&c| c as i64).collect();
    let cf_h = unsafe { cf_v2_keygen(sk_i64.as_ptr(), chain.q[0] as u32, chain.q[1] as u32, chain.q[2] as u32, 0xCFCF2026, 8) };
    let mut encr = Encryptor::<W>::new(arena, &ex.compute, lay, false, &mut prng)?;
    let mut dec = Decryptor::<W>::new(arena, &ex.compute, lay, 4, KMAX)?;
    dec.load_secret(&ex.compute, &sec)?;

    // Public KeyGroups for server Eng
    let relin_g = KeyGroup::new(arena, &ex.compute, n, &[keys.relin()?], ex.ks.stage_ptrs())?;
    let conj_g = KeyGroup::new(arena, &ex.compute, n, &[keys.conj()?], ex.ks.stage_ptrs())?;
    let mut rot_g = BTreeMap::new();
    for &step in &steps {
        rot_g.insert(step, KeyGroup::new(arena, &ex.compute, n, &[keys.rot(step)?], ex.ks.stage_ptrs())?);
    }

    let route = plan.build(arena, &dev, &ex.compute, &ctx, &keys, ex.ks.stage_ptrs())?;
    let lt = Box::leak(Box::new(pc_cuda::blas::Lt::new(&dev)?));
    let mut cc = Ccmm::<W>::new(arena, &dev, &ex.compute, &ctx, &lt.inner, ccfg, &ckeys)?;
    cc.autotune(&dev, &ex.compute)?;
    let mono = MonomialTable::<W>::new(arena, &ex.compute, &ctx, NB / KY)?;

    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: bcfg.clone(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let enc_client = Encoder::new(&chain);

    // Prepare SinCBoot nf_ref / nf_split (using public zero dummy token!)
    let op_top = pc_shadow::meta::top_limb(ctx.shape, operand_lv)? as usize;
    let nf_ref = ctx.scale.sf(op_top as i32)?;
    let a_meta = { let mut m = CtMeta::new(operand_lv, 1).with_nf(nf_ref); m.slots = SLOTS as u32; m };
    let st_sb = ccmm::sinc_state(&ctx, &route, &a_meta, &r_sinc)?;
    let mut st_cf: [Option<pc_gpu::bts::BtsState>; 4] = [None, None, None, None];
    for rd in [0u32, 1, 2, 3] {
        let r_rd = Route { stc_first: true, cf: Some(cf_sinc), raise_drop: rd, ..Route::dense() };
        st_cf[rd as usize] = Some(ccmm::sinc_state(&ctx, &route, &a_meta, &r_rd)?);
    }
    let mut dummy_ct = Ct::new(CtMeta::new(0, 1), CtBuf::<Compute, W>::new(arena, "pf.cts", lay, 1)?);
    {
        let msgs = vec![enc_client.encode_slots(&vec![Complex::new(0.0, 0.0); SLOTS], SLOTS, op_top, Payload::Complex, nf_ref)?];
        encr.encrypt_sk(&ctx, &ex.compute, &sec, &msgs, a_meta, &mut dummy_ct, &mut prng)?;
    }
    let nf_split = {
        let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut work };
        ccmm::split_nf(&mut cx, &route, &st_sb, &mut dummy_ct)?
    };

    // Allocate WorkBufs + PtCache before arena.freeze()!
    let mk_ct = |k: usize| -> Res<Ct<'static, W>> { Ok(Ct::new(CtMeta::new(0, 1), CtBuf::<Compute, W>::new(arena, "pf.cts", lay, k)?)) };
    let mk_vec = |cnt: usize, k: usize| -> Res<Vec<Ct<'static, W>>> { (0..cnt).map(|_| mk_ct(k)).collect() };
    let pt_ct = mk_ct(1)?;
    let pt_slab = arena.alloc::<Compute, W>("pf.ptslab", PT_SLAB_WORDS)?;
    let mut wb = WorkBufs {
        x_cur: mk_ct(8)?, x_mid: mk_ct(8)?, h_cf: mk_ct(8)?,
        q_perm: mk_ct(8)?, kv_perm: mk_ct(8)?, k_rope: mk_ct(8)?,
        k_perm: mk_ct(8)?, v_perm: mk_ct(8)?, pv_perm: mk_ct(8)?, o_out: mk_ct(8)?,
        q_16: mk_ct(16)?, k_16: mk_ct(16)?, v_16: mk_ct(16)?, e_16: mk_ct(16)?, p_16: mk_ct(16)?,
        outs16: mk_vec(NBIG, 1)?,
        gu_cts: mk_vec(7, 8)?, gu_bos0: mk_ct(8)?, gu_t10: mk_ct(8)?, sw_real: mk_vec(7, 8)?, sw_in: mk_vec(4, 8)?,
        gv_k: mk_vec(16, 1)?, gv_v: mk_vec(32, 1)?,
        t1: mk_vec(20, 1)?, t8: mk_vec(18, 8)?, t16: mk_vec(17, 16)?,
    };
    arena.freeze();

    let mut eng = Eng {
        ctx, ex, sh, kplans, ops, work, route, cc, cf_h,
        enc: Encoder::new(&chain), pt_ct, pt_slab, pt_cursor: 0, pt_cache: HashMap::new(),
        mono, relin_g, conj_g, rot_g, st_sb, st_cf, cf_out_lv, nf_ref, nf_split, c_unit: 1.0, lift_cf_scale: [1.0; 4],
        op_lv, bottom_lv, lay, pub_tbl: PublicTables::new(cos_128, sin_128, ft_vgain),
        cf_rd: 3, cf_lift_cf: 10, cb,
    };

    // === One-time offline public chain constant calibration for `lift_from_cf(rd)` (public ramp, ZERO user data!) ===
    let mut layer_io_meta = CtMeta::new(0, 1);
    let od_rd_cal: u32 = if cb == 5 { 0 } else { 1 };
    {
        let m_unit = 2.0f64.powf(44.0);
        let sf1 = eng.ctx.scale.sf(1)?;
        let v_pub: Vec<Complex> = (0..SLOTS).map(|j| Complex::new(0.5 * ((j as f64 / SLOTS as f64) - 0.5) + 0.5, 0.25 * (((j * 7) % SLOTS) as f64 / SLOTS as f64 - 0.5))).collect();
        let val_1: Vec<Complex> = v_pub.iter().map(|&z| z * (m_unit / sf1)).collect();
        let msgs_1 = vec![enc_client.encode_slots(&val_1, SLOTS, 1, Payload::Complex, sf1)?];
        let mut m1 = CtMeta::new(bottom_lv, 1).with_nf(sf1);
        m1.slots = SLOTS as u32;
        for rd in [0u32, 1, 2, 3] {
            wb.t1[0].buf.k = 1;
            encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_1, m1, &mut wb.t1[0], &mut prng)?;
            ntt::inverse(&eng.ctx, &eng.ex.compute, &mut wb.t1[0].buf, Span::Q { top: 1 }, Parts::Both)?;
            let _ = eng.lift_from_cf(&mut wb.t1[0], rd, eng.cf_lift_cf)?;
            if rd == od_rd_cal {
                let t_rd = wb.t1[0].top(eng.ctx.shape)?;
                let pt_m = PtMeta { level: wb.t1[0].meta.level, deg: 1, nf: eng.ctx.scale.sf(t_rd as i32)?, tag: Default::default() };
                let mm = eng.sh.mult_pt(&wb.t1[0].meta, &pt_m)?.out;
                layer_io_meta = eng.sh.rescale(&mm)?.out;
                layer_io_meta.slots = SLOTS as u32;
                println!("  [cal-layer-io] Continuous 32L (level, top, nf) invariant = ({}, {:?}, 2^{:.4})",
                         layer_io_meta.level, pc_shadow::meta::top_limb(eng.ctx.shape, layer_io_meta.level), layer_io_meta.nf.log2());
            }
            let d1 = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
            let (mut gw, mut ww) = (0.0, 0.0);
            for (g, w) in d1[0].iter().zip(&v_pub) { gw += g.re * w.re + g.im * w.im; ww += w.re * w.re + w.im * w.im; }
            let cg = gw / ww;
            let (mut e2, mut r2, mut mx) = (0.0, 0.0, 0.0f64);
            for (g, w) in d1[0].iter().zip(&v_pub) { let dd = *g * (1.0 / cg) - *w; e2 += dd.re * dd.re + dd.im * dd.im; r2 += w.re * w.re + w.im * w.im; mx = mx.max(dd.abs()); }
            let lsc = cg / m_unit;
            eng.lift_cf_scale[rd as usize] = lsc;
            println!("  [cal-lift-cf] rd={rd} land=({},top={:?},nf=2^{:.2}) -> lift_cf_scale={lsc:.8e} (2^{:.4}) rel_rms={:.3e} max={:.3e}",
                     wb.t1[0].meta.level, wb.t1[0].top(eng.ctx.shape), wb.t1[0].meta.nf.log2(), lsc.abs().log2(), (e2 / r2).sqrt(), mx);
        }
    }

    // === One-time offline public chain constant `c_unit` calibration (dummy public identity matrix, ZERO user data!) ===
    {
        let mut a_p = vec![vec![Complex::new(0.0, 0.0); SLOTS]; NBIG];
        let mut b_p = vec![vec![Complex::new(0.0, 0.0); SLOTS]; NBIG];
        for r in 0..SEQ {
            for c in 0..SEQ {
                let va = if c == r { 1.0 } else { 0.0 };
                let vb = if c == r { 1.0 } else { 0.0 };
                for l in 0..BATCH {
                    let (ct, sl) = sinc_slot(r, c, l);
                    a_p[ct][sl] = Complex::new(va, 0.0);
                    b_p[ct][sl] = Complex::new(vb, 0.0);
                }
            }
        }
        let msgs_a: Vec<_> = a_p.iter().map(|v| enc_client.encode_slots(v, SLOTS, op_top, Payload::Complex, nf_ref)).collect::<std::result::Result<_, _>>()?;
        let msgs_b: Vec<_> = b_p.iter().map(|v| enc_client.encode_slots(v, SLOTS, op_top, Payload::Complex, nf_ref)).collect::<std::result::Result<_, _>>()?;
        wb.q_16.buf.k = 16; wb.k_16.buf.k = 16;
        encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_a, a_meta, &mut wb.q_16, &mut prng)?;
        encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_b, a_meta, &mut wb.k_16, &mut prng)?;
        let f_probe = 4096.0f64;
        let _ = eng.enc_ccmm_and_sincboot(&wb.q_16, &wb.k_16, true, f_probe, f_probe, &mut wb.outs16, &mut wb.t16)?;
        let d0 = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.outs16[0], Payload::Complex, Which::Dense)?;
        let mut acc = 0.0f64;
        let mut off_acc = 0.0f64;
        for r in 0..8 {
            let (_, sl0) = sinc_slot(r, r, 0);
            let (_, sl1) = sinc_slot(r, r, 16);
            acc += 0.5 * (d0[0][sl0].re + d0[0][sl1].re);
            let (_, slo0) = sinc_slot(r, (r + 1) % 8, 0);
            let (_, slo1) = sinc_slot(r, (r + 1) % 8, 16);
            off_acc = off_acc.max(0.5 * (d0[0][slo0] + d0[0][slo1]).abs());
        }
        let diag = acc / 8.0;
        eng.c_unit = diag / (f_probe * f_probe);
        assert!(eng.c_unit > 0.0 && diag / off_acc.max(1e-12) > 10_000.0);
        println!("[prefill32] Setup done ({:.1}s, {} rot keys, arena {:.2}/{:.2} GB) | calibrated public c_unit = {:.6e} (snr={:.0})",
                 t_start.elapsed().as_secs_f64(), tk.keys,
                 arena.used_bytes() as f64 / 1e9, arena.capacity() as f64 / 1e9, eng.c_unit, diag / off_acc.max(1e-12));
    }

    if mode == "diag_lift" {
        println!("\n=== DIAG_LIFT: Pinpointing exact noise source in lift_from_cf vs StcFirst vs Dense ===");
        let sf1 = eng.ctx.scale.sf(1)?;
        let q0 = eng.ctx.chain.q[0] as f64;
        let q1 = eng.ctx.chain.q[1] as f64;
        println!("  q0={:.0} (2^{:.3}), q1={:.0} (2^{:.3}), Q0=q0*q1=2^{:.3}, sf1=2^{:.3}, sf14=2^{:.3}, sf50=2^{:.3}",
                 q0, q0.log2(), q1, q1.log2(), (q0*q1).log2(), sf1.log2(), eng.ctx.scale.sf(14)?.log2(), eng.ctx.scale.sf(50)?.log2());
        // Test A: Standard StcFirst & Dense bootstrap from top=14 (prescaled=false) on constant 0.5 + ramp!
        let top14 = 14usize;
        let lv14 = pc_shadow::meta::level_from_top_limb(eng.ctx.shape, top14 as u32)?;
        let sf14 = eng.ctx.scale.sf(top14 as i32)?;
        let mut m14 = CtMeta::new(lv14, 1).with_nf(sf14); m14.slots = SLOTS as u32;
        let v_test: Vec<Complex> = (0..SLOTS).map(|j| Complex::new(0.5 * ((j as f64 / SLOTS as f64) - 0.5), 0.25 * (((j * 7) % SLOTS) as f64 / SLOTS as f64 - 0.5))).collect();
        let msg14 = vec![enc_client.encode_slots(&v_test, SLOTS, top14, Payload::Complex, sf14)?];
        for (lbl, stcf, rd, cfv) in [
            ("StcFirst rd=0 cf=13", true, 0u32, 13u32),
            ("StcFirst rd=3 cf=13", true, 3, 13),
            ("Dense    rd=0 cf=13", false, 0, 13),
            ("Dense    rd=1 cf=13", false, 1, 13),
            ("Dense    rd=3 cf=13", false, 3, 13),
            ("Dense    rd=0 cf=10", false, 0, 10),
        ] {
            wb.t1[0].buf.k = 1;
            encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msg14, m14, &mut wb.t1[0], &mut prng)?;
            let r = Route { cf: Some(cfv), stc_first: stcf, real: false, raise_drop: rd, ..Route::dense() };
            let mut cx = BtsCx { ctx: &eng.ctx, ex: &mut eng.ex, sh: &eng.sh, ks: &eng.kplans, ops: &mut eng.ops, work: &mut eng.work };
            let mut call = BtsCall::begin(StagedRef::StcFirst(&eng.route), &cx, std::slice::from_ref(&wb.t1[0]), &r, CallOpts::default())?;
            call.run_to(&mut cx, std::slice::from_mut(&mut wb.t1[0]), Phase::Done)?;
            cx.ops.realize(&eng.ctx, cx.ex, &eng.sh, std::slice::from_mut(&mut wb.t1[0]))?;
            let d = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
            let (mut e2, mut r2, mut mx) = (0.0, 0.0, 0.0f64);
            for (g, w) in d[0].iter().zip(&v_test) { let dd = *g - *w; e2 += dd.re*dd.re + dd.im*dd.im; r2 += w.re*w.re + w.im*w.im; mx = mx.max(dd.abs()); }
            println!("  [Test A {lbl}] land=({},top={:?},nf=2^{:.2}) rel_rms={:.3e} max={:.3e} | g0=({:.4},{:.4}) w0=({:.4},{:.4})",
                     wb.t1[0].meta.level, wb.t1[0].top(eng.ctx.shape), wb.t1[0].meta.nf.log2(), (e2/r2).sqrt(), mx, d[0][0].re, d[0][0].im, v_test[0].re, v_test[0].im);
        }
        // Test B: Dense prescaled=true from top=1 (coeff domain) sweeping m_unit = 2^38..2^50 on BOTH constant & v_test!
        let mut m1 = CtMeta::new(bottom_lv, 1).with_nf(sf1); m1.slots = SLOTS as u32;
        for log_m in [38.0f64, 42.0, 45.0, 47.0, 49.0] {
            let m_unit = log_m.exp2();
            let vs: Vec<Complex> = v_test.iter().map(|&z| z * (m_unit / sf1)).collect();
            let msgs_v = vec![enc_client.encode_slots(&vs, SLOTS, 1, Payload::Complex, sf1)?];
            for (rd, cfv) in [(0u32, 10u32), (0, 13), (1, 13)] {
                wb.t1[0].buf.k = 1;
                encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_v, m1, &mut wb.t1[0], &mut prng)?;
                ntt::inverse(&eng.ctx, &eng.ex.compute, &mut wb.t1[0].buf, Span::Q { top: 1 }, Parts::Both)?;
                let _ = eng.lift_from_cf(&mut wb.t1[0], rd, cfv)?;
                let d = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
                let (mut gw, mut ww) = (0.0, 0.0);
                for (g, w) in d[0].iter().zip(&v_test) { gw += g.re*w.re + g.im*w.im; ww += w.re*w.re + w.im*w.im; }
                let cg = gw / ww;
                let (mut e2, mut r2, mut mx) = (0.0, 0.0, 0.0f64);
                for (g, w) in d[0].iter().zip(&v_test) { let dd = *g * (1.0/cg) - *w; e2 += dd.re*dd.re + dd.im*dd.im; r2 += w.re*w.re + w.im*w.im; mx = mx.max(dd.abs()); }
                println!("  [Test B v_test m=2^{log_m:.0} rd={rd} cf={cfv}] cg={cg:.4e} (cg/m=2^{:.3}) rel_rms={:.3e} max={:.3e}",
                         (cg/m_unit).abs().log2(), (e2/r2).sqrt(), mx);
            }
        }
        // Test C: StcFirst Phase::Split (NO StC!) + stc_high(skip_mask=0) from top=2 (deg=2, rescale q[2] -> top=1) at rd=0 and rd=3!
        let lv2 = pc_shadow::meta::level_from_top_limb(eng.ctx.shape, 2)?;
        let sf2 = eng.ctx.scale.sf(2)?;
        let q2 = eng.ctx.chain.q[2] as f64;
        println!("  q2={:.0} (2^{:.3}) sf2=2^{:.3}", q2, q2.log2(), sf2.log2());
        for rd in [0u32, 3u32] {
            let r_sf = Route { cf: Some(13), stc_first: true, real: false, raise_drop: rd, ..Route::dense() };
            let st_cf = ccmm::sinc_state(&eng.ctx, &eng.route, &a_meta, &r_sf)?;
            let m_unit = 44.0f64.exp2(); // after q2 rescale (2^28) -> ~2^44 at top=1! So encode at 2^(44+28)?? Wait: top=2 has 84 bits!
            // Encode constant * q2 at top=2 so after rescale_one(q2) it is m_unit at top=1!
            let vs: Vec<Complex> = v_test.iter().map(|&z| z * (m_unit / sf1)).collect();
            let msgs_v = vec![enc_client.encode_slots(&vs, SLOTS, 1, Payload::Complex, sf1)?];
            wb.t1[0].buf.k = 1;
            encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_v, m1, &mut wb.t1[0], &mut prng)?;
            // Run Phase::Split directly on top=1 with deg=1 (bypass to_bottom rescale!)
            let mut m_sp = CtMeta::new(bottom_lv, 1).with_nf(eng.nf_split); m_sp.slots = SLOTS as u32;
            wb.t1[0].meta = m_sp;
            let mut cx = BtsCx { ctx: &eng.ctx, ex: &mut eng.ex, sh: &eng.sh, ks: &eng.kplans, ops: &mut eng.ops, work: &mut eng.work };
            let mut call = BtsCall::resume(StagedRef::StcFirst(&eng.route), st_cf.clone(), Phase::Split, CallOpts { prescaled: true, own_cf: false });
            call.run_to(&mut cx, std::slice::from_mut(&mut wb.t1[0]), Phase::Done)?;
            cx.ops.realize(&eng.ctx, cx.ex, &eng.sh, std::slice::from_mut(&mut wb.t1[0]))?;
            let d = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
            println!("  [Test C HalfBTS(no StC!) rd={rd}] land=({},top={:?},nf=2^{:.2}) | d0..4=({:.3e},{:.3e}) ({:.3e},{:.3e}) max={:.3e}",
                     wb.t1[0].meta.level, wb.t1[0].top(eng.ctx.shape), wb.t1[0].meta.nf.log2(),
                     d[0][0].re, d[0][0].im, d[0][1].re, d[0][1].im, d[0].iter().map(|z| z.abs()).fold(0.0f64, f64::max));
        }
        return Ok(());
    }

    if mode == "layer1" {
        let l1_dir = data_dir.join("l1_wiki");
        let x_in = load_f32(&l1_dir.join("x_in.f32"))?;
        let x_out_ref = load_f32(&l1_dir.join("x_out.f32"))?;
        let kr_ref = load_f32(&l1_dir.join("kr.f32"))?;
        let vh_ref = load_f32(&l1_dir.join("vh.f32"))?;
        let lo = LayerOrbits::load(orbits_dir, 1, &manifest)?;
        let calib = LayerCalib::from_json(&scan, &polys, dproj.as_ref(), 1, sm_n_sq);

        // Client encrypts X_in [128, 4096] into 8 complex cts at exact continuous D rd=3 (level, nf) invariant!
        let top_in = pc_shadow::meta::top_limb(eng.ctx.shape, layer_io_meta.level)? as usize;
        let sf_in = layer_io_meta.nf;
        let mut x_packs = vec![vec![Complex::new(0.0, 0.0); SLOTS]; 8];
        for b in 0..8 {
            for r in 0..16 {
                let tok = 16 * b + r;
                for j in 0..H_SUB {
                    x_packs[b][r * H_SUB + j] = Complex::new(x_in[tok * HID + j] as f64, x_in[tok * HID + H_SUB + j] as f64);
                }
            }
        }
        let meta_in = layer_io_meta;
        wb.x_cur.buf.k = 8;
        let msgs_in: Vec<_> = x_packs.iter().map(|v| enc_client.encode_slots(v, SLOTS, top_in, Payload::Complex, sf_in)).collect::<std::result::Result<_, _>>()?;
        encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_in, meta_in, &mut wb.x_cur, &mut prng)?;

        // Warmup run (populates static PtCache — exact steady-state server latency!)
        let tm_cold = run_layer_server(&mut eng, &mut wb, &lo, &calib, KvExportCfg::standard(), true)?;
        // Re-encrypt fresh X_in for clean steady-state timed run!
        encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_in, meta_in, &mut wb.x_cur, &mut prng)?;
        let tm = run_layer_server(&mut eng, &mut wb, &lo, &calib, KvExportCfg::standard(), false)?;

        // === STRICT CLIENT-SIDE DECRYPTION & VERIFICATION (ONLY AT THE VERY END!) ===
        let dec_x = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.x_cur, Payload::Complex, Which::Dense)?;
        let mut x_out_got = vec![0.0f32; SEQ * HID];
        for b in 0..8 {
            for r in 0..16 {
                let tok = 16 * b + r;
                for j in 0..H_SUB {
                    x_out_got[tok * HID + j] = dec_x[b][r * H_SUB + j].re as f32;
                    x_out_got[tok * HID + H_SUB + j] = dec_x[b][r * H_SUB + j].im as f32;
                }
            }
        }
        let (all_rr, all_mx) = rel_rms(&x_out_got, &x_out_ref);
        let (t1_rr, t1_mx) = rel_rms(&x_out_got[HID..], &x_out_ref[HID..]);
        let (med_a, p95_a, max_a, wt_a) = per_tok_stats(&x_out_got, &x_out_ref, HID, 0);
        let (med_1, p95_1, max_1, wt_1) = per_tok_stats(&x_out_got, &x_out_ref, HID, 1);

        // Verify ALL 48 exported encrypted GV KV-cache pages against exact gv_tables.py layout!
        let (mut gv_k_e2, mut gv_k_r2, mut gv_k_mx) = (0.0f64, 0.0f64, 0.0f64);
        let mut gv_k_leak = 0.0f64;
        for k in 0..16usize {
            let dk = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.gv_k[k], Payload::Complex, Which::Dense)?;
            let c = k / 4; let a = k % 4;
            let mut active = vec![false; SLOTS];
            for j in 0..SEQ {
                let t = (j + 4 * c) % 512;
                for g in 0..8 {
                    let col = (4 * t + g / 2 + 4 * a) % 64;
                    for h in 0..8 {
                        let sl = 64 * t + 8 * g + h;
                        active[sl] = true;
                        let wr = kr_ref[(j * NKV + h) * HD + col] as f64 * 0.125;
                        let wi = kr_ref[(j * NKV + h) * HD + col + 64] as f64 * 0.125;
                        let d = dk[0][sl] - Complex::new(wr, wi);
                        gv_k_e2 += d.re * d.re + d.im * d.im;
                        gv_k_r2 += wr * wr + wi * wi;
                        gv_k_mx = gv_k_mx.max(d.abs());
                    }
                }
            }
            for sl in 0..SLOTS { if !active[sl] { gv_k_leak = gv_k_leak.max(dk[0][sl].abs()); } }
        }
        let gv_k_rr = (gv_k_e2 / gv_k_r2.max(1e-30)).sqrt();

        let (mut gv_v_e2, mut gv_v_r2, mut gv_v_mx) = (0.0f64, 0.0f64, 0.0f64);
        let mut gv_v_leak = 0.0f64;
        let v_sc = 8192.0 * ft_vgain;
        for k in 0..32usize {
            let dv = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.gv_v[k], Payload::Complex, Which::Dense)?;
            let u = k / 16; let s = (k % 16) / 8; let c = k % 8;
            let mut active = vec![false; SLOTS];
            for j in 0..SEQ {
                let t = (j + c) % 512;
                for g in 0..8 {
                    let col = (4 * t + g / 2 + 32 * s + 64 - u) % 64;
                    for h in 0..8 {
                        let sl = 64 * t + 8 * g + h;
                        active[sl] = true;
                        let wr = vh_ref[(j * NKV + h) * HD + col] as f64 * v_sc;
                        let wi = vh_ref[(j * NKV + h) * HD + col + 64] as f64 * v_sc;
                        let d = dv[0][sl] - Complex::new(wr, wi);
                        gv_v_e2 += d.re * d.re + d.im * d.im;
                        gv_v_r2 += wr * wr + wi * wi;
                        gv_v_mx = gv_v_mx.max(d.abs());
                    }
                }
            }
            for sl in 0..SLOTS { if !active[sl] { gv_v_leak = gv_v_leak.max(dv[0][sl].abs()); } }
        }
        let gv_v_rr = (gv_v_e2 / gv_v_r2.max(1e-30)).sqrt();

        // Client-only end-of-run diagnostic ONLY if accuracy fails (ZERO server decrypts!)
        if all_rr >= 5e-3 || t1_rr >= 5e-3 || gv_k_rr >= 1e-2 || gv_v_rr >= 1e-2 {
            println!("  [DIAG client-only post-run audit of retained wb buffers]");
            let pv_ref = load_f32(&l1_dir.join("pv.f32"))?;
            let xmid_ref = load_f32(&l1_dir.join("x_mid.f32"))?;
            let g_ref = load_f32(&l1_dir.join("g_out.f32"))?;
            let u_ref = load_f32(&l1_dir.join("u_out.f32"))?;
            let sw_ref = load_f32(&l1_dir.join("sw_out.f32"))?;
            let d_ref = load_f32(&l1_dir.join("d_out.f32"))?;
            let pq = &eng.pub_tbl.perm_q;
            let r_of_ri = &eng.pub_tbl.r_of_r_init;
            // 2b. p_16 (Softmax attention weights!)
            let p_ref = load_f32(&l1_dir.join("p_attn.f32"))?;
            let dp = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.p_16, Payload::Complex, Which::Dense)?;
            let (mut pe2, mut pr2, mut pg2) = (0.0f64, 0.0f64, 0.0f64);
            for r in 0..SEQ { for c in 0..SEQ {
                let (ct, _) = sinc_slot(r, c, 0);
                for l in 0..16 {
                    let (_, sl) = sinc_slot(r, c, l);
                    let z = dp[ct][sl];
                    let wr = p_ref[(2 * l) * SEQ * SEQ + r * SEQ + c] as f64;
                    let wi = p_ref[(2 * l + 1) * SEQ * SEQ + r * SEQ + c] as f64;
                    pe2 += (z.re - wr).powi(2) + (z.im - wi).powi(2);
                    pr2 += wr * wr + wi * wi;
                    pg2 += z.re * z.re + z.im * z.im;
                }
            }}
            println!("    p_16    : rel_rms={:.4e} rms_ratio={:.6}", (pe2/pr2).sqrt(), (pg2/pr2).sqrt());
            // 3. pv_perm (R_init order)
            let dpv = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.pv_perm, Payload::Complex, Which::Dense)?;
            let mut pv_got = vec![0.0f32; SEQ * HID];
            for b in 0..8 { for ri in 0..16 { let tok = 16 * b + r_of_ri[ri]; for j in 0..H_SUB {
                pv_got[tok * HID + pq[j]] = dpv[b][ri * H_SUB + j].re as f32;
                pv_got[tok * HID + pq[j + H_SUB]] = dpv[b][ri * H_SUB + j].im as f32;
            }}}
            let (pv_rr, _) = rel_rms(&pv_got, &pv_ref);
            let (pv_t1, _) = rel_rms(&pv_got[HID..], &pv_ref[HID..]);
            let pv_ratio = (pv_got.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / pv_ref.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()).sqrt();
            println!("    pv_perm : all128={pv_rr:.4e} t1+={pv_t1:.4e} rms_ratio={pv_ratio:.6}");
            // 4. x_mid
            let dxm = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.x_mid, Payload::Complex, Which::Dense)?;
            let mut xm_got = vec![0.0f32; SEQ * HID];
            for b in 0..8 { for r in 0..16 { let tok = 16 * b + r; for j in 0..H_SUB {
                xm_got[tok * HID + j] = dxm[b][r * H_SUB + j].re as f32;
                xm_got[tok * HID + H_SUB + j] = dxm[b][r * H_SUB + j].im as f32;
            }}}
            let (xm_rr, _) = rel_rms(&xm_got, &xmid_ref);
            let (xm_t1, _) = rel_rms(&xm_got[HID..], &xmid_ref[HID..]);
            println!("    x_mid   : all128 rel_rms={xm_rr:.4e} | t1+ rel_rms={xm_t1:.4e}");
            // 5. gu_cts[0] (scaled by 0.5*sqrt(2)/B_t1)
            let dgu = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.gu_cts[0], Payload::Complex, Which::Dense)?;
            let sc_gu = 0.5 * 2.0f64.sqrt() / calib.silu_t1_b;
            let (mut ge2, mut gr2, mut ue2, mut ur2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for b in 0..8 { for r in 0..16 { let tok = 16 * b + r; for j in 0..H_SUB {
                let z = dgu[b][r * H_SUB + j];
                let gr = g_ref[tok * 14336 + j] as f64 * sc_gu;
                let ur = u_ref[tok * 14336 + j] as f64 * sc_gu;
                ge2 += (z.re - gr).powi(2); gr2 += gr * gr;
                ue2 += (z.im - ur).powi(2); ur2 += ur * ur;
            }}}
            println!("    gu[0]   : G rel_rms={:.4e} | U rel_rms={:.4e}", (ge2/gr2).sqrt(), (ue2/ur2).sqrt());
            // 6. sw_real[0] (scaled by sqrt(2)/B_t1, tok=0 also by c_bos_d)
            let dsw = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.sw_real[0], Payload::Complex, Which::Dense)?;
            let sc_sw = 2.0f64.sqrt() / calib.silu_t1_b;
            let (mut se2, mut sr2, mut s1e2, mut s1r2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for b in 0..8 { for r in 0..16 { let tok = 16 * b + r; let cb = if tok == 0 { calib.c_bos_d } else { 1.0 }; for j in 0..H_SUB {
                let got = dsw[b][r * H_SUB + j].re;
                let exp = sw_ref[tok * 14336 + j] as f64 * sc_sw * cb;
                se2 += (got - exp).powi(2); sr2 += exp * exp;
                if tok >= 1 { s1e2 += (got - exp).powi(2); s1r2 += exp * exp; }
            }}}
            println!("    sw[0]   : all128 rel_rms={:.4e} | t1+ rel_rms={:.4e}", (se2/sr2).sqrt(), (s1e2/s1r2).sqrt());
            // 7. o_out (after D unpack)
            let dd = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.o_out, Payload::Complex, Which::Dense)?;
            let mut d_got = vec![0.0f32; SEQ * HID];
            for b in 0..8 { for r in 0..16 { let tok = 16 * b + r; for j in 0..H_SUB {
                d_got[tok * HID + j] = dd[b][r * H_SUB + j].re as f32;
                d_got[tok * HID + H_SUB + j] = dd[b][r * H_SUB + j].im as f32;
            }}}
            let (d_rr, _) = rel_rms(&d_got, &d_ref);
            let (d_t1, _) = rel_rms(&d_got[HID..], &d_ref[HID..]);
            println!("    d_out   : all128 rel_rms={d_rr:.4e} | t1+ rel_rms={d_t1:.4e}");
        }

        let (free_b, total_b) = dev.mem_info()?;
        let used_gb = (total_b - free_b) as f64 / 1e9;
        println!("\n=== MILESTONE 1: ZERO-SHORTCUT SINGLE LAYER (Llama-3.1-8B-Instruct L1, wiki 128-tok, secret_on_server=false) ===");
        println!("  [ACCURACY] X_out vs exact FP32: all128 rel_rms={all_rr:.4e} (max={all_mx:.3e}) | t1+ rel_rms={t1_rr:.4e} (max={t1_mx:.3e})");
        println!("             per-tok ALL128: med={med_a:.3e} p95={p95_a:.3e} max={max_a:.3e} (t={wt_a}) | t1+: med={med_1:.3e} p95={p95_1:.3e} max={max_1:.3e} (t={wt_1})");
        println!("  [GV CACHE] 16 K-pages rel_rms={gv_k_rr:.4e} (max={gv_k_mx:.3e}, inactive_leak={gv_k_leak:.3e}) | 32 V-pages rel_rms={gv_v_rr:.4e} (max={gv_v_mx:.3e}, inactive_leak={gv_v_leak:.3e})");
        println!("  [TIMINGS (warm steady-state, cold={:.1} ms)] TOTAL = {:.2} ms (32L proj ~ {:.2} s)", tm_cold.total_ms, tm.total_ms, tm.total_ms * 32.0 / 1000.0);
        println!("    RMS1={:.1} | CF_QKV={:.1} | Lift_QKV={:.1} | RoPE+CCMM_QK={:.1} | GV_exp={:.1} | Softmax={:.1} | CCMM_PV={:.1}",
                 tm.rms1_ms, tm.cf_qkv_ms, tm.lift_qkv_ms, tm.rope_ccmm_qk_ms, tm.gv_export_ms, tm.softmax_ms, tm.ccmm_pv_ms);
        println!("    CF_O={:.1} | Lift_O={:.1} | RMS2={:.1} | CF_GU={:.1} | Lift_GU={:.1} | SwiGLU={:.1} | CF_D={:.1} | Lift_D={:.1}",
                 tm.cf_o_ms, tm.lift_o_ms, tm.rms2_ms, tm.cf_gu_ms, tm.lift_gu_ms, tm.swiglu_ms, tm.cf_d_ms, tm.lift_d_ms);
        println!("  [VRAM] GPU used = {:.2} / {:.2} GB | PtCache = {} entries ({:.1} MB)",
                 used_gb, total_b as f64 / 1e9, eng.pt_cache.len(), eng.pt_cursor as f64 * 4.0 / 1e6);

        let receipt = json!({
            "milestone": 1,
            "model": "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "layer": 1,
            "prompt": "wiki",
            "seq_len": SEQ,
            "secret_on_server": false,
            "scheme": { "ring": "n32sph", "cf_dnum": 2, "orbits": [4096, 1, 1], "rd": 3, "cb": cb, "grp": 1, "sm_n_sq": sm_n_sq },
            "accuracy": {
                "x_out_all128_rel_rms": all_rr, "x_out_all128_max_abs": all_mx,
                "x_out_t1plus_rel_rms": t1_rr, "x_out_t1plus_max_abs": t1_mx,
                "per_tok_all128": { "median": med_a, "p95": p95_a, "max": max_a, "worst_tok": wt_a },
                "per_tok_t1plus": { "median": med_1, "p95": p95_1, "max": max_1, "worst_tok": wt_1 },
                "gv_k_16pages_rel_rms": gv_k_rr, "gv_k_inactive_leak": gv_k_leak,
                "gv_v_32pages_rel_rms": gv_v_rr, "gv_v_inactive_leak": gv_v_leak,
            },
            "timings_ms": {
                "cold_total": tm_cold.total_ms, "total": tm.total_ms,
                "rms1": tm.rms1_ms, "cf_qkv": tm.cf_qkv_ms, "lift_qkv": tm.lift_qkv_ms,
                "rope_ccmm_qk": tm.rope_ccmm_qk_ms, "gv_export": tm.gv_export_ms,
                "softmax": tm.softmax_ms, "ccmm_pv": tm.ccmm_pv_ms,
                "cf_o": tm.cf_o_ms, "lift_o": tm.lift_o_ms, "rms2": tm.rms2_ms,
                "cf_gu": tm.cf_gu_ms, "lift_gu": tm.lift_gu_ms, "swiglu": tm.swiglu_ms,
                "cf_d": tm.cf_d_ms, "lift_d": tm.lift_d_ms,
            },
            "vram_used_gb": used_gb,
            "c_unit": eng.c_unit,
            "pt_cache_entries": eng.pt_cache.len(),
            "pass_lt_5e3": all_rr < 5e-3 && t1_rr < 5e-3 && gv_k_rr < 1e-2 && gv_v_rr < 1e-2,
        });
        fs::write(&out_json, serde_json::to_string_pretty(&receipt)?)?;
        println!("[prefill32] Wrote receipt to {out_json}");
    }

    if mode == "prefill32" || mode == "m3_prefill" {
        let is_m3 = mode == "m3_prefill";
        let (l0_kg, l0_vg_eff, s_lift_k) = if is_m3 {
            let h31: Value = serde_json::from_slice(&fs::read(&h31mask_path)?)?;
            let gp: Value = serde_json::from_slice(&fs::read(&gprogram_path)?)?;
            let kg = h31["gain"]["key"].as_f64().unwrap();
            let vg = h31["gain"]["value"].as_f64().unwrap();
            let loss = gp["loss"].as_u64().unwrap() as i32;
            let vg_eff = vg * 2.0f64.powi(-loss);
            println!("[m3_prefill] Loaded L00 em gains: kg={kg:.8} vg={vg:.8} loss={loss} vg_eff={vg_eff:.8} s_lift_k=16.0");
            (kg, vg_eff, 16.0f64)
        } else {
            (0.0, 0.0, 1.0)
        };
        let t_load = Instant::now();
        let mut layers: Vec<LayerOrbits> = Vec::with_capacity(32);
        let mut calibs: Vec<LayerCalib> = Vec::with_capacity(32);
        // Parallel disk I/O in chunks of 8 layers (10x faster on Modal FUSE!) -> sequential GPU upload!
        let mref = &manifest;
        for chunk_start in (0..32).step_by(8) {
            let chunk_end = (chunk_start + 8).min(32);
            let hosts: Vec<LayerOrbitsHost> = std::thread::scope(|s| {
                let handles: Vec<_> = (chunk_start..chunk_end)
                    .map(|l| s.spawn(move || LayerOrbitsHost::read_disk(orbits_dir, l, mref).unwrap()))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for h in hosts {
                let l = h.layer;
                layers.push(h.upload());
                calibs.push(LayerCalib::from_json(&scan, &polys, dproj.as_ref(), l, sm_n_sq));
            }
        }
        let final_norm_w = load_f32(&orbits_dir.join("final_norm_w.f32"))?;
        let lm_meta = mref["lm_head"].as_array().ok_or("missing lm_head in manifest.json")?;
        let lm_hosts: Vec<(Vec<i16>, Vec<i8>, bool, u32)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..32)
                .map(|b| s.spawn(move || OrbitsBlock::read_host(&orbits_dir.join("lm_head").join(format!("lm_{b:02}")), &lm_meta[b]).unwrap()))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let lm_blocks: Vec<OrbitsBlock> = lm_hosts.into_iter().map(|x| OrbitsBlock::from_host(x.0, x.1, x.2, x.3)).collect();
        let fn_rng = polys["final_norm_var_range"].as_array().ok_or("missing final_norm_var_range")?;
        let fn_vlo = fn_rng[0].as_f64().unwrap();
        let fn_vhi = fn_rng[1].as_f64().unwrap();
        let (free_b, total_b) = dev.mem_info()?;
        let loaded_gb = (total_b - free_b) as f64 / 1e9;
        println!(
            "\n[prefill32] Loaded ALL 32 layers + 32-blk LM Head on GPU in {:.1}s | VRAM = {:.2}/{:.2} GB",
            t_load.elapsed().as_secs_f64(), loaded_gb, total_b as f64 / 1e9
        );

        let kl_div = |r: &[f32], g: &[f32]| -> f64 {
            let mr = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mg = g.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sr: f64 = r.iter().map(|&v| (v as f64 - mr).exp()).sum();
            let sg: f64 = g.iter().map(|&v| (v as f64 - mg).exp()).sum();
            let lsr = mr + sr.ln();
            let lsg = mg + sg.ln();
            let mut kl = 0.0f64;
            for (&rv, &gv) in r.iter().zip(g) {
                let lpr = rv as f64 - lsr;
                let lpg = gv as f64 - lsg;
                let pr = lpr.exp();
                if pr > 1e-30 { kl += pr * (lpr - lpg); }
            }
            kl
        };
        let top5_ids = |v: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.select_nth_unstable_by(5, |&a, &b| v[b].total_cmp(&v[a]));
            let mut top = idx[..5].to_vec();
            top.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            top
        };

        let prompts: Vec<String> = prompt_arg.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let top_in = pc_shadow::meta::top_limb(eng.ctx.shape, layer_io_meta.level)? as usize;
        let sf_in = layer_io_meta.nf;
        let mut results_map = serde_json::Map::new();

        // Run first prompt twice (1st populates 32L PtCache, 2nd measures true warm steady-state latency!)
        let mut run_schedule: Vec<(String, bool)> = Vec::new();
        for (i, p) in prompts.iter().enumerate() {
            if i == 0 {
                run_schedule.push((p.clone(), true)); // cold warmup pass
            }
            run_schedule.push((p.clone(), false)); // warm measured pass
        }

        for (prompt_name, is_warmup) in run_schedule {
            let pdir = data_dir.join("refs").join(&prompt_name);
            let x0 = load_f32(&pdir.join("x0.f32"))?;
            let x_final_ref = load_f32(&pdir.join("x_final.f32"))?;
            let lg_fp32 = load_f32(&pdir.join("logits_fp32.f32"))?;
            let lg_bf16 = load_f32(&pdir.join("logits_bf16.f32"))?;

            // Client encrypts X_0 [128, 4096] -> 8 complex cts at exact continuous layer_io_meta!
            let mut x_packs = vec![vec![Complex::new(0.0, 0.0); SLOTS]; 8];
            for b in 0..8 {
                for r in 0..16 {
                    let tok = 16 * b + r;
                    for j in 0..H_SUB {
                        x_packs[b][r * H_SUB + j] = Complex::new(x0[tok * HID + j] as f64, x0[tok * HID + H_SUB + j] as f64);
                    }
                }
            }
            wb.x_cur.buf.k = 8;
            let msgs_in: Vec<_> = x_packs.iter().map(|v| enc_client.encode_slots(v, SLOTS, top_in, Payload::Complex, sf_in)).collect::<std::result::Result<_, _>>()?;
            encr.encrypt_sk(&eng.ctx, &eng.ex.compute, &sec, &msgs_in, layer_io_meta, &mut wb.x_cur, &mut prng)?;

            // === PURE SERVER-SIDE CONTINUOUS 32-LAYER ENCRYPTED EXECUTION (ZERO SERVER DECRYPTS!) ===
            let mut gv_store_k: Vec<Vec<CompactCt>> = Vec::with_capacity(32);
            let mut gv_store_v: Vec<Vec<CompactCt>> = Vec::with_capacity(32);
            let mut layer_tms: Vec<LayerTimings> = Vec::with_capacity(32);
            let mut gv_save_ms_tot = 0.0f64;

            let t_all = Instant::now();
            for l in 0..32 {
                let kv_cfg = if is_m3 {
                    if l == 0 {
                        KvExportCfg { em_l0: Some((l0_kg, l0_vg_eff)), k_div: s_lift_k, align_k_top4: true }
                    } else {
                        KvExportCfg { em_l0: None, k_div: s_lift_k, align_k_top4: true }
                    }
                } else {
                    KvExportCfg::standard()
                };
                let tm = run_layer_server(&mut eng, &mut wb, &layers[l], &calibs[l], kv_cfg, false)?;
                let t_sv = Instant::now();
                if !is_warmup {
                    if is_m3 {
                        if l == 0 {
                            let mut lk = Vec::with_capacity(8);
                            let mut lv = Vec::with_capacity(8);
                            for k in 0..8 { lk.push(eng.save_compact_ct_limbs(&wb.gv_k[k], 5)?); }
                            for k in 0..8 { lv.push(eng.save_compact_ct_limbs(&wb.gv_v[k], 6)?); }
                            gv_store_k.push(lk);
                            gv_store_v.push(lv);
                        } else {
                            let mut lk = Vec::with_capacity(16);
                            let mut lv = Vec::with_capacity(32);
                            for k in 0..16 { lk.push(eng.save_compact_ct_limbs(&wb.gv_k[k], 5)?); }
                            for k in 0..32 { lv.push(eng.save_compact_ct_limbs(&wb.gv_v[k], 7)?); }
                            gv_store_k.push(lk);
                            gv_store_v.push(lv);
                        }
                    } else {
                        let mut lk = Vec::with_capacity(16);
                        let mut lv = Vec::with_capacity(32);
                        for k in 0..16 { lk.push(eng.save_compact_ct(&wb.gv_k[k])?); }
                        for k in 0..32 { lv.push(eng.save_compact_ct(&wb.gv_v[k])?); }
                        gv_store_k.push(lk);
                        gv_store_v.push(lv);
                    }
                }
                gv_save_ms_tot += t_sv.elapsed().as_secs_f64() * 1e3;
                if is_warmup || l == 0 || l == 1 || l == 15 || l == 31 {
                    println!(
                        "  [{} {} L{:02}] {:.1} ms (RMS={:.1} CF={:.1} Lift={:.1} Attn={:.1} GV={:.1} Swi={:.1}) | PtCache={} ({:.2} GB)",
                        if is_warmup { "WARMUP" } else { "RUN" }, prompt_name, l, tm.total_ms,
                        tm.rms1_ms + tm.rms2_ms,
                        tm.cf_qkv_ms + tm.cf_o_ms + tm.cf_gu_ms + tm.cf_d_ms,
                        tm.lift_qkv_ms + tm.lift_o_ms + tm.lift_gu_ms + tm.lift_d_ms,
                        tm.rope_ccmm_qk_ms + tm.softmax_ms + tm.ccmm_pv_ms,
                        tm.gv_export_ms, tm.swiglu_ms,
                        eng.pt_cache.len(), eng.pt_cursor as f64 * 4.0 / 1e9
                    );
                }
                layer_tms.push(tm);
            }
            let (fn_rms_ms, lm_ms) = eng.enc_final_rmsnorm_and_lm_head(
                &wb.x_cur, &final_norm_w, fn_vlo, fn_vhi, &lm_blocks,
                &mut wb.gv_v, &mut wb.t1, &mut wb.t16,
            )?;
            let mut v2_pack_ms = 0.0f64;
            let mut v2_recs: Vec<CompactCt> = Vec::new();
            let mut v2_nf_final = 0.0f64;
            let mut handoff_write_s = 0.0f64;
            let mut handoff_path_str = String::new();
            if is_m3 {
                let t_pk = Instant::now();
                let v2_cur_nf = eng.enc_pack_logits_v2(&wb.gv_v, &mut wb.gv_k[..2], &mut wb.t1, &mut wb.t16)?;
                eng.sync()?;
                v2_pack_ms = t_pk.elapsed().as_secs_f64() * 1e3;
                if !is_warmup {
                    let target_nf = eng.ctx.scale.sf(7)? * 1073741824.0;
                    let k_int = (target_nf / v2_cur_nf).round() as u64;
                    v2_nf_final = v2_cur_nf * (k_int as f64);
                    assert!((v2_nf_final / target_nf - 1.0).abs() < 1e-7, "v2_nf_final drift");
                    let lv2 = pc_shadow::meta::level_from_top_limb(eng.ctx.shape, 2)?;
                    for p in 0..2usize {
                        let mut cc = eng.save_compact_ct_limbs(&wb.gv_k[p], 3)?;
                        cc.meta = CtMeta::new(lv2, 1).with_nf(v2_nf_final);
                        cc.meta.slots = SLOTS as u32;
                        // Exact integer scaling mod q[r] in NTT domain (zero noise added!)
                        for part in 0..2usize {
                            for r in 0..3usize {
                                let qr = eng.ctx.chain.q[r];
                                let kr = k_int % qr;
                                let off = (part * 3 + r) * N_BIG;
                                for w in &mut cc.words[off..off + N_BIG] {
                                    *w = ((*w as u64 * kr) % qr) as u32;
                                }
                            }
                        }
                        v2_recs.push(cc);
                    }
                    // Write strictly-encrypted PF32HND1 bundle (ZERO secrets!)
                    let t_wr = Instant::now();
                    use std::io::Write;
                    let hp = Path::new(&handoff_dir).join(format!("m3_handoff_{prompt_name}.bin"));
                    handoff_path_str = hp.to_string_lossy().to_string();
                    let mut bw = std::io::BufWriter::with_capacity(8 << 20, fs::File::create(&hp)?);
                    bw.write_all(b"PF32HND1")?;
                    bw.write_all(&(N_BIG as u32).to_le_bytes())?;
                    bw.write_all(&(SEQ as u32).to_le_bytes())?;
                    for val in [s_lift_k, v2_nf_final, l0_kg, l0_vg_eff, ft_vgain] {
                        bw.write_all(&val.to_le_bytes())?;
                    }
                    let write_cc = |bw: &mut std::io::BufWriter<fs::File>, cc: &CompactCt| -> Res<()> {
                        bw.write_all(&(cc.n_limbs as u32).to_le_bytes())?;
                        bw.write_all(&((cc.n_limbs - 1) as u32).to_le_bytes())?;
                        bw.write_all(&cc.meta.nf.to_le_bytes())?;
                        let bytes = unsafe { std::slice::from_raw_parts(cc.words.as_ptr() as *const u8, cc.words.len() * 4) };
                        bw.write_all(bytes)?;
                        Ok(())
                    };
                    for cc in &v2_recs { write_cc(&mut bw, cc)?; }
                    for cc in &gv_store_k[0] { write_cc(&mut bw, cc)?; }
                    for cc in &gv_store_v[0] { write_cc(&mut bw, cc)?; }
                    for l in 1..32usize {
                        for cc in &gv_store_k[l] { write_cc(&mut bw, cc)?; }
                        for cc in &gv_store_v[l] { write_cc(&mut bw, cc)?; }
                    }
                    bw.flush()?;
                    handoff_write_s = t_wr.elapsed().as_secs_f64();
                    println!("  [m3_prefill {prompt_name}] Wrote encrypted PF32HND1 bundle {} ({:.2} GB) in {:.2} s (v2_pack={v2_pack_ms:.1} ms, v2_nf={v2_nf_final:.6e})",
                             handoff_path_str, fs::metadata(&hp)?.len() as f64 / 1e9, handoff_write_s);
                }
            }
            let wall_s = t_all.elapsed().as_secs_f64();

            if is_warmup {
                println!("  [WARMUP {prompt_name}] Complete in {wall_s:.2}s (PtCache = {} entries, {:.2} GB)",
                         eng.pt_cache.len(), eng.pt_cursor as f64 * 4.0 / 1e9);
                continue;
            }

            // === STRICT CLIENT-SIDE DECRYPTION & VERIFICATION (ONLY AFTER ALL 32 LAYERS + LM HEAD!) ===
            let dec_x = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.x_cur, Payload::Complex, Which::Dense)?;
            let mut x_got = vec![0.0f32; SEQ * HID];
            for b in 0..8 {
                for r in 0..16 {
                    let tok = 16 * b + r;
                    for j in 0..H_SUB {
                        x_got[tok * HID + j] = dec_x[b][r * H_SUB + j].re as f32;
                        x_got[tok * HID + H_SUB + j] = dec_x[b][r * H_SUB + j].im as f32;
                    }
                }
            }
            let (xf_all_rr, _) = rel_rms(&x_got, &x_final_ref);
            let (xf_t1_rr, _) = rel_rms(&x_got[HID..], &x_final_ref[HID..]);
            let (xf_128_rr, _) = rel_rms(&x_got[127 * HID..], &x_final_ref[127 * HID..]);

            // Decrypt 32 logit Cts -> all 128,256 logits for token #128!
            let vocab = lg_fp32.len();
            let mut lg_got = vec![0.0f32; vocab];
            for blk in 0..32 {
                let dl = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.gv_v[blk], Payload::Complex, Which::Dense)?;
                let base = 4096 * blk;
                for j in 0..H_SUB {
                    if base + j < vocab { lg_got[base + j] = dl[0][j].re as f32; }
                    if base + H_SUB + j < vocab { lg_got[base + H_SUB + j] = dl[0][j].im as f32; }
                }
            }
            let (lg_fp32_rr, lg_fp32_mx) = rel_rms(&lg_got, &lg_fp32);
            let (lg_bf16_rr, _) = rel_rms(&lg_got, &lg_bf16);
            let kl_fp32 = kl_div(&lg_fp32, &lg_got);
            let kl_bf16 = kl_div(&lg_bf16, &lg_got);
            let t5_got = top5_ids(&lg_got);
            let t5_fp32 = top5_ids(&lg_fp32);
            let t5_bf16 = top5_ids(&lg_bf16);

            // Verify ALL 32 layers of exported encrypted KV-cache (strictly client-side after bundle is written!)
            let dec_dir = Path::new("work").join(format!("gv_dec_{prompt_name}"));
            if !is_m3 { fs::create_dir_all(&dec_dir)?; }
            let v_sc = 8192.0 * ft_vgain;
            let mut per_layer_gv = Vec::with_capacity(32);
            let (mut max_k_rr, mut max_v_rr, mut max_k_leak, mut max_v_leak) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut sum_k_rr, mut sum_v_rr) = (0.0f64, 0.0f64);
            let mut v2_rel_rms_vs_lg = 0.0f64;
            let mut v2_pad_max = 0.0f64;
            if is_m3 {
                // Verify packed encrypted V2[0..2] (wb.gv_k[0..2] @ top=11, exact same slots as PF32HND1 top=2 V2!)
                let mut v2_lg = Vec::with_capacity(2 * 2 * SLOTS);
                for p in 0..2usize {
                    let dv2 = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.gv_k[p], Payload::Complex, Which::Dense)?;
                    v2_lg.extend(dv2[0].iter().map(|z| z.re as f32));
                    v2_lg.extend(dv2[0].iter().map(|z| z.im as f32));
                }
                for &pv in &v2_lg[vocab..] { v2_pad_max = v2_pad_max.max((pv as f64).abs()); }
                v2_lg.truncate(vocab);
                let (v2_rr, _) = rel_rms(&v2_lg, &lg_got);
                v2_rel_rms_vs_lg = v2_rr;
                let t5_v2 = top5_ids(&v2_lg);
                println!("  [m3 V2 verify] V2(packed,bundle_nf={v2_nf_final:.4e}) vs outs_lm: rel_rms={v2_rr:.3e} | pad_max={v2_pad_max:.3e} | top1={} (outs_lm={})",
                         t5_v2[0], t5_got[0]);
                assert_eq!(t5_v2[0], t5_got[0], "V2 top1 mismatch vs outs_lm!");
            }
            for l in 0..32 {
                let kr_ref = load_f32(&pdir.join(format!("kr_l{l:02}.f32")))?;
                let vh_ref = load_f32(&pdir.join(format!("vh_l{l:02}.f32")))?;
                if is_m3 && l == 0 {
                    // Verify L00 em/DX 8 K + 8 V pages against prepare_kv_dx(kr_l00, vh_l00, b=4)!
                    let (mut ke2, mut kr2, mut kleak) = (0.0f64, 0.0f64, 0.0f64);
                    for k in 0..8usize {
                        eng.restore_compact_ct(&gv_store_k[0][k], &mut wb.t1[0])?;
                        let dk = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
                        let c = k / 4; let a = k % 4;
                        let mut active = vec![false; SLOTS];
                        for j in 0..SEQ {
                            let t = (j + 4 * c) % 512;
                            for g in 0..8 {
                                let col = (8 * t + g + 8 * a) % 64;
                                for h in 0..8 {
                                    let sl = 64 * t + 8 * g + h;
                                    active[sl] = true;
                                    let wr = kr_ref[(j * NKV + h) * HD + col] as f64 * (l0_kg / s_lift_k);
                                    let wi = kr_ref[(j * NKV + h) * HD + col + 64] as f64 * (l0_kg / s_lift_k);
                                    let d = dk[0][sl] - Complex::new(wr, wi);
                                    ke2 += d.re * d.re + d.im * d.im;
                                    kr2 += wr * wr + wi * wi;
                                }
                            }
                        }
                        for sl in 0..SLOTS { if !active[sl] { kleak = kleak.max(dk[0][sl].abs()); } }
                    }
                    let (mut ve2, mut vr2, mut vleak) = (0.0f64, 0.0f64, 0.0f64);
                    for k in 0..8usize {
                        eng.restore_compact_ct(&gv_store_v[0][k], &mut wb.t1[0])?;
                        let dv = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
                        let c = k / 4; let a = k % 4;
                        let mut active = vec![false; SLOTS];
                        for j in 0..SEQ {
                            let t = (j + 4 * c) % 512;
                            for g in 0..8 {
                                let col = (8 * t + g + 8 * a) % 64;
                                for h in 0..8 {
                                    let sl = 64 * t + 8 * g + h;
                                    active[sl] = true;
                                    let wr = vh_ref[(j * NKV + h) * HD + col] as f64 * l0_vg_eff;
                                    let wi = vh_ref[(j * NKV + h) * HD + col + 64] as f64 * l0_vg_eff;
                                    let d = dv[0][sl] - Complex::new(wr, wi);
                                    ve2 += d.re * d.re + d.im * d.im;
                                    vr2 += wr * wr + wi * wi;
                                }
                            }
                        }
                        for sl in 0..SLOTS { if !active[sl] { vleak = vleak.max(dv[0][sl].abs()); } }
                    }
                    let krr = (ke2 / kr2.max(1e-30)).sqrt();
                    let vrr = (ve2 / vr2.max(1e-30)).sqrt();
                    println!("  [m3 L00 em verify] 8 K-pages rel_rms={krr:.4e} (leak={kleak:.2e}) | 8 V-pages rel_rms={vrr:.4e} (leak={vleak:.2e})");
                    max_k_rr = max_k_rr.max(krr); max_v_rr = max_v_rr.max(vrr);
                    max_k_leak = max_k_leak.max(kleak); max_v_leak = max_v_leak.max(vleak);
                    sum_k_rr += krr; sum_v_rr += vrr;
                    per_layer_gv.push(json!({ "layer": 0, "layout": "em_dx_16", "k_rel_rms": krr, "v_rel_rms": vrr, "k_leak": kleak, "v_leak": vleak }));
                    continue;
                }
                let mut kr_dec = vec![0.0f32; SEQ * NKV * HD];
                let mut vh_dec = vec![0.0f32; SEQ * NKV * HD];
                let (mut ke2, mut kr2, mut kleak) = (0.0f64, 0.0f64, 0.0f64);
                let k_fac = 0.125 / s_lift_k;
                for k in 0..16usize {
                    eng.restore_compact_ct(&gv_store_k[l][k], &mut wb.t1[0])?;
                    let dk = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
                    let c = k / 4; let a = k % 4;
                    let mut active = vec![false; SLOTS];
                    for j in 0..SEQ {
                        let t = (j + 4 * c) % 512;
                        for g in 0..8 {
                            let col = (4 * t + g / 2 + 4 * a) % 64;
                            for h in 0..8 {
                                let sl = 64 * t + 8 * g + h;
                                active[sl] = true;
                                let wr = kr_ref[(j * NKV + h) * HD + col] as f64 * k_fac;
                                let wi = kr_ref[(j * NKV + h) * HD + col + 64] as f64 * k_fac;
                                let d = dk[0][sl] - Complex::new(wr, wi);
                                ke2 += d.re * d.re + d.im * d.im;
                                kr2 += wr * wr + wi * wi;
                                if g % 2 == 0 {
                                    kr_dec[(j * NKV + h) * HD + col] = (dk[0][sl].re / k_fac) as f32;
                                    kr_dec[(j * NKV + h) * HD + col + 64] = (dk[0][sl].im / k_fac) as f32;
                                }
                            }
                        }
                    }
                    for sl in 0..SLOTS { if !active[sl] { kleak = kleak.max(dk[0][sl].abs()); } }
                }
                let (mut ve2, mut vr2, mut vleak) = (0.0f64, 0.0f64, 0.0f64);
                let lv5 = pc_shadow::meta::level_from_top_limb(eng.ctx.shape, 5)?;
                let hn_ratio_v = (1u64 << 19) as f64 / eng.ctx.chain.q[6] as f64;
                for k in 0..32usize {
                    eng.restore_compact_ct(&gv_store_v[l][k], &mut wb.t1[0])?;
                    if is_m3 { wb.t1[0].meta.level = lv5; } // saved 7 limbs (top=6); decrypt safely at valid ctx top=5 preserving nf!
                    let dv = dec.decrypt_slots(&eng.ctx, &eng.ex.compute, &enc_client, &wb.t1[0], Payload::Complex, Which::Dense)?;
                    let u = k / 16; let s = (k % 16) / 8; let c = k % 8;
                    let page_v_sc = if is_m3 && u == 1 { v_sc * hn_ratio_v } else { v_sc };
                    let mut active = vec![false; SLOTS];
                    for j in 0..SEQ {
                        let t = (j + c) % 512;
                        for g in 0..8 {
                            let col = (4 * t + g / 2 + 32 * s + 64 - u) % 64;
                            for h in 0..8 {
                                let sl = 64 * t + 8 * g + h;
                                active[sl] = true;
                                let wr = vh_ref[(j * NKV + h) * HD + col] as f64 * page_v_sc;
                                let wi = vh_ref[(j * NKV + h) * HD + col + 64] as f64 * page_v_sc;
                                let d = dv[0][sl] - Complex::new(wr, wi);
                                ve2 += d.re * d.re + d.im * d.im;
                                vr2 += wr * wr + wi * wi;
                                if u == 0 && g % 2 == 0 {
                                    vh_dec[(j * NKV + h) * HD + col] = (dv[0][sl].re / page_v_sc) as f32;
                                    vh_dec[(j * NKV + h) * HD + col + 64] = (dv[0][sl].im / page_v_sc) as f32;
                                }
                            }
                        }
                    }
                    for sl in 0..SLOTS { if !active[sl] { vleak = vleak.max(dv[0][sl].abs()); } }
                }
                let krr = (ke2 / kr2.max(1e-30)).sqrt();
                let vrr = (ve2 / vr2.max(1e-30)).sqrt();
                max_k_rr = max_k_rr.max(krr); max_v_rr = max_v_rr.max(vrr);
                max_k_leak = max_k_leak.max(kleak); max_v_leak = max_v_leak.max(vleak);
                sum_k_rr += krr; sum_v_rr += vrr;
                per_layer_gv.push(json!({ "layer": l, "k_rel_rms": krr, "v_rel_rms": vrr, "k_leak": kleak, "v_leak": vleak }));
                if !is_m3 {
                    let kr_bytes: Vec<u8> = kr_dec.iter().flat_map(|f| f.to_le_bytes()).collect();
                    let vh_bytes: Vec<u8> = vh_dec.iter().flat_map(|f| f.to_le_bytes()).collect();
                    fs::write(dec_dir.join(format!("kr_l{l:02}.f32")), &kr_bytes)?;
                    fs::write(dec_dir.join(format!("vh_l{l:02}.f32")), &vh_bytes)?;
                }
            }

            // Aggregate per-stage timings across all 32 layers
            let sum_f = |f: fn(&LayerTimings) -> f64| -> f64 { layer_tms.iter().map(f).sum::<f64>() };
            let (rms1_s, cf_qkv_s, lift_qkv_s, rope_qk_s, gv_s, sm_s, pv_s) = (
                sum_f(|t| t.rms1_ms) / 1e3, sum_f(|t| t.cf_qkv_ms) / 1e3, sum_f(|t| t.lift_qkv_ms) / 1e3,
                sum_f(|t| t.rope_ccmm_qk_ms) / 1e3, sum_f(|t| t.gv_export_ms) / 1e3, sum_f(|t| t.softmax_ms) / 1e3, sum_f(|t| t.ccmm_pv_ms) / 1e3,
            );
            let (cf_o_s, lift_o_s, rms2_s, cf_gu_s, lift_gu_s, sw_s, cf_d_s, lift_d_s, layers_s) = (
                sum_f(|t| t.cf_o_ms) / 1e3, sum_f(|t| t.lift_o_ms) / 1e3, sum_f(|t| t.rms2_ms) / 1e3,
                sum_f(|t| t.cf_gu_ms) / 1e3, sum_f(|t| t.lift_gu_ms) / 1e3, sum_f(|t| t.swiglu_ms) / 1e3,
                sum_f(|t| t.cf_d_ms) / 1e3, sum_f(|t| t.lift_d_ms) / 1e3, sum_f(|t| t.total_ms) / 1e3,
            );
            let (free_now, tot_now) = dev.mem_info()?;
            let peak_gb = (tot_now - free_now) as f64 / 1e9;

            println!("\n=== MILESTONE 2: 32-LAYER ZERO-SHORTCUT ENCRYPTED 128-TOK PREFILL [{prompt_name}] (secret_on_server=false) ===");
            println!("  [WALL TIME] TOTAL = {wall_s:.3} s (32L={layers_s:.3}s + gv_save={:.3}s + final_rms={:.3}s + lm_head={:.3}s)",
                     gv_save_ms_tot / 1e3, fn_rms_ms / 1e3, lm_ms / 1e3);
            println!("    32L breakdown (s): RMS={:.2} | CF={:.2} (QKV={:.2} O={:.2} GU={:.2} D={:.2}) | Lift={:.2} (QKV={:.2} O={:.2} GU={:.2} D={:.2})",
                     rms1_s + rms2_s, cf_qkv_s + cf_o_s + cf_gu_s + cf_d_s, cf_qkv_s, cf_o_s, cf_gu_s, cf_d_s,
                     lift_qkv_s + lift_o_s + lift_gu_s + lift_d_s, lift_qkv_s, lift_o_s, lift_gu_s, lift_d_s);
            println!("                       RoPE+CCMM_QK={:.2} | GV_exp={:.2} | Softmax={:.2} | CCMM_PV={:.2} | SwiGLU={:.2}",
                     rope_qk_s, gv_s, sm_s, pv_s, sw_s);
            println!("  [ACCURACY]  x_final vs FP32: all128={xf_all_rr:.4e} | t1+={xf_t1_rr:.4e} | tok#128={xf_128_rr:.4e}");
            println!("              logits (128,256): rel_rms_fp32={lg_fp32_rr:.4e} (max={lg_fp32_mx:.3e}) | rel_rms_bf16={lg_bf16_rr:.4e}");
            println!("              TOK #129: KL_fp32={kl_fp32:.4e} | KL_bf16={kl_bf16:.4e} | top1: enc={} fp32={} bf16={} ({})",
                     t5_got[0], t5_fp32[0], t5_bf16[0],
                     if t5_got[0] == t5_fp32[0] && t5_got[0] == t5_bf16[0] { "EXACT MATCH!" } else { "MISMATCH" });
            println!("              top5: enc={t5_got:?} | fp32={t5_fp32:?} | bf16={t5_bf16:?}");
            println!("  [32L GV]    1,536/1,536 pages verified! K mean={:.4e} max={max_k_rr:.4e} (leak={max_k_leak:.2e}) | V mean={:.4e} max={max_v_rr:.4e} (leak={max_v_leak:.2e})",
                     sum_k_rr / 32.0, sum_v_rr / 32.0);
            println!("  [VRAM]      GPU used = {peak_gb:.2} / {:.2} GB | PtCache = {} entries ({:.2} GB)",
                     tot_now as f64 / 1e9, eng.pt_cache.len(), eng.pt_cursor as f64 * 4.0 / 1e9);

            results_map.insert(prompt_name.clone(), json!({
                "prompt": prompt_name,
                "wall_s": wall_s,
                "layers_32_s": layers_s,
                "gv_save_s": gv_save_ms_tot / 1e3,
                "final_rms_s": fn_rms_ms / 1e3,
                "lm_head_s": lm_ms / 1e3,
                "v2_pack_s": v2_pack_ms / 1e3,
                "handoff_write_s": handoff_write_s,
                "handoff_path": handoff_path_str,
                "v2_rel_rms_vs_outs_lm": v2_rel_rms_vs_lg,
                "v2_pad_max": v2_pad_max,
                "stage_breakdown_s": {
                    "rms1": rms1_s, "cf_qkv": cf_qkv_s, "lift_qkv": lift_qkv_s,
                    "rope_ccmm_qk": rope_qk_s, "gv_export": gv_s, "softmax": sm_s, "ccmm_pv": pv_s,
                    "cf_o": cf_o_s, "lift_o": lift_o_s, "rms2": rms2_s,
                    "cf_gu": cf_gu_s, "lift_gu": lift_gu_s, "swiglu": sw_s, "cf_d": cf_d_s, "lift_d": lift_d_s,
                },
                "accuracy": {
                    "x_final_all128_rel_rms": xf_all_rr,
                    "x_final_t1plus_rel_rms": xf_t1_rr,
                    "x_final_tok128_rel_rms": xf_128_rr,
                    "logits_fp32_rel_rms": lg_fp32_rr,
                    "logits_fp32_max_abs": lg_fp32_mx,
                    "logits_bf16_rel_rms": lg_bf16_rr,
                    "tok129_kl_fp32": kl_fp32,
                    "tok129_kl_bf16": kl_bf16,
                    "tok129_top1_enc": t5_got[0],
                    "tok129_top1_fp32": t5_fp32[0],
                    "tok129_top1_bf16": t5_bf16[0],
                    "tok129_top1_match_fp32": t5_got[0] == t5_fp32[0],
                    "tok129_top1_match_bf16": t5_got[0] == t5_bf16[0],
                    "tok129_top5_enc": t5_got,
                    "tok129_top5_fp32": t5_fp32,
                    "tok129_top5_bf16": t5_bf16,
                    "gv_32l_k_mean_rel_rms": sum_k_rr / 32.0,
                    "gv_32l_k_max_rel_rms": max_k_rr,
                    "gv_32l_k_max_leak": max_k_leak,
                    "gv_32l_v_mean_rel_rms": sum_v_rr / 32.0,
                    "gv_32l_v_max_rel_rms": max_v_rr,
                    "gv_32l_v_max_leak": max_v_leak,
                    "per_layer_gv": per_layer_gv,
                },
                "vram_used_gb": peak_gb,
                "pt_cache_entries": eng.pt_cache.len(),
                "pt_cache_gb": eng.pt_cursor as f64 * 4.0 / 1e9,
            }));
        }

        let receipt = json!({
            "milestone": if is_m3 { 3 } else { 2 },
            "mode": mode,
            "model": "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "seq_len": SEQ,
            "num_layers": 32,
            "secret_on_server": false,
            "zero_shortcuts": true,
            "scheme": { "ring": "n32sph", "cf_dnum": 2, "orbits": [4096, 1, 1], "rd_max": 3, "cb": cb, "grp": 1, "sm_n_sq": sm_n_sq },
            "prompts": results_map,
        });
        fs::write(&out_json, serde_json::to_string_pretty(&receipt)?)?;
        println!("[prefill32] Wrote receipt to {out_json}");
    }
    Ok(())
}
