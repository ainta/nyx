#![recursion_limit = "512"]
#![allow(unused_imports, unused_variables, unused_mut, dead_code)]
//! Single-Process In-VRAM Joint `128-in (Batched Prefill) + 32-out (Non-Interactive Decode)` Server
//! on 1x NVIDIA B200 (`secret_on_server = false`, `0` disk handoff, `0` server decrypts, `0` client rounds).
//!
//! Architecture:
//!   1. Allocates persistent in-VRAM handoff slab `VramHandoff` (`9.285 GiB` `d_kv` + `3.00 MiB` `d_v2`).
//!   2. Phase 1 (`phase1_prefill::run_phase1`): runs continuous 32-layer batched 128-tok encrypted prefill
//!      + Final RMSNorm + 32-blk LM Head + V2 pack + batched K=16 complex K-page lifts + K=16 V conversion
//!      and copies all 1,504 KV pages + 2 V2 pages D2D into `VramHandoff`, then drops ALL Phase 1 GPU memory
//!      (arena, Orbits weights, CF bridge, cuBLASLt) -> VRAM drops from ~152 GB to ~10.5 GB!
//!   3. Phase 2 (`phase2_decode::run_phase2`): initializes `nisrvv3` decode engine in the EXACT SAME GPU process
//!      (without the redundant 9.285 GiB `cold` BOS copy -> ~167.9 GiB peak VRAM << 178.36 GiB!),
//!      captures all 36 CUDA graphs via 2-tok warmup, copies `VramHandoff -> caches[0..32]` & `giant/twin_giant`
//!      via `~2 ms` D2D `cudaMemcpyAsync`, and autonomously generates 32 tokens via `edges[3]` + `31 x jobs[0..31]`
//!      returning compact 57,188 B/tok 17-bit LWE ciphertexts (`0` client rounds).

use std::ffi::c_void;
use std::time::Instant;

pub mod phase1_prefill;
pub mod phase2_decode;

pub type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const N_BIG: usize = 65536;

extern "C" {
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
}

pub struct VramHandoff {
    pub prompt: String,
    pub v2_nf: f64,
    pub d_kv: *mut u32,
    pub d_kv_bytes: usize,
    pub kv_word_off: Vec<Vec<usize>>,
    pub kv_limbs: Vec<Vec<usize>>,
    pub d_v2: *mut u32,
    pub d_v2_bytes: usize,
}

impl VramHandoff {
    pub fn kv_width(ix: usize) -> usize {
        if ix == 31 { 16 } else { 48 }
    }
    pub fn kv_nq(ix: usize, k: usize) -> usize {
        match (ix == 31, k < if ix == 31 { 8 } else { 16 }) {
            (true, true) => 15,
            (true, false) => 6,
            (false, true) => 24,
            (false, false) => 7,
        }
    }
    pub fn allocate(prompt: String) -> Res<Self> {
        let mut kv_word_off = Vec::with_capacity(32);
        let mut kv_limbs = Vec::with_capacity(32);
        let mut cur_w = 0usize;
        for ix in 0..32 {
            let w = Self::kv_width(ix);
            let mut offs = Vec::with_capacity(w);
            let mut lms = Vec::with_capacity(w);
            for k in 0..w {
                let nq = Self::kv_nq(ix, k);
                offs.push(cur_w);
                lms.push(nq);
                cur_w += 2 * nq * N_BIG;
            }
            kv_word_off.push(offs);
            kv_limbs.push(lms);
        }
        let d_kv_bytes = cur_w * 4;
        assert_eq!(d_kv_bytes, (31 * (48 + 28) + 15 + 6) * 8 * 2 * N_BIG * 4);
        let d_v2_bytes = 2 * 2 * 3 * N_BIG * 4;
        let mut p_kv: *mut c_void = std::ptr::null_mut();
        let mut p_v2: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(cudaMalloc(&mut p_kv, d_kv_bytes), 0, "cudaMalloc d_kv (9.285 GiB) failed");
            assert_eq!(cudaMalloc(&mut p_v2, d_v2_bytes), 0, "cudaMalloc d_v2 (3 MiB) failed");
        }
        Ok(Self {
            prompt,
            v2_nf: 0.0,
            d_kv: p_kv as *mut u32,
            d_kv_bytes,
            kv_word_off,
            kv_limbs,
            d_v2: p_v2 as *mut u32,
            d_v2_bytes,
        })
    }
    pub fn kv_ptr(&self, ix: usize, k: usize) -> *mut u32 {
        unsafe { self.d_kv.add(self.kv_word_off[ix][k]) }
    }
    pub fn v2_ptr(&self, p: usize) -> *mut u32 {
        unsafe { self.d_v2.add(p * 2 * 3 * N_BIG) }
    }
}

impl Drop for VramHandoff {
    fn drop(&mut self) {
        unsafe {
            if !self.d_kv.is_null() {
                let _ = cudaFree(self.d_kv as *mut c_void);
                self.d_kv = std::ptr::null_mut();
            }
            if !self.d_v2.is_null() {
                let _ = cudaFree(self.d_v2 as *mut c_void);
                self.d_v2 = std::ptr::null_mut();
            }
        }
    }
}

fn gpu_used_gb() -> (f64, f64) {
    let (mut free_b, mut tot_b) = (0usize, 0usize);
    unsafe {
        let _ = cudaDeviceSynchronize();
        let _ = cudaMemGetInfo(&mut free_b, &mut tot_b);
    }
    ((tot_b - free_b) as f64 / 1e9, tot_b as f64 / 1e9)
}

fn main() -> Res<()> {
    let raw_args: Vec<String> = std::env::args().collect();
    let sep = raw_args.iter().position(|a| a == "--")
        .ok_or("usage: joint_server_m4 <phase1 args...> -- <phase2 args...>")?;
    let p1_args: Vec<String> = raw_args[..sep].to_vec();
    let p2_args: Vec<String> = raw_args[sep + 1..].to_vec();

    let t_all = Instant::now();
    println!("[joint_m4] === PHASE 1: Batched 32L Prefill + In-VRAM K-Lifts (same GPU process!) ===");
    let (handoff, _p1_receipt) = phase1_prefill::run_phase1(&p1_args)?;
    let (used_after_p1, tot_gb) = gpu_used_gb();
    println!(
        "[joint_m4] Phase 1 DROPPED & FREED! Residual VRAM = {:.2} / {:.2} GB (holds {:.3} GiB persistent d_kv + d_v2) | elapsed {:.1}s",
        used_after_p1,
        tot_gb,
        handoff.d_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t_all.elapsed().as_secs_f64()
    );

    println!("[joint_m4] === PHASE 2: Non-Interactive nisrvv3 Decode (in-VRAM D2D handoff, same GPU process!) ===");
    phase2_decode::run_phase2(&handoff, &p2_args)?;
    drop(handoff);
    println!("[joint_m4] Single-process joint 128-in + 32-out COMPLETE in {:.1}s!", t_all.elapsed().as_secs_f64());
    Ok(())
}
