"""Generate optimized non-interactive server source (ni_server_opt.rs) from ni_server.rs.

Does NOT overwrite ni_server.rs (archived nonint_e2e_v1 stays 100% intact).

Optimizations applied (Iteration 5.1 — 100% lossless w.r.t. HY1 v3 math):
  A. High-fidelity T1_GS=0 support (all 31 layers 8-stage GV+FO+HN+HS, runtime switch via T1_GS=0/1,
     linked against libt1hs_opt.so so original libt1hs.so stays untouched).
  B. Lossless HY1 v3 argmax acceleration:
     1. Replace stock slow a_route finishes (19 x 7.4 ms = 141 ms) and real lifts (12 x 9.0 ms = 108 ms)
        with the server's own T1EM_RESIDENT + ordered_bank! ec_lift path (landing at top=28, 14 levels!),
        using a dedicated a_spare register (NEVER touching decoder's `spare` so CUDA graphs stay pointer-safe!).
     2. Extend valid_tops to include 26 and 28 so fast_lift! provides 14 levels -> eliminates ALL 4
        pre-Stage-E lifts (12 real lifts -> 8 real lifts!).
     3. Optional NI_GM_FINISH=1 uses gm_even (raise_drop=5, 41 rows, top=18) for finishes that never drag
        down high-level vector registers (mean, low-level wide_norm, quarter mask).
     4. Gate internal timing sync!() calls behind NI_PROF=1 (removes ~60 host/GPU stalls per argmax).
"""
from pathlib import Path

def rep(s, a, b, cnt=1):
    got = s.count(a)
    assert got == cnt, f"expected {cnt} occurrences, got {got} for:\n{a[:160]}"
    return s.replace(a, b)

import sys
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
s = (p / "ni_server.rs").read_text()

# ── Pillar A: runtime T1_GS=0 support + libt1hs_opt ──────────────────────────────────────────────────────
s = rep(s, '#[link(name="t1hs")]', '#[link(name="t1hs_opt")]', cnt=2)

# Parse use_gs right after `let count=32usize;`
s = rep(s, "    let count=32usize;\n", """    let count=32usize;
    let use_gs=std::env::var("T1_GS").map(|v|v!="0").unwrap_or(true);
    println!("[ni-opt] T1_GS active = {use_gs}");
""")

# history_layout & history_bytes
s = rep(
    s,
    "        let nq=match(ix==31,k<if ix==31{8}else{16}){(true,true)=>15,(true,false)=>6,(false,true)=>if ix>=4{23}else{24},(false,false)=>7};\n",
    "        let nq=match(ix==31,k<if ix==31{8}else{16}){(true,true)=>15,(true,false)=>6,(false,true)=>if use_gs&&ix>=4{23}else{24},(false,false)=>7};\n",
)
s = rep(
    s,
    "    assert_eq!(history_bytes,(31*(48+28)+15+6-27*2)*8*2*65536*4);\n",
    "    assert_eq!(history_bytes,(31*(48+28)+15+6-if use_gs{27*2}else{0})*8*2*65536*4);\n",
)

# ft_gain loop for layers 4..31
s = rep(
    s,
    "    for j in 4..31{\n        let row=&gs_common[\"layers\"][j.to_string()];",
    "    if use_gs{for j in 4..31{\n        let row=&gs_common[\"layers\"][j.to_string()];",
)
s = rep(
    s,
    "        assert!(gs_factors[j].0>0&&gs_factors[j].0<131072&&gs_factors[j].1>0&&gs_factors[j].1<131072&&ft_gain[j]==gs_common[\"common\"].as_f64().unwrap());\n    }\n",
    "        assert!(gs_factors[j].0>0&&gs_factors[j].0<131072&&gs_factors[j].1>0&&gs_factors[j].1<131072&&ft_gain[j]==gs_common[\"common\"].as_f64().unwrap());\n    }}\n",
)

# ft_programs source
s = rep(
    s,
    """        let source=if ix<4{&share_plan["layers"][ix.to_string()]["instructions"]}
            else{&gs_common["layers"][ix.to_string()]["insns"]};""",
    """        let source=if !use_gs||ix<4{&share_plan["layers"][ix.to_string()]["instructions"]}
            else{&gs_common["layers"][ix.to_string()]["insns"]};""",
)

# setup.json reporting
s = rep(
    s,
    '"gs_from":5,"gs_calls":27,',
    '"gs_from":if use_gs{5}else{32},"gs_calls":if use_gs{27}else{0},',
)

# Layer loop shifted & bank_list
s = rep(s, "                    let shifted=(4..31).contains(&ix);\n", "                    let shifted=use_gs&&(4..31).contains(&ix);\n")
s = rep(
    s,
    "                let bank_list=if ix==4{&late_full}else if shifted{&late_tail}else if ix==0{&bank_full}else{&bank_tail};\n",
    "                let bank_list=if shifted&&ix==4{&late_full}else if shifted{&late_tail}else if ix==0{&bank_full}else{&bank_tail};\n",
)

# ── Pillar B: T1EM_RESIDENT + ordered_bank! fast lifts & finishes + sync gating ──────────────────────────
# Carve 1 extra register a_spare + expand a_npt 24 -> 40 so pt_cache has 32 slots (for top=28 + range 1.15)
s = rep(
    s,
    "    let (a_nreg,a_npt,tmax)=(28usize,24usize,64usize);\n",
    "    let (a_nreg,a_npt,tmax)=(28usize,40usize,64usize);\n",
)
s = rep(
    s,
    """    const PTG: usize = PT0 + 16; // 3 class-sum polynomials
    const PTM: usize = PT0 + 19; // 4 quarter masks
    const PTP: usize = PT0 + 23; // the pad plaintext (server mode)""",
    """    const PTG: usize = PT0 + 32; // 3 class-sum polynomials
    const PTM: usize = PT0 + 35; // 4 quarter masks
    const PTP: usize = PT0 + 39; // the pad plaintext (server mode)""",
)
s = rep(
    s,
    "                    if b + kinds > PT0 + npt {\n",
    "                    if b + kinds > PTG {\n",
)
s = rep(
    s,
    '    mp.reserve("lab.cts",(a_nreg+a_npt)*pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute,W>::words(&lay,1)));\n',
    '    mp.reserve("lab.cts",(a_nreg+a_npt+1)*pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute,W>::words(&lay,1)));\n',
)
s = rep(
    s,
    '    for _ in 0..a_nreg+a_npt{a_regs.push(Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?));}\n',
    '    for _ in 0..a_nreg+a_npt{a_regs.push(Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?));}\n'
    '    let mut a_spare=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);\n',
)

# Profiling / fast-path env flags
s = rep(
    s,
    "    let debug=false;let prof=false;let mut pr=[0f64;8];let srv_mode=true;let args:Vec<String>=Vec::new();\n",
    """    let debug=false;let prof=false;let mut pr=[0f64;8];let srv_mode=true;let args:Vec<String>=Vec::new();
    let a_prof=std::env::var("NI_PROF").as_deref()==Ok("1");
    let a_fast_bts=std::env::var("NI_FAST_BTS").map(|v|v!="0").unwrap_or(true);
    let a_gm_fin=std::env::var("NI_GM_FINISH").map(|v|v!="0").unwrap_or(true);
    let a_rdirect:usize=std::env::var("NI_RDIRECT").ok().and_then(|v|v.parse().ok()).unwrap_or(5);
    let a_graph=!a_prof&&std::env::var("NI_ARG_GRAPH").map(|v|v!="0").unwrap_or(true);
    let a_mlut=std::env::var("NI_MLUT").map(|v|v!="0").unwrap_or(true);
    let mut ni_arg_total:usize=0;
    let arg_ev0=Event::timing(&dev)?;let arg_ev1=Event::timing(&dev)?;
    println!("[ni-opt] a_fast_bts={a_fast_bts} a_gm_fin={a_gm_fin} a_rdirect={a_rdirect} a_graph={a_graph} a_mlut={a_mlut} a_prof={a_prof}");
""",
)

# Upload tv13 (direct single-PBS sqrt(0.78 / S2) / 16 for Stage D rounds r >= a_rdirect)
# AND replace empty tv6/tv7 slots with kl=2 multi-LUTs:
#   tv6: interleave(fa1, fa2) for wide_norm (5x 1-LWE PBS instead of 10x!)
#   tv7: interleave(f_shift, g_shift) at m' = m - 0.50 (f: m >= -0.44, g: m >= +0.35) for Stage E (32 LWEs instead of 64!)
s = rep(
    s,
    "        vec![0u64; tl],                                                                 // 6 (lut-test)\n"
    "        vec![0u64; tl],                                                                 // 7 (lut-test)\n",
    "        pc_tfhe::pbs::interleave(&[\n"
    "            pc_tfhe::pbs::test_vector(tl / 2, qb, |m| sw.lut_value(fa1(m))),\n"
    "            pc_tfhe::pbs::test_vector(tl / 2, qb, |m| sw.lut_value(fa2(m))),\n"
    "        ]),                                                                              // 6: kl=2 (fa1, fa2)\n"
    "        pc_tfhe::pbs::interleave(&[\n"
    "            pc_tfhe::chain::native_tv(tl / 2, qb, |m| if m >= -0.44 { UF / 2.0 } else { -UF / 2.0 }),\n"
    "            pc_tfhe::chain::native_tv(tl / 2, qb, |m| if m >= 0.35 { UF / 2.0 } else { -UF / 2.0 }),\n"
    "        ]),                                                                              // 7: kl=2 (f, g) shifted -0.50\n",
)
s = rep(
    s,
    "    let tv12 = pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value((0.4 / m.max(0.02)).clamp(0.5, 16.0) / 16.0)); // 12: renorm 0.8 / T (x 1/16)\n"
    "    d_tv.upload_at(&ex.compute, 12 * 2 * tl, &pc_gpu::tfhe::tv_residues(&sw.bsk, &tv12))?;\n",
    "    let tv12 = pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value((0.4 / m.max(0.02)).clamp(0.5, 16.0) / 16.0)); // 12: renorm 0.8 / T (x 1/16)\n"
    "    d_tv.upload_at(&ex.compute, 12 * 2 * tl, &pc_gpu::tfhe::tv_residues(&sw.bsk, &tv12))?;\n"
    "    let tv13 = pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value((0.78 / (1.15 * m).max(0.014)).sqrt().clamp(0.5, 7.5) / 16.0)); // 13: direct sqrt(0.78/S2)/16\n"
    "    d_tv.upload_at(&ex.compute, 13 * 2 * tl, &pc_gpu::tfhe::tv_residues(&sw.bsk, &tv13))?;\n",
)

# Gate sync!() behind a_prof (except explicit ex.compute.sync() at argmax boundaries)
s = rep(s, "    macro_rules! sync { () => { ex.compute.sync()? } }\n", "    macro_rules! sync { () => { if a_prof { ex.compute.sync()? } } }\n")

# Extend valid_tops up to 28 (for ec_lift! top=28 = 14 multiplicative levels!)
s = rep(
    s,
    "    let valid_tops = [4usize, 5, 7, 8, 10, 11, 13, 14, 16, 18, 20, 22, 24];\n",
    "    let valid_tops = [4usize, 5, 7, 8, 10, 11, 13, 14, 16, 18, 20, 22, 24, 26, 28];\n",
)

# Replace lift! and finish! with T1EM_RESIDENT + ordered_bank! fast path (preserving fallback when NI_FAST_BTS=0)
old_macros = """    // a full real lift of register $x (top 4, degree 1) on route $r
    macro_rules! lift {
        ($x:expr, $r:expr) => {{
            sync!();
            let t = Instant::now();
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
            let mut call = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!($x)), $r, opts)?;
            call.stc_first_input(&mut cx, one_r!($x))?.ok_or("input below the StC-first entry")?;
            if split_meta.is_none() {
                split_meta = Some(R!($x).meta);
            }
            call.run_to(&mut cx, one_r!($x), Phase::Done)?;
            cx.ops.realize(&ctx, cx.ex, &sh, one_r!($x))?;
            cx.ex.compute.sync()?;
            t_lift += t.elapsed().as_secs_f64() * 1e3;
            n_lift += 1;
        }};
    }
    // the finish of register Y holding TFHE outputs in the split format
    macro_rules! finish {
        () => {{
            sync!();
            let t = Instant::now();
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
            RM!(Y).meta = a_entry;
            let mut fin = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!(Y)), &r_bit, opts)?;
            RM!(Y).meta = split_meta.ok_or("no split yet")?;
            fin.at_split(&cx, std::slice::from_ref(R!(Y)))?;
            fin.run_to(&mut cx, one_r!(Y), Phase::Done)?;
            cx.ops.realize(&ctx, cx.ex, &sh, one_r!(Y))?;
            cx.ex.compute.sync()?;
            t_fin += t.elapsed().as_secs_f64() * 1e3;
            n_fin += 1;
        }};
    }"""

new_macros = """    // Fast T1EM_RESIDENT + ordered_bank! finish on an already-NTT-forwarded split register (top 2, deg 2)
    // Uses dedicated `a_spare` (NEVER touches decoder's `spare` -> 100% CUDA-graph pointer safe!).
    // Note: er_angle has ER_AMP = 1/(2*pi*64) = 2^-6 relative to stock EvalMod's 1/(2*pi), so stc_first_output
    // needs cf + 6 to restore the exact same scale as stock a_route!
    macro_rules! fast_finish_ec {
        ($reg:expr, $rt:expr) => {{
            let mut rt_ec = *$rt;
            rt_ec.cf = Some(rt_ec.cf.expect("cf") + 6);
            let mut state = route.begin_meta(&ctx, &request, 1, &rt_ec, true)?;
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut work };
            let tg = one_r!($reg);
            route.mod_raise(&mut cx, &mut state, tg)?;
            let inp = tg[0].buf.r();
            ordered_bank!(inp, 51, 0, a_spare.buf.w().base);
            std::mem::swap(&mut tg[0].buf, &mut a_spare.buf);
            tg[0].meta = cx.sh.mult_pt(&tg[0].meta, &ptmeta)?.out;
            cx.ops.rescale(cx.ctx, cx.ex, cx.sh, tg)?;
            for l in 1..state.n_cts {
                route.cts_stage(&mut cx, &state, tg, l)?;
                if l == 1 {
                    assert_eq!(tg[0].meta.deg, 2);
                    assert_eq!(tg[0].top(ctx.shape)?, 48);
                    tg[0].meta.deg = 1;
                }
            }
            let ct = &mut tg[0];
            let k = ct.k();
            assert_eq!((ct.top(ctx.shape)?, ct.meta.deg as i32, ct.meta.nf), (v.em_in.top as usize, v.em_in.nl, v.em_in.nf));
            er_lift!(even, 0, zout, ct, cx, k);
            ct.meta = CtMeta { level: pc_shadow::meta::level_from_top_limb(ctx.shape, zout.top as u32)?, deg: zout.nl as u8, nf: zout.nf, ..ct.meta.clone() };
            route.stc_first_output(&mut cx, &state, tg)?;
            cx.ops.rescale(cx.ctx, cx.ex, cx.sh, tg)?;
            assert_eq!(tg[0].top(ctx.shape)?, 28);
        }};
    }
    macro_rules! fast_finish_gm {
        ($reg:expr, $rt:expr) => {{
            let mut rt_gm = *$rt;
            rt_gm.cf = Some(rt_gm.cf.expect("cf") + 6);
            rt_gm.raise_drop = 5;
            let mut state = route.begin_meta(&ctx, &request, 1, &rt_gm, true)?;
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut work };
            let tg = one_r!($reg);
            route.mod_raise(&mut cx, &mut state, tg)?;
            let inp = tg[0].buf.r();
            ordered_bank!(inp, 41, 1, a_spare.buf.w().base);
            std::mem::swap(&mut tg[0].buf, &mut a_spare.buf);
            tg[0].meta = cx.sh.mult_pt(&tg[0].meta, &gm_pt)?.out;
            cx.ops.rescale(cx.ctx, cx.ex, cx.sh, tg)?;
            for l in 1..state.n_cts {
                route.cts_stage(&mut cx, &state, tg, l)?;
                if l == 1 {
                    assert_eq!(tg[0].meta.deg, 2);
                    assert_eq!(tg[0].top(ctx.shape)?, 38);
                    tg[0].meta.deg = 1;
                }
            }
            let ct = &mut tg[0];
            let k = ct.k();
            assert_eq!((ct.top(ctx.shape)?, ct.meta.deg as i32), (gm_v.em_in.top as usize, gm_v.em_in.nl));
            er_lift!(gm_even, 1, gm_out, ct, cx, k);
            ct.meta = CtMeta { level: pc_shadow::meta::level_from_top_limb(ctx.shape, gm_out.top as u32)?, deg: gm_out.nl as u8, nf: gm_out.nf, ..ct.meta.clone() };
            route.stc_first_output(&mut cx, &state, tg)?;
            cx.ops.rescale(cx.ctx, cx.ex, cx.sh, tg)?;
            assert_eq!(tg[0].top(ctx.shape)?, 18);
        }};
    }
    // a full real lift of register $x (top 4, degree 1) on route $r
    macro_rules! lift {
        ($x:expr, $r:expr) => {{
            sync!();
            let t = Instant::now();
            {
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
                let mut call = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!($x)), $r, opts)?;
                call.stc_first_input(&mut cx, one_r!($x))?.ok_or("input below the StC-first entry")?;
                if split_meta.is_none() {
                    split_meta = Some(R!($x).meta);
                }
                if !a_fast_bts {
                    call.run_to(&mut cx, one_r!($x), Phase::Done)?;
                    cx.ops.realize(&ctx, cx.ex, &sh, one_r!($x))?;
                }
            }
            if a_fast_bts {
                fast_finish_ec!($x, $r);
            }
            sync!();
            t_lift += t.elapsed().as_secs_f64() * 1e3;
            n_lift += 1;
        }};
    }
    // the finish of register Y holding TFHE outputs in the split format
    macro_rules! finish {
        () => {{
            finish_opt!(false);
        }};
    }
    macro_rules! finish_opt {
        ($use_gm:expr) => {{
            sync!();
            let t = Instant::now();
            if a_fast_bts {
                RM!(Y).meta = split_meta.ok_or("no split yet")?;
                if a_gm_fin && $use_gm {
                    fast_finish_gm!(Y, &r_bit);
                } else {
                    fast_finish_ec!(Y, &r_bit);
                }
            } else {
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
                RM!(Y).meta = a_entry;
                let mut fin = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!(Y)), &r_bit, opts)?;
                RM!(Y).meta = split_meta.ok_or("no split yet")?;
                fin.at_split(&cx, std::slice::from_ref(R!(Y)))?;
                fin.run_to(&mut cx, one_r!(Y), Phase::Done)?;
                cx.ops.realize(&ctx, cx.ex, &sh, one_r!(Y))?;
            }
            sync!();
            t_fin += t.elapsed().as_secs_f64() * 1e3;
            n_fin += 1;
        }};
    }"""

s = rep(s, old_macros, new_macros)

# Remove redundant unconditional sync inside entry complex page lifts (only sync when a_prof)
s = rep(
    s,
    """                pcall.run_to(&mut cx, one_r!(V2 + p), Phase::Done)?;
                cx.ops.realize(&ctx, cx.ex, &sh, one_r!(V2 + p))?;
                cx.ex.compute.sync()?;""",
    """                pcall.run_to(&mut cx, one_r!(V2 + p), Phase::Done)?;
                cx.ops.realize(&ctx, cx.ex, &sh, one_r!(V2 + p))?;
                if a_prof { cx.ex.compute.sync()?; }""",
)

# Gem 2: kl=2 multi-LUT (tv6) for (fa1, fa2) in wide_norm! (saves 5 sequential PBS calls!)
s = rep(
    s,
    """            ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(2), &[0], &[d_o.vptr_mut()])?;
            ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(3), &[0], &[o1])?;""",
    """            if a_mlut {
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(6), &[0, 0], &[d_o.vptr_mut(), o1])?;
            } else {
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(2), &[0], &[d_o.vptr_mut()])?;
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(3), &[0], &[o1])?;
            }""",
)

# Gem 3: kl=2 multi-LUT (tv7) for Stage E (f, g) thresholds (32 LWEs instead of 64, 3x!)
s = rep(
    s,
    """                ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.06))?;
                ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 32, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.85))?;
                ts.lwe_pbs(&ctx, &ex.compute, 64, tvp(8), &[off_uf], &[d_w.vptr_mut()])?;""",
    """                if a_mlut {
                    let w1 = (d_w.vptr_mut() as *mut u32).wrapping_add(32 * a_row) as *mut c_void;
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.50))?;
                    ts.lwe_pbs(&ctx, &ex.compute, 32, tvp(7), &[off_uf, off_uf], &[d_w.vptr_mut(), w1])?;
                } else {
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.06))?;
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 32, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.85))?;
                    ts.lwe_pbs(&ctx, &ex.compute, 64, tvp(8), &[off_uf], &[d_w.vptr_mut()])?;
                }""",
)

# Gem 4: Use fast_finish_gm! (top=18, 41 rows) on Stage E l=2 (T2 is unused after l=2 and T8 is already top<=18)
s = rep(
    s,
    "                finish!();\n                let t = Instant::now();\n                dbl!(Y, (out_cf - bcf));\n                if debug {",
    "                finish_opt!(l == 2);\n                let t = Instant::now();\n                dbl!(Y, (out_cf - bcf));\n                if debug {",
)

# Use `finish_opt!(topof!(XV) <= 16)` in wide_norm! when NI_GM_FINISH=1
s = rep(
    s,
    "            finish!();\n            if debug {\n                let ph = decrypt_nat(&d_o",
    "            finish_opt!(topof!(XV) <= 16);\n            if debug {\n                let ph = decrypt_nat(&d_o",
)

# Use `finish_opt!(true)` for quarter mask finish (only needs ~7 levels, top=18 has 9!)
s = rep(
    s,
    "            finish!();\n            let t = Instant::now();\n            dbl!(Y, (out_cf - bcf));\n            polish!(CC, Y);\n            polish!(Y, CC);\n            let tu = topof!(Y);",
    "            finish_opt!(true);\n            let t = Instant::now();\n            dbl!(Y, (out_cf - bcf));\n            polish!(CC, Y);\n            polish!(Y, CC);\n            let tu = topof!(Y);",
)

# Add scalar_lut_opt! alongside scalar_lut!
s = rep(
    s,
    """    macro_rules! scalar_lut {
        ($tv:expr) => {{
            sync!();
            let t = Instant::now();
            ts.native_load(&ctx, &ex.compute, &blt.inner, RM!(Y), pp(0), 1, tvp($tv), 0, d_o.vptr_mut(), false)?;
            ts.native_lin(&ctx, &ex.compute, d_r.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_cp1), 64, 1, 0)?;
            ts.native_store(&ctx, &ex.compute, &blt.inner, d_r.vptr(), pp(o_s), 64, 512, RM!(Y))?;
            sync!();
            t_tfhe += t.elapsed().as_secs_f64() * 1e3;
            n_pbs += 1;
            finish!();
        }};
    }""",
    """    macro_rules! scalar_lut_opt {
        ($tv:expr, $use_gm:expr) => {{
            sync!();
            let t = Instant::now();
            ts.native_load(&ctx, &ex.compute, &blt.inner, RM!(Y), pp(0), 1, tvp($tv), 0, d_o.vptr_mut(), false)?;
            ts.native_lin(&ctx, &ex.compute, d_r.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_cp1), 64, 1, 0)?;
            ts.native_store(&ctx, &ex.compute, &blt.inner, d_r.vptr(), pp(o_s), 64, 512, RM!(Y))?;
            sync!();
            t_tfhe += t.elapsed().as_secs_f64() * 1e3;
            n_pbs += 1;
            finish_opt!($use_gm);
        }};
    }
    macro_rules! scalar_lut {
        ($tv:expr) => {{ scalar_lut_opt!($tv, false); }};
    }""",
)

# 5.2A: Direct single-PBS LUT for Stage D rounds r >= a_rdirect (replaces 4 PBS + rot(1) + mul with 1 PBS!)
s = rep(
    s,
    """            extract!(V2, false, rv / 4.0);
            let k = wide_norm!(nd);
            let t = Instant::now();
            for q in 0..NQ {
                mul!(TB, XV + q, CC);
                sqr!(XV + q, TB);
                real!(XV + q);
            }
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;""",
    """            let k = if r < a_rdirect {
                extract!(V2, false, rv / 4.0);
                let kk = wide_norm!(nd);
                let t = Instant::now();
                for q in 0..NQ {
                    mul!(TB, XV + q, CC);
                    sqr!(XV + q, TB);
                    real!(XV + q);
                }
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                kk
            } else {
                extract!(V2, false, 1.15);
                scalar_lut_opt!(13, topof!(XV) <= 18);
                let t = Instant::now();
                dbl!(Y, 4 + (out_cf - bcf));
                for q in 0..NQ {
                    mul!(TB, XV + q, Y);
                    sqr!(XV + q, TB);
                    real!(XV + q);
                }
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                -1.0
            };""",
)

# 5.2B (part 1): Skip redundant Stage E l=0 renorm when Stage D ended with direct LUT (sum already ~0.78!)
# Also use fast_finish_gm when topof!(T2) <= 18 on l=1,2 renorm
s = rep(
    s,
    """            for l in 0..3usize {
                {
                    // renormalise v to total ~0.8 (a tie split shrinks it): T by the coefficient-0 read, 0.8 / T by one LUT
                    let t = Instant::now();
                    let pi = ext_pt!(R!(T2).meta.nf, 2.0, 0);
                    let pm = PtMeta { level: lvl(2)?, deg: 1, nf: 1.0, tag: Default::default() };
                    let pt = unsafe { Pt::from_raw(pm, R!(pi).buf.r().base) };
                    let keep = R!(T2).meta;
                    RM!(T2).meta.level = lvl(2)?;
                    a_ops.mult_pt_exact(&ctx, &mut ex, RM!(Y), R!(T2), &pt)?;
                    RM!(T2).meta = keep;
                    sync!();
                    t_ckks += t.elapsed().as_secs_f64() * 1e3;
                    scalar_lut!(12);
                    let t = Instant::now();
                    dbl!(Y, (out_cf - bcf));
                    mul!(TA, T2, Y);
                    real!(TA);
                    dbl!(TA, 4);
                    std::mem::swap(RM!(T2), RM!(TA));
                    sync!();
                    t_ckks += t.elapsed().as_secs_f64() * 1e3;
                }""",
    """            for l in 0..3usize {
                if l > 0 || a_rdirect >= nrounds {
                    // renormalise v to total ~0.8 (a tie split shrinks it): T by the coefficient-0 read, 0.8 / T by one LUT
                    let t = Instant::now();
                    let pi = ext_pt!(R!(T2).meta.nf, 2.0, 0);
                    let pm = PtMeta { level: lvl(2)?, deg: 1, nf: 1.0, tag: Default::default() };
                    let pt = unsafe { Pt::from_raw(pm, R!(pi).buf.r().base) };
                    let keep = R!(T2).meta;
                    RM!(T2).meta.level = lvl(2)?;
                    a_ops.mult_pt_exact(&ctx, &mut ex, RM!(Y), R!(T2), &pt)?;
                    RM!(T2).meta = keep;
                    sync!();
                    t_ckks += t.elapsed().as_secs_f64() * 1e3;
                    scalar_lut_opt!(12, topof!(T2) <= 18);
                    let t = Instant::now();
                    dbl!(Y, (out_cf - bcf));
                    mul!(TA, T2, Y);
                    real!(TA);
                    dbl!(TA, 4);
                    std::mem::swap(RM!(T2), RM!(TA));
                    sync!();
                    t_ckks += t.elapsed().as_secs_f64() * 1e3;
                }""",
)

# 5.2B (part 2): Batch the 3 sequential quarter-tournament native_load(2) calls into ONE lwe_pbs(6)!
s = rep(
    s,
    """            for (pi, (a, b, c, d)) in [(0usize, 1usize, 2usize, 3usize), (0, 2, 0, 3), (1, 2, 1, 3)].into_iter().enumerate() {
                let t = Instant::now();
                sub_r!(TA, V2 + a, V2 + b);
                sub_r!(TB, V2 + c, V2 + d);
                let nfv = R!(TA).meta.nf;
                let (p_re, p_im) = (ext_pt!(nfv, 0.5, 0), ext_pt!(nfv, 0.5, 1));
                let pm = PtMeta { level: lvl(2)?, deg: 1, nf: 1.0, tag: Default::default() };
                RM!(TA).meta.level = lvl(2)?;
                RM!(TB).meta.level = lvl(2)?;
                let pt = unsafe { Pt::from_raw(pm, R!(p_re).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(WX), R!(TA), &pt)?;
                let pt = unsafe { Pt::from_raw(pm, R!(p_im).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(WX + 1), R!(TB), &pt)?;
                addi!(WX, WX + 1);
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let dst = (d_w.vptr_mut() as *mut u32).wrapping_add(2 * pi * a_row) as *mut c_void;
                ts.native_load(&ctx, &ex.compute, &blt.inner, RM!(WX), pp(o_p2), 2, tvp(10), off_uq, dst, false)?;
                sync!();
                t_tfhe += t.elapsed().as_secs_f64() * 1e3;
                n_pbs += 1;
            }""",
    """            for (pi, (a, b, c, d)) in [(0usize, 1usize, 2usize, 3usize), (0, 2, 0, 3), (1, 2, 1, 3)].into_iter().enumerate() {
                let t = Instant::now();
                sub_r!(TA, V2 + a, V2 + b);
                sub_r!(TB, V2 + c, V2 + d);
                let nfv = R!(TA).meta.nf;
                let (p_re, p_im) = (ext_pt!(nfv, 0.5, 0), ext_pt!(nfv, 0.5, 1));
                let pm = PtMeta { level: lvl(2)?, deg: 1, nf: 1.0, tag: Default::default() };
                RM!(TA).meta.level = lvl(2)?;
                RM!(TB).meta.level = lvl(2)?;
                let pt = unsafe { Pt::from_raw(pm, R!(p_re).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(WX), R!(TA), &pt)?;
                let pt = unsafe { Pt::from_raw(pm, R!(p_im).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(WX + 1), R!(TB), &pt)?;
                addi!(WX, WX + 1);
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let dst_x = (d_x.vptr_mut() as *mut u32).wrapping_add(2 * pi * lw) as *mut c_void;
                ts.native_extract(&ctx, &ex.compute, &blt.inner, RM!(WX), pp(o_p2), 2, dst_x, false)?;
                sync!();
                t_tfhe += t.elapsed().as_secs_f64() * 1e3;
            }
            {
                let t = Instant::now();
                ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_same), 6, 1, 0, 0)?;
                ts.lwe_pbs(&ctx, &ex.compute, 6, tvp(10), &[off_uq], &[d_w.vptr_mut()])?;
                sync!();
                t_tfhe += t.elapsed().as_secs_f64() * 1e3;
                n_pbs += 1;
            }""",
)

# ── Pillar C (Step 6B): Compact 17-bit encrypted s_lwe output mode (57,188 B/tok, >146x smaller than audit!) ──
# Allocate d_bits (32 * a_row u32 = 262 KB, fits easily inside lab.tfhe's 1 MiB slack)
s = rep(
    s,
    "    let mut d_h=al(tmax*a_row)?;let mut d_k=al(tmax*a_row)?;let mut d_s=al(1024*a_row)?;\n",
    "    let mut d_h=al(tmax*a_row)?;let mut d_k=al(tmax*a_row)?;let mut d_s=al(1024*a_row)?;let mut d_bits=al(32*a_row)?;\n",
)

# Add static bit-extraction fold tables o_b0..o_b3 (5 bits per 32-class one-hot) & o_qb (2 bits per 4-quarter one-hot)
s = rep(
    s,
    "    let o_uq = tab(vec![[0, 0], [0, 1], [1, 2], [1, 3]]);\n",
    """    let o_uq = tab(vec![[0, 0], [0, 1], [1, 2], [1, 3]]);
    let o_b0 = tab((0..5usize).flat_map(|b| {
        let ones: Vec<i32> = (0..32i32).filter(|c| ((c >> b) & 1) != 0).collect();
        (0..8usize).map(move |i| [ones[2 * i], ones[2 * i + 1]])
    }).collect());
    let o_b1 = tab((0..20i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_b2 = tab((0..10i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_b3 = tab((0..5i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_qb = tab(vec![[1, 3], [2, 3]]);
""",
)

# Extract 5 binary bit LWEs from d_h[0..32] at each Stage E level l=0..3 -> d_bits[5*l .. 5*l+5]
s = rep(
    s,
    "                ts.native_lin(&ctx, &ex.compute, d_h.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_dz), 32, 1, 1)?;\n",
    """                ts.native_lin(&ctx, &ex.compute, d_h.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_dz), 32, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_h.vptr(), d_h.vptr(), ip(o_b0), 40, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_p.vptr(), ip(o_b1), 20, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_q.vptr(), d_q.vptr(), ip(o_b2), 10, 1, 1)?;
                let bdst = (d_bits.vptr_mut() as *mut u32).wrapping_add(5 * l * a_row) as *mut c_void;
                ts.native_lin(&ctx, &ex.compute, bdst, d_p.vptr(), d_p.vptr(), ip(o_b3), 5, 1, 1)?;
""",
)

# Extract 2 binary bit LWEs from d_o[0..4] (quarter one-hot) -> d_bits[15..17]
s = rep(
    s,
    "            ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 4, tvp(9), &[0], &[d_o.vptr_mut()])?;\n",
    """            ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 4, tvp(9), &[0], &[d_o.vptr_mut()])?;
            let qdst = (d_bits.vptr_mut() as *mut u32).wrapping_add(15 * a_row) as *mut c_void;
            ts.native_lin(&ctx, &ex.compute, qdst, d_o.vptr(), d_o.vptr(), ip(o_qb), 2, 1, 1)?;
""",
)

# Protocol modes: ni_mode = cfg[0] >> 32
#   0 = legacy interactive
#   1 = legacy NI audit (sel + logits, backward compatible with niclini)
#   2 = compact production NI (ONLY 17 encrypted s_lwe bits = 57,188 B/tok, >146x smaller!)
#   3 = NI audit + compact cross-check (sel + logits + 17 encrypted s_lwe bits)
s = rep(
    s,
    "        let ni=cfg[0]>>32!=0;\n",
    "        let ni_mode=(cfg[0]>>32)as u32;\n        let ni=ni_mode!=0;\n",
)
# ── Pillar D (Step 6E): CUDA-graph capture of entire integrated argmax (`edges[3]`, NI_ARG_GRAPH=1) ──
# Bump StcFirst StageCache slots 4 -> 8 on both `plan` and `a_plan` so argmax never evicts a cached stage
# (which would trigger slot.ev.sync() -> cudaErrorStreamCaptureUnsupported during CUDA graph capture!).
s = rep(s, "    sf.cache_slots = 4;\n", "    sf.cache_slots = 8;\n")
s = rep(s, "        let mut f=StcFirstSetup::n32_shipped();f.cache_slots=4;\n", "        let mut f=StcFirstSetup::n32_shipped();f.cache_slots=8;\n")
s = rep(s, "let mut edges=[std::ptr::null_mut::<c_void>();3];", "let mut edges=[std::ptr::null_mut::<c_void>();4];")
s = rep(s, "let mut edge_nodes=[0usize;3];", "let mut edge_nodes=[0usize;4];")
s = rep(s, "let mut edge_replays=[0usize;3];", "let mut edge_replays=[0usize;4];")

s = rep(
    s,
    """                if a_run{
                    // ── server-side encrypted argmax on this step's head output (spliced //@S) ──
                    ex.join_aux()?;ex.compute.sync()?;
                    let a_t=Instant::now();
                    for p in 0..2usize{
                        let g=if p==0{&giant}else{&twin_giant};
                        for part in 0..2{a_regs[V2+p].buf.buf.copy_from_at(&ex.compute,part*lay.poly_words(),&g.buf.buf,part*lay.poly_words(),3*n)?;}
                    }
                    nfp=nf;
                    if (nf/2.114e22-1.0).abs()>0.05{return Err(format!("head scale {nf:e}: the page bootstrap was validated at 2.114e22").into());}
                    {""",
    """                if a_run{
                    // ── server-side encrypted argmax on this step's head output (spliced //@S, CUDA-graph captured in edges[3]) ──
                    let arg_replay=a_graph&&!edges[3].is_null();
                    let arg_cap=a_graph&&edges[3].is_null()&&replaying&&ni_arg_total>=1;
                    if !arg_replay{ex.join_aux()?;ex.compute.sync()?;}
                    arg_ev0.record(&ex.compute)?;
                    if arg_replay{
                        (t_lift,t_fin,t_tfhe,t_ckks)=(0.0,0.0,0.0,0.0);
                        (n_lift,n_fin,n_pbs)=(0,0,0);
                        edge_play!(3);
                    }else{
                        let v2_ptrs=[a_regs[V2].buf.r().base,a_regs[V2+1].buf.r().base];
                        edge_begin!(arg_cap);
                        let cap_res:Res<()>=(||{
                        for p in 0..2usize{
                            let g=if p==0{&giant}else{&twin_giant};
                            for part in 0..2{a_regs[V2+p].buf.buf.copy_from_at(&ex.compute,part*lay.poly_words(),&g.buf.buf,part*lay.poly_words(),3*n)?;}
                        }
                        nfp=nf;
                        if (nf/2.114e22-1.0).abs()>0.05{return Err(format!("head scale {nf:e}: the page bootstrap was validated at 2.114e22").into());}
                        {""",
)

s = rep(
    s,
    """                    ex.join_aux()?;ex.compute.sync()?;
                    ni_arg_ms.push(a_t.elapsed().as_secs_f64()*1e3);
                    for p in 0..2usize{for part in 0..2usize{
                        ni_out.extend(a_regs[V2+p].buf.buf.download_range(&ex.compute,part*lay.poly_words(),5*n)?);
                    }}
                    if ni_arg_ms.len()<=3||ni_arg_ms.len()%16==0{println!("[ni] argmax {} at length {length}: {:.1} ms (lifts {t_lift:.1} ({n_lift}) + finishes {t_fin:.1} ({n_fin}) + tfhe {t_tfhe:.1} + ckks {t_ckks:.1})",ni_arg_ms.len(),ni_arg_ms.last().unwrap());}""",
    """                        ts.native_ks_out(&ctx,&ex.compute,&blt.inner,d_bits.vptr(),17)?;
                        Ok(())
                        })();
                        if let Err(e)=cap_res{
                            if arg_cap{
                                let mut dummy=std::ptr::null_mut::<c_void>();
                                unsafe{let _=cudaStreamEndCapture(stream,&mut dummy);if !dummy.is_null(){let _=cudaGraphDestroy(dummy);}}
                            }
                            eprintln!("[ni-opt] ARGMAX CAPTURE ERROR (arg_cap={arg_cap}): {e}");
                            return Err(e);
                        }
                        edge_end!(arg_cap,3);
                        if arg_cap{
                            assert_eq!(v2_ptrs,[a_regs[V2].buf.r().base,a_regs[V2+1].buf.r().base]);
                            println!("[ni-opt] captured argmax CUDA graph edges[3]: {} nodes",edge_nodes[3]);
                        }
                    }
                    arg_ev1.record(&ex.compute)?;
                    ni_arg_total+=1;
                    if ni_mode==2||ni_mode==3{
                        let cbits=ts.download_lwe(&ex.compute,17)?;
                        if ni_mode==3{
                            for p in 0..2usize{for part in 0..2usize{
                                ni_out.extend(a_regs[V2+p].buf.buf.download_range(&ex.compute,part*lay.poly_words(),5*n)?);
                            }}
                        }
                        ni_out.extend(cbits);
                    }else{
                        for p in 0..2usize{for part in 0..2usize{
                            ni_out.extend(a_regs[V2+p].buf.buf.download_range(&ex.compute,part*lay.poly_words(),5*n)?);
                        }}
                    }
                    arg_ev1.sync()?;
                    ni_arg_ms.push(arg_ev0.elapsed_ms(&arg_ev1)? as f64);
                    if ni_arg_ms.len()<=3||ni_arg_ms.len()%16==0{println!("[ni] argmax {} at length {length}: {:.1} ms (mode={} lifts {t_lift:.1} ({n_lift}) + finishes {t_fin:.1} ({n_fin}) + tfhe {t_tfhe:.1} + ckks {t_ckks:.1})",ni_arg_ms.len(),ni_arg_ms.last().unwrap(),if arg_replay{"graph"}else if arg_cap{"capture"}else{"eager"});}""",
)
s = rep(
    s,
    "                if ni{\n                    ni_hdrs.push(hdr);\n                    if a_run{ni_out.extend_from_slice(answer);}\n                }",
    "                if ni{\n                    ni_hdrs.push(hdr);\n                    if a_run && ni_mode!=2{ni_out.extend_from_slice(answer);}\n                }",
)

# Also log argmax breakdown even on last step cleanly
out_path = p / "ni_server_opt.rs"
out_path.write_text(s)
print(f"Wrote {out_path} ({len(s.splitlines())} lines)")
