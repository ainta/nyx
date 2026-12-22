#![recursion_limit = "512"]
#![allow(unused_imports,unused_variables,unused_mut)]
// Non-interactive FHE Llama-3.1-8B-Instruct server (nisrvv3): 32L GV+FO+HN+HS + HY1 v3 TFHE/CKKS 128K argmax + edges[3] CUDA graph
use pc_gpu::bts::Staged;
use serde_json::json;
use pc_core::bts_setup::{cts_stc_factors, FidesStage, C64};
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::modmul::{invmod, Barrett64};
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Compute, Device, Event, Stream};
use pc_gpu::bts::cts::{LtEnd, LtGeom, LtPts, LtStage, PtSource};
use pc_gpu::bts::evalmod::{em_work, EmMode, EvalModPlan};
use pc_gpu::bts::finish::Pow2;
use pc_gpu::bts::raise::RaisePlan;
use pc_gpu::bts::stc_first::{nf_key, StcFirstPlan, StcFirstRoute, StcFirstSetup};
use pc_gpu::bts::stc_high::{StcHighSetup, StcHighShape};
use pc_gpu::bts::staged::{BtsCall, BtsLog, CallOpts, Phase, StagedRef};
use pc_gpu::bts::{BtsCx, BtsKeyRing, BtsPrecomp, BtsRoute, BtsSetup, BtsWork, BtsWorkShape, MemReq, StcHigh};
use pc_gpu::keys::{KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KsPlans, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::poly::CtBuf;
use pc_gpu::{Context, Ct, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::fides::FMeta;
use pc_shadow::{BtsConfig, CtMeta, Quirks, Route, Shadow, ShadowConfig};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;
use std::collections::HashMap;
use pc_gpu::decrypt::Which;
use pc_tfhe::lwe::Lwe;
use pc_tfhe::modq::centered;
use pc_tfhe::params::Params;
use pc_tfhe::switch::Switcher;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) fn rot_steps(geoms: &[LtGeom], n: usize) -> BTreeSet<i64> {
    let mut steps = BTreeSet::new();
    for g in geoms {
        for i in 1..g.b {
            steps.insert(((i * g.stride) % (n / 2)) as i64);
        }
        if g.g > 1 {
            steps.insert(((g.b * g.stride) % (n / 2)) as i64);
        }
        steps.insert(g.offset.rem_euclid((n / 2) as i64));
    }
    steps.remove(&0);
    steps
}

extern crate pc_client;
fn read_set(keys:&mut KeySet<'_,W>,s:&Stream<Compute>,chain:&Chain,path:&str)->Res<()>{
    use pc_client::{BundleReader,Entry,Role};
    use pc_gpu::keys::KeyRole;
    let mut rd=BundleReader::open(std::path::Path::new(path))?;
    let h=rd.header.clone();
    assert_eq!(h.contract,"t1full");
    assert_eq!(h.n,chain.n);assert_eq!(h.entries.len(),keys.len());
    for (i,(ent,k))in h.entries.iter().zip(keys.iter_mut()).enumerate(){
        let Entry::Ksk{key,seed,..}=ent else {panic!("invalid key")};
        match (key.role,k.role){
            (Role::Rot{galois:a,..},KeyRole::Rot{galois:b,..})=>assert_eq!(a,b),
            (Role::Relin,KeyRole::Relin)|(Role::Conj,KeyRole::Conj)|
            (Role::EncDenseToSparse,KeyRole::EncDenseToSparse)|(Role::EncSparseToDense,KeyRole::EncSparseToDense)=>(),
            _=>panic!("key order"),
        }
        assert_eq!(key.shape.row_ids(),k.shape.row_ids());
        let raw=rd.read(i)?;
        pc_gpu::keys::import_packed(k,s,chain,pc_core::keys::KskSeed(*seed),h.bits,h.row_words,&raw)?;
    }
    println!("loaded {path} {}",h.entries.len());Ok(())
}
use std::ffi::c_void;
#[link(name="edge")]
unsafe extern "C"{
    fn edge_start(h:*mut *mut c_void,q:*const u32)->i32;
    fn edge_load(h:*mut c_void,k:i32)->i32;
    fn edge_prep(h:*mut c_void,s:*mut c_void,dst:*mut c_void,k:i32,j:i32)->i32;
    fn edge_store(h:*mut c_void,s:*mut c_void,src:*mut c_void,k:i32,j:i32)->i32;
    fn edge_baby(h:*mut c_void,s:*mut c_void,src:*const c_void,stride:u64,rows:i32,off:i32)->i32;
    fn edge_dot(h:*mut c_void,s:*mut c_void,dst:*mut c_void,stride:u64,k:i32,g:i32,page:i32)->i32;
    fn edge_dj(h:*mut c_void)->i32;
}
#[link(name="t1cn")]
unsafe extern "C"{
    fn front_run(h:*mut c_void,s:*mut c_void,raw:*const c_void,normed:*const c_void,stride:u64,dst:*mut c_void)->i32;
    fn front_skip(h:*mut c_void)->*const c_void;
}
fn bytes<T>(v:&[T])->&[u8]{unsafe{std::slice::from_raw_parts(v.as_ptr().cast(),std::mem::size_of_val(v))}}
fn buf<T>(v:&mut[T])->&mut[u8]{unsafe{std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(),std::mem::size_of_val(v))}}
#[derive(Clone)]
struct Op{name:String,read:Vec<usize>,write:usize,offset:f64,w:Vec<f64>,shift:i64,top:usize}
impl Op{fn parse(a:&Value)->Self{
    Self{name:a["op"].as_str().unwrap().to_owned(),read:serde_json::from_value(a["read"].clone()).unwrap(),
      write:a["write"].as_u64().unwrap()as usize,offset:a["offset"].as_f64().unwrap(),w:serde_json::from_value(a["w"].clone()).unwrap(),
      shift:a["shift"].as_i64().unwrap(),top:a["top"].as_u64().unwrap()as usize}
}}
// Collapse the fifteen elementary factors in contiguous layers of unequal length.
// The first periodic stage is handled by the weighted kernel. Retain the
// stock placeholder in the key set and route to compare under the same inputs.
fn arrange(fold:bool,chain:&Chain,pl:&mut StcFirstPlan,bits:[usize;4],baby:[usize;4])->Res<pc_gpu::bts::dense::LtHost>{
    use pc_core::bts_setup::{rot_group,ksi_pows,coeff_encoding_one_level,FftStage};
    use pc_gpu::bts::cts::{diag_coeffs,fold_periodic_giants,stage_width};
    use pc_gpu::bts::dense::LtHost;
    assert_eq!(bits.iter().sum::<usize>(),15);
    let n=chain.n;let l=n/2;
    assert_eq!(l,32768);
    let mut facts=cts_stc_factors(n,l as u32,[4,3],[0,0],1.,1.)?;
    let c1=coeff_encoding_one_level(&ksi_pows((l*4)as u32),&rot_group(l as u32,(4*l)as u32),false);
    let mut bit=15usize;
    let y=(0..l).map(|k|C64::new(((k+17)%997)as f64/997.,((k*3+2)%421)as f64/421.)).collect::<Vec<_>>();
    let mut v=y.clone();let mut u=y.clone();
    for stage in facts.cts.iter().rev(){v=stage.apply(&v);}
    for (h,&count)in bits.iter().enumerate(){
        let mut tab=vec![vec![C64::ONE;l]];
        for _ in 0..count{
            bit-=1;
            let step=1usize<<bit;
            let mut next=vec![vec![C64::ZERO;l];2*tab.len()+1];
            for (i,row)in tab.iter().enumerate(){
                for j in 0..l{
                    next[2*i][j]+=c1[bit][j]*row[(j+l-step)%l];
                    next[2*i+1][j]+=c1[bit+15][j]*row[j];
                    next[2*i+2][j]+=c1[bit+30][j]*row[(j+step)%l];
                }
            }
            tab=next;
        }
        let k=1usize<<count;
        let b=baby[h];
        assert!(b.is_power_of_two()&&b<=k);
        facts.cts[3-h]=FftStage{s:(3-h)as u32,stride:(1<<bit)as u32,b:(2*k/b)as u32,g:b as u32,diags:tab};
    }
    for stage in facts.cts.iter().rev(){u=stage.apply(&u);}
    let peak=v.iter().zip(&u).map(|(&a,&b)|(a-b).abs()).fold(0f64,f64::max);
    println!("unrounded max diff {peak}");
    assert!(peak<1.0e-9);
    let rho=0.8379818158757222f64;
    if fold{
        for diag in &mut facts.cts[0].diags{
            for x in diag{*x=*x*C64::new(rho.sqrt(),0.);}
        }
    }
    let mut initial=None;
    for (i,stage)in facts.fides_layout().cts.into_iter().enumerate(){
        let seg=&mut pl.dense.variants[0].cts[i];
        let (geom,coeffs)=fold_periodic_giants(n,LtGeom::from_fides(&stage),diag_coeffs(chain,&stage.pts,seg.nf)?);
        let width=stage_width(n,&coeffs);
        println!("stage {i} old {:?} vs {geom:?} width {width}",seg.geom);
        if !fold&&bits==[4,4,4,3]&&baby==[16,16,16,8]{assert_eq!(coeffs,seg.coeffs);}
        if i==0{
            initial=Some(LtHost{geom,coeffs,width,top:seg.top,nf:seg.nf,end:seg.end});
        }else{
            seg.geom=geom;seg.coeffs=coeffs;seg.width=width;
        }
    }
    Ok(initial.unwrap())
}


struct ServerPaths {
    plans_dir: String,
    tables_dir: String,
    assets_dir: String,
    softplus_path: Option<String>,
    work_dir: Option<String>,
}

fn parse_server_paths() -> Res<ServerPaths> {
    let mut plans_dir = std::env::var("NI_PLANS_DIR").unwrap_or_else(|_| "./plans".into());
    let mut tables_dir = std::env::var("NI_TABLES_DIR").unwrap_or_else(|_| "./tables".into());
    let mut assets_dir = std::env::var("NI_ASSETS_DIR").unwrap_or_else(|_| "./assets".into());
    let mut softplus_path = std::env::var("NI_SOFTPLUS").ok();
    let mut work_dir = std::env::var("NI_WORK_DIR").ok();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--plans-dir" => plans_dir = it.next().ok_or("--plans-dir requires a value")?,
            "--tables-dir" => tables_dir = it.next().ok_or("--tables-dir requires a value")?,
            "--assets-dir" => assets_dir = it.next().ok_or("--assets-dir requires a value")?,
            "--softplus" => softplus_path = Some(it.next().ok_or("--softplus requires a value")?),
            "--work-dir" => work_dir = Some(it.next().ok_or("--work-dir requires a value")?),
            "-h" | "--help" => {
                println!(
                    "nisrvv3 — Non-Interactive FHE Llama-3.1-8B-Instruct Server (1x B200)\n\
                     Options (also configurable via env vars):\n\
                       --work-dir <DIR>    Working directory containing staged tmp/ & results/ (env: NI_WORK_DIR)\n\
                       --plans-dir <DIR>   Directory with decoder JSON plans gm/share/gs/gi/hs/tail*.json (env: NI_PLANS_DIR, default: ./plans)\n\
                       --tables-dir <DIR>  Directory with gg/static.c128, gg/full.f64, gv/bos.c128, gv/query.f64 (env: NI_TABLES_DIR, default: ./tables)\n\
                       --assets-dir <DIR>  Directory containing softplus.txt (env: NI_ASSETS_DIR, default: ./assets)\n\
                       --softplus <FILE>   Explicit path to softplus.txt Chebyshev coefficients (env: NI_SOFTPLUS)\n\
                     Runtime tuning env vars:\n\
                       T1_GS=0 (default high-fidelity 8-stage GV+FO+HN+HS) | NI_FAST_BTS=1 | NI_GM_FINISH=1\n\
                       NI_RDIRECT=5 | NI_MLUT=1 | NI_ARG_GRAPH=1 | NI_PROF=0"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other} (pass --help for usage)").into()),
        }
    }
    Ok(ServerPaths { plans_dir, tables_dir, assets_dir, softplus_path, work_dir })
}

fn main()->Res<()> {
    let ni_paths = parse_server_paths()?;
    if let Some(ref wd) = ni_paths.work_dir { std::env::set_current_dir(wd)?; }
    #[allow(unused_unsafe)]
    if std::env::var_os("NI_TABLES_DIR").is_none() { unsafe { std::env::set_var("NI_TABLES_DIR", &ni_paths.tables_dir); } }
    let t0 = Instant::now();
    let chain = Chain::generate(&ChainSpec::n32sph())?;
    let n = chain.n;
    let slots = n/2;
    let kmax = 1usize;
    let mut setup = BtsSetup::n32_shipped();
    setup.raise_drops = vec![0,1,5];
    setup.k_max = kmax;
    setup.real = true;
    let mut sf = StcFirstSetup::n32_shipped();
    sf.cache_slots = 8;
    setup.level_budget=[3,3];setup.cts_alt_budget=0;
    let(u0,u1)=(16,20);
    // Revisit top 48 for a plan, narrower LT on the same modulus.
    // The product of mask scales is preserved exactly in binary.
    let mut plan=StcFirstPlan::new(&chain,&setup,&sf)?;
    let ct=&mut plan.dense.variants[0].cts;
    let scale=ct[1].nf;
    let scale2=ct[2].nf;
    let a=2f64.powi(u0);let b=2f64.powi(u1);
    let first2=pc_gpu::bts::dense::LtHost{
               geom:ct[1].geom,coeffs:Vec::new(),width:0,top:ct[1].top,
               nf:scale/a,end:LtEnd::ModDown};
    ct[1].nf=a*b;
    ct[2].nf=scale2/b;
    ct.insert(1,first2);
    assert_eq!(ct[1].nf*ct[2].nf*ct[3].nf,scale*scale2);
    for i in 1..4{
        println!("wide stage {i} at {} with {} mask bits",ct[i].top,ct[i].nf.log2());
    }
    let first_host=arrange(true,&chain,&mut plan,[6,3,3,3],[64,8,8,8])?;
    plan.dense.variants.swap(0,2);
    let ct=&mut plan.dense.variants[0].cts;
    let scale=ct[1].nf;
    let scale2=ct[2].nf;
    let a=2f64.powi(u0);let b=2f64.powi(u1);
    let first2=pc_gpu::bts::dense::LtHost{
               geom:ct[1].geom,coeffs:Vec::new(),width:0,top:ct[1].top,
               nf:scale/a,end:LtEnd::ModDown};
    ct[1].nf=a*b;
    ct[2].nf=scale2/b;
    ct.insert(1,first2);
    assert_eq!(ct[1].nf*ct[2].nf*ct[3].nf,scale*scale2);
    for i in 1..4{
        println!("wide stage {i} at {} with {} mask bits",ct[i].top,ct[i].nf.log2());
    }
    let ratio=ct[0].nf/first_host.nf;
    let expected=ct[0].nf*ct[1].nf;
    ct[0].nf=first_host.nf;ct[1].nf*=ratio;
    assert!((ct[0].nf*ct[1].nf/expected-1.).abs()<1.0e-14);
    let gm_first=arrange(true,&chain,&mut plan,[6,3,3,3],[64,8,8,8])?;
    plan.dense.variants.swap(0,2);
    assert_eq!((gm_first.top,gm_first.nf),(40,first_host.nf));
    assert_eq!(gm_first.geom,first_host.geom);
    assert!(gm_first.coeffs==first_host.coeffs);
    println!("gm bank matched {} coefficients",gm_first.coeffs.iter().map(Vec::len).sum::<usize>());
    drop(gm_first);
    plan.dense.variants.swap(0,1);
    let ct=&mut plan.dense.variants[0].cts;
    let scale=ct[1].nf;
    let scale2=ct[2].nf;
    let a=2f64.powi(u0);let b=2f64.powi(u1);
    let first2=pc_gpu::bts::dense::LtHost{
               geom:ct[1].geom,coeffs:Vec::new(),width:0,top:ct[1].top,
               nf:scale/a,end:LtEnd::ModDown};
    ct[1].nf=a*b;
    ct[2].nf=scale2/b;
    ct.insert(1,first2);
    assert_eq!(ct[1].nf*ct[2].nf*ct[3].nf,scale*scale2);
    for i in 1..4{
        println!("wide stage {i} at {} with {} mask bits",ct[i].top,ct[i].nf.log2());
    }
    let gs_ratio=ct[0].nf/first_host.nf;
    let expected=ct[0].nf*ct[1].nf;
    ct[0].nf=first_host.nf;ct[1].nf*=gs_ratio;
    assert!((ct[0].nf*ct[1].nf/expected-1.).abs()<1.0e-14);
    let gs_first=arrange(true,&chain,&mut plan,[6,3,3,3],[64,8,8,8])?;
    plan.dense.variants.swap(0,1);
    assert_eq!((gs_first.top,gs_first.nf),(48,first_host.nf));
    assert_eq!(gs_first.geom,first_host.geom);
    assert!(gs_first.coeffs==first_host.coeffs);
    println!("gs bank matched {} coefficients",gs_first.coeffs.iter().map(Vec::len).sum::<usize>());
    drop(gs_first);
    let mut geoms: Vec<LtGeom> = Vec::new();
    for v in &plan.dense.variants {
        geoms.extend(v.cts.iter().chain(&v.stc).map(|h| h.geom));
    }
    geoms.extend(plan.input.iter().map(|h| h.geom));
    geoms.extend(plan.sources.iter().flatten().map(|s| s.geom));
    let mut steps = rot_steps(&geoms,n);
    let rot_steps_extra=[1i64,72,-320,-384,-448,-512,768,496,-496,2,4,8,-256,-192,-128,-64,-56,-48,-40,-32,-24,-16,-8,16,24,32,64,128,192,256,384,512,1024,2048,4096,8192,16384];
    for v in rot_steps_extra{steps.insert(v);}
    let spec = KeySetSpec { relin: true, conj: true, rots: steps.iter().map(|&s|s.rem_euclid(32768)).collect::<BTreeSet<_>>().into_iter().map(|s| RotSpec { step: s, q_top: None }).collect(), encaps: true, lean: None };
    println!("[pc-bench] stcf host plan {:.1} s: entry limb {}, {} input stages, {} rotation keys", t0.elapsed().as_secs_f64(), plan.entry_top, plan.input.len(), steps.len());
    // ── non-interactive argmax: the unmodified StC-first plan on the same chain and key set, TFHE bundle ──
    let a_plan={
        let mut s=BtsSetup::n32_shipped();s.raise_drops=vec![0];s.k_max=1;s.real=true;s.level_budget=[3,3];s.cts_alt_budget=0;
        let mut f=StcFirstSetup::n32_shipped();f.cache_slots=8;
        StcFirstPlan::new(&chain,&s,&f)?
    };
    {
        let mut g:Vec<LtGeom>=Vec::new();
        for v in &a_plan.dense.variants{g.extend(v.cts.iter().chain(&v.stc).map(|h|h.geom));}
        g.extend(a_plan.input.iter().map(|h|h.geom));
        g.extend(a_plan.sources.iter().flatten().map(|s|s.geom));
        let have:BTreeSet<i64>=steps.iter().map(|&s|s.rem_euclid(32768)).collect();
        for s in rot_steps(&g,n){assert!(have.contains(&s.rem_euclid(32768)),"argmax plan needs rotation {s}");}
    }
    let sw=Switcher::load("tmp/tk")?;
    let _=(sw.ksk.masks(),sw.repack.cols());
    let params=sw.params.clone();
    let dev = Device::open()?;
    let cfg = MemCfg { k_max: kmax, pool: vec![PoolClass { k: 1, count: 1 }], events: 64, scratch_cts: 2 };
    let mut mp = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = mp.lay;
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();

    let aspec=KeySetSpec{relin:false,conj:true,rots:[1,64,4096,8192,16384].into_iter().map(|step|RotSpec{step,q_top:None}).collect(),encaps:false,lean:None};
    mp.reserve("keys",spec.bytes::<W>(&chain,KskLayout::Dense)?+aspec.bytes::<W>(&chain,KskLayout::Dense)?);
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, kmax)?);
    mp.reserve("ks.regen_a", pc_gpu::ks::KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    let rr_on=std::env::var("T1_RR").as_deref()==Ok("1");
    let ocfg = OpsCfg::default();
    if rr_on{mp.reserve("relin.rr",pc_gpu::relin::RelinRescaler::<W>::bytes(&chain,&lay,kmax)?);}
    Ops::<W>::reserve(&mut mp, &ocfg);
    let (req, mut wshape) = plan.mem::<W>()?;
    req.reserve(&mut mp);
    mp.reserve("bts.work", BtsWork::<W>::bytes(&lay, wshape));
    mp.reserve("bench.cts", 2 * pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(&lay, kmax)));
    println!("[pc-bench] MemPlan {}", mp.report());
    let count=32usize;
    let use_gs=std::env::var("T1_GS").map(|v|v!="0").unwrap_or(false);
    println!("[ni-opt] T1_GS active = {use_gs}");
    let numreg=120usize;
    let full_B=pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute,W>::words(&lay,1));

    let width=|ix:usize|if ix==31{16usize}else{48usize};
    let history_layout=|ix:usize,k:usize|{
        let nq=match(ix==31,k<if ix==31{8}else{16}){(true,true)=>15,(true,false)=>6,(false,true)=>if use_gs&&ix>=4{23}else{24},(false,false)=>7};
        pc_gpu::poly::Layout{n,nq,kp:0}
    };
    let history_bytes=(0..count).map(|ix|(0..width(ix)).map(|k|pc_cuda::Arena::bytes_for::<W>(
        CtBuf::<Compute,W>::words(&history_layout(ix,k),1))).sum::<usize>()).sum::<usize>();
    assert_eq!(history_bytes,(31*(48+28)+15+6-if use_gs{27*2}else{0})*8*2*65536*4);
    mp.reserve("em.cache",2*history_bytes);
    mp.reserve("cu.reg",(numreg+5)*pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute,W>::words(&lay,1)));
    mp.reserve("cu.groups",171*pc_gpu::ks::KeyGroup::bytes(1,true));
    let st=pc_core::scale::ScaleTables::precompute(&chain)?;
    let v=&plan.dense.variants[0];
    let mut ps=plan.dense.ps.clone();ps.amp=-16.;
    let (_,zout,wide)=EvalModPlan::<W>::program(&st,v.em_in,&ps,setup.evalmod_da_its)?;
    assert!(wide<=v.em_slots);
    assert_eq!((zout.nl,zout.top),(2,30));
    let extra=EvalModPlan::<W>::table_bytes(&st,&lay,v.em_in,&ps,setup.evalmod_da_its,kmax)?;
    let gm_v=&plan.dense.variants[2];
    let (_,gm_out,gm_wide)=EvalModPlan::<W>::program(&st,gm_v.em_in,&ps,setup.evalmod_da_its)?;
    assert!(gm_wide<=gm_v.em_slots);
    assert_eq!((gm_v.em_in.top,gm_out.nl,gm_out.top),(34,2,20));
    let gm_extra=EvalModPlan::<W>::table_bytes(&st,&lay,gm_v.em_in,&ps,setup.evalmod_da_its,kmax)?;
    let gs_v=&plan.dense.variants[1];
    let (_,gs_out,gs_wide)=EvalModPlan::<W>::program(&st,gs_v.em_in,&ps,setup.evalmod_da_its)?;
    assert!(gs_wide<=gs_v.em_slots);
    assert_eq!((gs_v.em_in.top,gs_out.nl,gs_out.top),(42,2,28));
    let gs_extra=EvalModPlan::<W>::table_bytes(&st,&lay,gs_v.em_in,&ps,setup.evalmod_da_its,kmax)?;
    mp.reserve("dl.angle",extra+gm_extra+gs_extra);
    let (a_nreg,a_npt,tmax)=(28usize,40usize,64usize);
    let (a_req,a_wshape)=a_plan.mem::<W>()?;
    a_req.reserve(&mut mp);
    mp.reserve("bts.work",BtsWork::<W>::bytes(&lay,a_wshape));
    Ops::<W>::reserve(&mut mp,&OpsCfg::default());
    mp.reserve("lab.cts",(a_nreg+a_npt+7)*pc_cuda::Arena::bytes_for::<W>(CtBuf::<Compute,W>::words(&lay,1)));
    let (nb,nl,tl)=(params.n_br,params.n_lwe,params.tv_len());
    let a_row=nb+1;
    mp.reserve("tfhe",pc_gpu::tfhe::TfheSwitch::bytes(n,&params,tmax));
    mp.reserve("lab.tfhe",4*(10*tmax*a_row+4*n+16*2*tl+64*4*tmax)+4*(1024*a_row+4*tmax*a_row+4*tmax*(nl+1))+(1<<20));
    println!("[ni] MemPlan with the argmax {}",mp.report());
    let arena = mp.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &mp)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &mp)?;
    let kplans = KsPlans::new(&arena, &ex.compute, &ctx, kmax)?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    if rr_on{
        ops.rr=Some(pc_gpu::relin::RelinRescaler::new(&arena,&ex.compute,&ctx,kmax)?);
        println!("fused relin activated");
    }
    let mut work = BtsWork::<W>::new(&arena, lay, wshape)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, KskLayout::Dense)?;

    let mut akeys=KeySet::<W>::carve(&arena,&chain,&aspec,KskLayout::Dense)?;
    let it=Instant::now();
    read_set(&mut keys,&ex.compute,&chain,"tmp/bk")?;
    read_set(&mut akeys,&ex.compute,&chain,"tmp/ak")?;
    let import_s=it.elapsed().as_secs_f64();
    let tb = Instant::now();
    let mut route = plan.build(&arena, &dev, &ex.compute, &ctx, &keys, ex.ks.stage_ptrs())?;
    ex.compute.sync()?;
    println!("[pc-bench] stcf route tables {:.1} s; arena used {:.1} of {:.1} GB", tb.elapsed().as_secs_f64(), arena.used_bytes() as f64 / 1e9, arena.capacity() as f64 / 1e9);
    let mut x = Ct::new(CtMeta::new(0, 1), CtBuf::<Compute, W>::new(&arena, "bench.cts", lay, kmax)?);
    let mut y = Ct::new(CtMeta::new(0, 1), CtBuf::<Compute, W>::new(&arena, "bench.cts", lay, kmax)?);
    use std::ffi::c_void;


    #[link(name="dj")]
    unsafe extern "C" {
        fn dj_begin(dest:*mut *mut c_void,q:*const u32,probe:*const c_void,stream:*mut c_void,stride:u32,lo:*mut i32)->i32;
        fn dj_apply(h:*mut c_void,stream:*mut c_void,stride:u64,x:*const c_void,y:*mut c_void)->i32;
        fn dj_end(h:*mut c_void)->i32;
    }
    let setup_pre=t0.elapsed().as_secs_f64();
    let first=&first_host;
    let geom=first.geom;
    println!("first {geom:?} nf {}",first.nf);
    assert_eq!((first.top,geom.b,geom.g,geom.offset,first.coeffs.len()),(50,64,1,0,64));
    assert!(chain.q.len()==51&&n==65536);
    let dim=first.top+1;
    let mut handle=std::ptr::null_mut();
    let mut lo=0i32;
    let stream=ex.compute.raw();
    let q=chain.q.iter().map(|&p|p as u32).collect::<Vec<_>>();
    let rr=(0..dim).collect::<Vec<_>>();
    let mut pt=vec![0u32;dim*n];
    for &j in &rr{pt[j*n+1]=1;}
    y.buf.upload_rows(&ex.compute,0,0,&rr,&pt)?;
    forward(&ctx,&ex.compute,&mut y.buf,Span::Q{top:first.top},Parts::C0)?;
    ex.compute.sync()?;
    unsafe{assert_eq!(dj_begin(&mut handle,q.as_ptr(),y.buf.r().base,stream,geom.stride as u32,&mut lo),0);}
    let zero=vec![vec![vec![0u64;n];dim]];
    let mut keymeta=CtMeta::new(pc_shadow::meta::level_from_top_limb(ctx.shape,first.top as u32)?,1).with_nf(first.nf);
    keymeta.slots=slots as u32;
    let ptmeta=PtMeta{level:keymeta.level,deg:1,nf:first.nf,tag:Default::default()};
    let keytimer=Instant::now();

    unsafe{assert_eq!(edge_dj(handle),0);}
    #[link(name="t1bcast")]
    unsafe extern "C"{
        fn broadcast_start(t:*const c_void,s:*mut c_void,p:*const u32,mode:i32,
                           bank:*mut *mut c_void)->i32;
        fn broadcast_apply(bank:*const c_void,s:*mut c_void,stride:u64,
                           x:*const c_void,y:*mut c_void,rows:i32,mode:i32,test:i32)->i32;
    }
    let bflag=std::env::var("T1_BCAST")?.parse::<i32>()?;
    assert!(matches!(bflag,1|2|5|6));
    let bmode=bflag&3;
    let mut bcheck=[bflag&4!=0;3];
    let bbytes=4usize*n*51*24*(if bmode==1{8}else{7});
    let mut bb=std::ptr::null_mut();
    let bt=Instant::now();
    unsafe{assert_eq!(broadcast_start(handle,stream,q.as_ptr(),bmode,&mut bb),0);}
    let bsecs=bt.elapsed().as_secs_f64();
    macro_rules! ordered_bank{($inp:expr,$rows:expr,$slot:expr,$dst:expr)=>{{
        let z=$inp;
        let target=$dst;
        let verify=bcheck[$slot];
        unsafe{
            if verify{
                assert_eq!(dj_apply(handle,stream,z.part_stride,z.base,target),0);
            }
            assert_eq!(broadcast_apply(bb,stream,z.part_stride,z.base,target,
                $rows,bmode,i32::from(verify)),0);
        }
        if verify{
            println!("bcast verify rows {} words {}",$rows,2*n*$rows);
            bcheck[$slot]=false;
        }
    }}}

    ex.compute.sync()?;
    let key_s=keytimer.elapsed().as_secs_f64();
    let setup_s=t0.elapsed().as_secs_f64();
    let key_b=n*dim*3*geom.b*4;
    let perm_b=geom.b*n*4;
    println!("weighted setup {key_s}s, {key_b} bytes plus {perm_b}, permutation mask {lo}");

    use pc_gpu::ks::KeyGroup;
    use pc_gpu::rotate::{rotate,conjugate,KsCfg};
    use pc_gpu::ntt::{forward,Span,Parts};
    use pc_gpu::ops::Pt;
    use pc_shadow::PtMeta;
    let kc=KsCfg{plans:&kplans,source:KskSource::Regen};
    let rk=KeyGroup::new(&arena,&ex.compute,n,&[keys.relin()?],ex.ks.stage_ptrs())?;
    let cj=KeyGroup::new(&arena,&ex.compute,n,&[keys.conj()?],ex.ks.stage_ptrs())?;
    let mut rot=BTreeMap::new();
    for step in rot_steps_extra {
        rot.insert(step,KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(step)?],ex.ks.stage_ptrs())?);
    }
    let use_sum=std::env::var("T1_SUM").as_deref()==Ok("1");
    let use_hoist=std::env::var("T1_HOIST").as_deref()==Ok("1");
    let qsteps=[64i64,128,192];let asteps=[8i64,-56,16,-48,24,-40];
    let vsteps=[512i64,-16,496];
    let vgroup=KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(512)?,keys.rot(-16)?,keys.rot(496)?],ex.ks.stage_ptrs())?;
    let attsteps=[-64i64,-128,-192,-256,-320,-384,-448];
    let attgroup=KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(-64)?,keys.rot(-128)?,keys.rot(-192)?,keys.rot(-256)?,keys.rot(-320)?,keys.rot(-384)?,keys.rot(-448)?],ex.ks.stage_ptrs())?;
    let qkg=[256i64,512,768];
    let qk_keys=qkg.map(|s|&rot[&s]);
    let qk_aut=qkg.map(|s|pc_core::galois::rotation_galois(s,n).unwrap());
    let qk_steps=qkg.map(Some);
    let qgroup=KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(64)?,keys.rot(128)?,keys.rot(192)?],ex.ks.stage_ptrs())?;
    let agroup=KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(8)?,keys.rot(-56)?,keys.rot(16)?,keys.rot(-48)?,keys.rot(24)?,keys.rot(-40)?],ex.ks.stage_ptrs())?;
    let g8steps=[8i64,16,24];
    let g8group=KeyGroup::new(&arena,&ex.compute,n,&[keys.rot(8)?,keys.rot(16)?,keys.rot(24)?],ex.ks.stage_ptrs())?;
    let av_shift=[-64i64,-128,-192];
    let av_keys=av_shift.map(|delta|&rot[&delta]);
    let av_aut=av_shift.map(|delta|pc_core::galois::rotation_galois(delta,n).unwrap());
    let av_steps=av_shift.map(Some);
    let shift_table:[Vec<i64>;13]=[vec![8, 16, 24],vec![-8, 8, 16],vec![-16, -8, 8],vec![-24, -16, -8],vec![8, 16, 24, 32, 40, 48, 56],vec![-8, 8, 16, 24, 32, 40, 48],vec![-16, -8, 8, 16, 24, 32, 40],vec![-24, -16, -8, 8, 16, 24, 32],vec![1024, 2048, 3072],vec![4096, 8192, 12288],vec![16, 32, 48],vec![-16, 32, 16],vec![256, 512, 768]];
    let gv_group=std::env::var("T1_GV_GROUP")?.parse::<usize>()?;
    assert!((1..8).contains(&gv_group));
    let mut extended=Vec::new();
    for group in &shift_table{
        let mut g:Vec<&dyn pc_gpu::ks::KsKeyRef>=Vec::new();
        for &d in group{g.push(keys.rot(d)?);}
        extended.push(KeyGroup::new(&arena,&ex.compute,n,&g,ex.ks.stage_ptrs())?);
    }
    let mut regs=Vec::new();
    for _ in 0..numreg {
        regs.push(Some(Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"cu.reg",lay,1)?)));
    }
    let mut events=Vec::new();
    for _ in 0..40 {events.push(Event::timing(&dev)?);}
    let enc=Encoder::new(&chain);
    let mut even=EvalModPlan::new(&arena,&ex.compute,&ctx,EmMode::Real,v.em_in,&ps,setup.evalmod_da_its,keys.conj()?,keys.relin()?,ex.ks.stage_ptrs(),kmax,setup.em_relin)?;
    even.fuse_rescale=true;
    even.attach_level_keys(&arena,&ex.compute,&ctx,&keys,ex.ks.stage_ptrs())?;
    let mut gm_even=EvalModPlan::new(&arena,&ex.compute,&ctx,EmMode::Real,gm_v.em_in,&ps,setup.evalmod_da_its,keys.conj()?,keys.relin()?,ex.ks.stage_ptrs(),kmax,setup.em_relin)?;
    gm_even.fuse_rescale=true;
    gm_even.attach_level_keys(&arena,&ex.compute,&ctx,&keys,ex.ks.stage_ptrs())?;
    let mut gs_even=EvalModPlan::new(&arena,&ex.compute,&ctx,EmMode::Real,gs_v.em_in,&ps,setup.evalmod_da_its,keys.conj()?,keys.relin()?,ex.ks.stage_ptrs(),kmax,setup.em_relin)?;
    gs_even.fuse_rescale=true;
    gs_even.attach_level_keys(&arena,&ex.compute,&ctx,&keys,ex.ks.stage_ptrs())?;
    let gj:Value=serde_json::from_slice(&std::fs::read(format!("{}/gm.json", ni_paths.plans_dir))?)?;
    assert!(gj["maximum"].as_f64().unwrap()<2.0e-13);
    let mask_top=18usize;
    let msk_nf=ctx.scale.sf(mask_top as i32)?;
    let msk_meta=PtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,mask_top as u32)?,deg:1,nf:msk_nf,tag:Default::default()};
    let vec_mask=(0..slots).map(|i|{
        let j=(i+slots-1)%slots;
        if j%16384>=14336 {Complex::new(0.,0.)} else if j<16384 {Complex::new(0.25,0.)} else {Complex::new(0.,0.25)}
    }).collect::<Vec<_>>();
    let mut gj_store=CtBuf::<Compute,W>::new(&arena,"cu.reg",lay,5)?;
    let mut gj_masks=Vec::new();
    let gj_rows=(0..=mask_top).collect::<Vec<_>>();
    let gj_words=n*gj_rows.len();
    assert_eq!(gj_words,19*65536);
    assert!(gj_store.buf.len()>=31*gj_words);
    for layer in 0..31usize{
        let rho=gj["layers"][layer.to_string()]["rho"].as_f64().unwrap();
        assert!(rho.is_finite()&&rho>0.);
        let shifted=vec_mask.iter().map(|z|Complex::new(z.re*rho,z.im)).collect::<Vec<_>>();
        let plain=enc.encode_slots(&shifted,slots,mask_top,Payload::Complex,msk_nf)?;
        let vals=plain.iter().flatten().map(|&i|i as W).collect::<Vec<_>>();
        x.buf.upload_rows(&ex.compute,0,0,&gj_rows,&vals)?;
        forward(&ctx,&ex.compute,&mut x.buf,Span::Q{top:mask_top},Parts::C0)?;
        gj_store.buf.copy_from_at(&ex.compute,layer*gj_words,&x.buf.buf,0,gj_words)?;
        // SAFETY: each mask's 19 Q rows are entirely within this arena.
        let addr=unsafe{gj_store.r().base.cast::<u32>().add(layer*gj_words).cast()};
        gj_masks.push(unsafe{Pt::from_raw(msk_meta,addr)});
    }
    ex.compute.sync()?;

    let mut caches=Vec::new();
    for _ix in 0..count{
        let mut bank=Vec::new();
        for k in 0..width(_ix){
            let z=CtBuf::<Compute,W>::new(&arena,"em.cache",history_layout(_ix,k),1)?;
            assert_eq!(z.r().part_stride as usize,history_layout(_ix,k).nq*n);
            bank.push(Ct::new(CtMeta::new(0,1),z));
        }
        caches.push(bank);
    }
    let mut cold=Vec::new();
    for _ix in 0..count{
        let mut bank=Vec::new();
        for k in 0..width(_ix){
            let z=CtBuf::<Compute,W>::new(&arena,"em.cache",history_layout(_ix,k),1)?;
            assert_eq!(z.r().part_stride as usize,history_layout(_ix,k).nq*n);
            bank.push(Ct::new(CtMeta::new(0,1),z));
        }
        cold.push(bank);
    }
    let acj=KeyGroup::new(&arena,&ex.compute,n,&[akeys.conj()?],ex.ks.stage_ptrs())?;
    let mut ar=BTreeMap::new();
    for j in [1i64,64,4096,8192,16384]{
        ar.insert(j,KeyGroup::new(&arena,&ex.compute,n,&[akeys.rot(j)?],ex.ks.stage_ptrs())?);
    }
    let a_route=a_plan.build(&arena,&dev,&ex.compute,&ctx,&keys,ex.ks.stage_ptrs())?;
    let mut a_ops=Ops::new(&arena,&dev,&ex.compute,&ctx,OpsCfg::default())?;
    let mut a_work=BtsWork::<W>::new(&arena,lay,a_wshape)?;
    let mut a_regs:Vec<Ct<'_,W>>=Vec::new();
    for _ in 0..a_nreg+a_npt{a_regs.push(Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?));}
    let mut a_spare=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_kin=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_kconj=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_klift=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_kre=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_kout=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut m3_pt_l0k=Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&arena,"lab.cts",lay,1)?);
    let mut ts=pc_gpu::tfhe::TfheSwitch::new(&arena,&dev,&ex.compute,&sw,tmax)?;
    let blt=pc_cuda::blas::Lt::new(&dev)?;
    let al=|w:usize|arena.alloc::<Compute,u32>("lab.tfhe",w);
    let mut d_w=al(tmax*a_row)?;let mut d_p=al(tmax*a_row)?;let mut d_q=al(tmax*a_row)?;let mut d_e=al(tmax*a_row)?;
    let mut d_f=al(tmax*a_row)?;let mut d_g=al(tmax*a_row)?;let mut d_o=al(tmax*a_row)?;let mut d_r=al(tmax*a_row)?;
    let mut d_x=al(tmax*(nl+1))?;let mut d_xa=al(tmax*(nl+1))?;let mut d_xb=al(tmax*(nl+1))?;
    let mut d_h=al(tmax*a_row)?;let mut d_k=al(tmax*a_row)?;let mut d_s=al(1024*a_row)?;let mut d_bits=al(32*a_row)?;
    let mut d_pos=al(4*n)?;let mut d_idx=al(64*4*tmax)?;let mut d_tv=al(16*2*tl)?;
    ex.compute.sync()?;
    println!("[ni] argmax route, registers and TFHE switch built; arena used {:.2} of {:.2} GB",arena.used_bytes() as f64/1e9,arena.capacity() as f64/1e9);
    arena.freeze();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));

    let nq = ctx.shape.n_q;
    #[link(name="cq")]
    unsafe extern "C"{fn track_begin()->i32;fn track_end(name:*const u8)->i32;}
    #[link(name="fullmask")]
    unsafe extern "C" {
        fn em_start(out:*mut *mut c_void,ptrs:*const *const c_void,q:*const u32,r:*const u32,bytes:*mut usize)->i32;
        fn em_pos(ctx:*mut c_void,st:*mut c_void,n:u32)->i32;
        fn em_row(ctx:*mut c_void,st:*mut c_void,layer:u32)->i32;
        fn em_end(ctx:*mut c_void)->i32;
    }
    #[link(name="t1cn")]
    unsafe extern "C" {
        fn cv_start(dest:*mut *mut c_void,size:*mut u64,probe:*const u32)->i32;
        fn ee_handoff(handle:*mut c_void,st:*mut c_void,source:*const c_void)->i32;
        fn ee_info(metrics:*mut usize)->i32;
        fn ed_skip(handle:*mut c_void)->*const c_void;
        fn cv_destroy(handle:*mut c_void);
        fn cv_layer(handle:*mut c_void,stream:*mut c_void,index:i32)->i32;
        fn cv_run(handle:*mut c_void,stream:*mut c_void,h:*const c_void,stride:u64,dest:*mut c_void)->i32;
    }
    use std::io::{Read,Write};
    let profile=false;let audit=false;let degree=31usize;
    assert!(cfg!(target_endian="little"));
    let cfg:Value=serde_json::from_slice(&std::fs::read(format!("results/eh/h{degree}mask.json"))?)?;
    let w=|k:&str|cfg["width"][k].as_u64().unwrap()as usize;
    let ktop=w("k");let qtop=w("qk");let prod=w("product");
    let kg=cfg["gain"]["key"].as_f64().unwrap();let vg=cfg["gain"]["value"].as_f64().unwrap();
    let mut verified=0usize;
    let taps=false;
    let wall=Event::timing(&dev)?;let done=Event::timing(&dev)?;
    let mut memory=Vec::new();
    let doc:Value=serde_json::from_slice(&std::fs::read("results/ee/gprogram.json")?)?;
    let mask_bytes=std::fs::read(format!("tmp/ee/h{degree}masks.c128"))?;
    macro_rules! take{($n:expr)=>{(0..$n).map(|_|regs.pop().unwrap().unwrap()).collect::<Vec<_>>()}}
    macro_rules! reg{()=>{regs.pop().unwrap().unwrap()}}
    let mut spare=reg!();let mut banks=take!(29);let mut fields=take!(6);
    let mut r=reg!();let mut a=reg!();let mut b=reg!();let mut c=reg!();let mut d=reg!();
    let mut e=reg!();let mut sum=reg!();let mut diff=reg!();let mut odd=reg!();
    let ea_doc:Value=serde_json::from_slice(&std::fs::read(format!("results/em/p{degree}.json"))?)?;
    let parts=["early","late"].map(|k|{
        let d=&ea_doc[k];
        assert!(regs.len()>d["regs"].as_u64().unwrap()as usize);
        let code=d["insns"].as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>();
        let marks:BTreeMap<usize,String>=d["marks"].as_object().unwrap().iter().map(|(k,v)|(v.as_u64().unwrap() as usize,k.clone())).collect();
        (code,marks)
    });
    let boost=doc["boost"].as_u64().unwrap()as usize;
    let loss=doc["loss"].as_u64().unwrap()as usize;
    let raw=std::fs::read("tmp/ee/bos.c64")?;
    let ranges:Vec<usize>=serde_json::from_value(cfg["ranges"].clone())?;
    let mut insertion=reg!();let mut rows=take!(4);
    let mut tmp=take!(8);let mut aux=take!(5);
    let mut moment=reg!();let mut pad=reg!();let mut partrot=reg!();
    let mut xt=Some(reg!());
    assert!(regs.len()>=12&&ranges.len()==29);
    let mut fill_s=Vec::new();
    let mut layer_s=Vec::new();let mut mask_s=Vec::new();
    let mut mem=[0u64;5];let mut bridge=std::ptr::null_mut();
    let tick=Instant::now();
    let mut probe=vec![0u32;5*n];let ids=[0usize,1,2,3,4];
    for i in ids{probe[i*n+1]=1;}
    y.buf.upload_rows(&ex.compute,0,0,&ids,&probe)?;
    forward(&ctx,&ex.compute,&mut y.buf,Span::Q{top:4},Parts::C0)?;
    let roots=y.buf.download_rows(&ex.compute,0,0,&ids)?;
    ex.compute.sync()?;
    unsafe{assert_eq!(cv_start(&mut bridge,mem.as_mut_ptr(),roots.as_ptr()),0);}
    let bridge_s=tick.elapsed().as_secs_f64();
    #[link(name="t1out")]
    unsafe extern "C" {
        fn ee_result(p:*mut c_void)->*const c_void;
        fn ed_pass(p:*mut c_void,st:*mut c_void,source:*const c_void)->i32;
        fn dw_begin(out:*mut *mut c_void,freq:*const u32,metrics:*mut usize)->i32;
        fn dw_load(p:*mut c_void,site:i32,index:i32,amp:i32,mode:i32,st:*mut c_void)->i32;
        fn dw_apply(p:*mut c_void,st:*mut c_void,x:*const c_void,y:*const c_void,stride:usize,graph:i32)->i32;
        fn dw_end(p:*mut c_void)->i32;
    }
    let tables=(0..31).map(|i|serde_json::from_slice::<Value>(&std::fs::read(format!("results/ee/tables_{i}.json")).unwrap()).unwrap()).collect::<Vec<_>>();
    let stamp=Instant::now();

    ex.compute.sync()?;
    let mut projection=std::ptr::null_mut();
    let mut metrics=[0usize;4];
    unsafe{assert_eq!(dw_begin(&mut projection,roots.as_ptr(),metrics.as_mut_ptr()),0);}
    let dw_setup=stamp.elapsed().as_secs_f64();
    let mut dw_load_s=Vec::new();
    let setup_time=t0.elapsed().as_secs_f64();
    println!("bridge setup {bridge_s} size {mem:?}");
    let entry=route.entry_level(ctx.shape)?;
    let bottom=pc_shadow::meta::level_from_top_limb(ctx.shape,1)?;
    let mut request=CtMeta::new(entry,1).with_nf(ctx.scale.sf(plan.entry_top as i32)?);
    request.slots=slots as u32;
    let mut actual=CtMeta::new(bottom,1).with_nf(ctx.scale.sf(1)?);
    actual.slots=slots as u32;
    let call=Route{cf:Some(7),stc_first:true,real:true,..Route::dense()};
    route.setup.merge_s2d=true;
    let gm_call=Route{cf:Some(7),raise_drop:5,stc_first:true,real:true,..Route::dense()};
    let gm_pt=PtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,40)?,deg:1,nf:first.nf,tag:Default::default()};
    #[link(name="t1gm")]
    unsafe extern "C" {
        fn gm_begin(q:*const u32)->i32;
        fn gm_apply(t:*mut c_void,s:*mut c_void,stride:u64,x:*const c_void,y:*mut c_void,test:i32)->i32;
    }
    unsafe{assert_eq!(gm_begin(q.as_ptr()),0);}
    let gs_call=Route{cf:Some(7),raise_drop:1,stc_first:true,real:true,..Route::dense()};
    let gs_pt=PtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,48)?,deg:1,nf:first.nf,tag:Default::default()};
    #[link(name="t1hs_opt")]
    unsafe extern "C" {
        fn gs_begin(q:*const u32)->i32;
        fn gs_apply(t:*mut c_void,s:*mut c_void,stride:u64,x:*const c_void,y:*mut c_void,test:i32)->i32;
    }
    unsafe{assert_eq!(gs_begin(q.as_ptr()),0);}
    let gs_check=std::env::var("T1_GS")?=="2";
    let gm_check=std::env::var("T1_GM")?=="2";

    let relabel=|ct:&mut Ct<'_,W>,top:usize|->Res<()>{
        assert!(ct.top(ctx.shape)?>=top&&ct.meta.deg==1);
        ct.meta.level=pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?;
        ct.meta.nf=ctx.scale.sf(top as i32)?;
        Ok(())
    };
    macro_rules! one{($z:expr)=>{std::slice::from_mut($z)}}
    macro_rules! roll{($src:expr,$d:expr,$dst:expr)=>{{
        let j=($d)as i64;rotate(&ctx,&mut ex,kc,&sh,&rot[&j],$src,j,$dst)?;
    }}}
    macro_rules! accum{($dst:expr,$src:expr)=>{ops.add_inplace(&ctx,&mut ex,&sh,one!($dst),&[$src])?}}
    macro_rules! add{($dst:expr,$u:expr,$v:expr)=>{ops.add(&ctx,&mut ex,&sh,one!($dst),&[$u],&[$v])?}}
    macro_rules! sub{($dst:expr,$u:expr,$v:expr)=>{ops.sub(&ctx,&mut ex,&sh,one!($dst),&[$u],&[$v])?}}
    macro_rules! settle{($ct:expr)=>{ops.rescale(&ctx,&mut ex,&sh,one!($ct))?}}
    macro_rules! sample{($($tt:tt)*)=>{}}
    macro_rules! ec_phase{($k:expr)=>{{
        let p=format!("em/{}",$k);unsafe{pc_gpu::hw_scope(0,p.as_ptr(),p.len());}
    }}}
    let mut er_pending=[std::env::var("T1_ER")?=="2";3];
    // Test one complete encrypted input at each entry height. Copy the
    // current limbs into the retired pre-bank scratch. Only aggregate
    // equality counts are logged. No logits or inputs are exported.
    macro_rules! er_lift{
        ($op:ident,$slot:expr,$z:expr,$ct:ident,$cx:ident,$k:ident)=>{{
            assert_eq!($k,1);
            let checking=er_pending[$slot];
            let rows=1+$ct.top(ctx.shape)?;
            if checking{
                assert_eq!(spare.buf.r().part_stride,64*65536);
                assert_eq!($ct.buf.r().part_stride,64*65536);
                assert_ne!($ct.buf.r().base,spare.buf.r().base);
                for i in [0,64*65536]{
                    spare.buf.buf.copy_from_at(&$cx.ex.compute,i,&$ct.buf.buf,i,rows*65536)?;
                }
                $op.fuse_rescale=false;
                $op.run(&mut $cx,&mut spare.buf,$k)?;
                $op.fuse_rescale=true;
            }
            $op.run(&mut $cx,&mut $ct.buf,$k)?;
            if checking{
                let words=($z.top as usize+1)*65536;
                let mut bad=0;
                for i in [0,64*65536]{
                    let x=$ct.buf.buf.download_range(&$cx.ex.compute,i,words)?;
                    let y=spare.buf.buf.download_range(&$cx.ex.compute,i,words)?;
                    bad+=x.iter().zip(y.iter()).filter(|(a,b)|a!=b).count();
                }
                println!("er match entry {} exit {} words {} different {}",rows-1,$z.top,2*words,bad);
                er_pending[$slot]=false;
            }
        }}
    }
    macro_rules! ec_lift{
        ($ct:expr)=>{ec_lift!($ct,false)};
        ($ct:expr,$joint:expr)=>{{
        let mut state=route.begin_meta(&ctx,&request,1,&call,true)?;
        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
        let boot=$ct;
        forward(&ctx,&cx.ex.compute,&mut boot.buf,Span::Q{top:1},Parts::Both)?;
        let tg=one!(boot);
                            route.mod_raise(&mut cx,&mut state,tg)?;
                    
                    let inp=tg[0].buf.r();
                    ordered_bank!(inp,51,0,spare.buf.w().base);
                    std::mem::swap(&mut tg[0].buf,&mut spare.buf);
                    tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&ptmeta)?.out;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                    for l in 1..state.n_cts{route.cts_stage(&mut cx,&state,tg,l)?;
                        if l==1{
                            assert_eq!(tg[0].meta.deg,2);
                            assert_eq!(tg[0].top(ctx.shape)?,48);
                            tg[0].meta.deg=1;
                        }
                    }
                    
                    let ct=&mut tg[0];let k=ct.k();
                    assert_eq!((ct.top(ctx.shape)?,ct.meta.deg as i32,ct.meta.nf),(v.em_in.top as usize,v.em_in.nl,v.em_in.nf));
                    er_lift!(even,0,zout,ct,cx,k);
                    ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,zout.top as u32)?,deg:zout.nl as u8,nf:zout.nf,..ct.meta.clone()};
                    
                    if $joint{
                        assert_eq!((ct.top(ctx.shape)?,ct.meta.deg,ct.k()),(30,2,1));
                        ct.meta.slots=state.old_slots;
                    }else{
                    route.stc_first_output(&mut cx,&state,tg)?;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;

        assert_eq!(boot.top(ctx.shape)?,28);
        assert!((boot.meta.nf/ctx.scale.sf(28)?-1.).abs()<1.0e-7);
                    }
    }}}
    macro_rules! gs_lift{($ct:expr,$probe:expr)=>{{
        let mut state=route.begin_meta(&ctx,&request,1,&gs_call,true)?;
        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
        let boot=$ct;
        forward(&ctx,&cx.ex.compute,&mut boot.buf,Span::Q{top:1},Parts::Both)?;
        let tg=one!(boot);
                            route.mod_raise(&mut cx,&mut state,tg)?;
                    
                    let inp=tg[0].buf.r();
                    let verify=$probe;
                    if verify{
                    unsafe{
                        if verify{assert_eq!(dj_apply(handle,stream,inp.part_stride,inp.base,spare.buf.w().base),0);}
                        assert_eq!(gs_apply(handle,stream,inp.part_stride,inp.base,spare.buf.w().base,i32::from(verify)),0);
                    }
                    }else{ordered_bank!(inp,49,2,spare.buf.w().base);}
                    if verify{println!("gs verify prefix words {}",49*2*n);}
                    std::mem::swap(&mut tg[0].buf,&mut spare.buf);
                    tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&gs_pt)?.out;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                    for l in 1..state.n_cts{route.cts_stage(&mut cx,&state,tg,l)?;
                        if l==1{
                            assert_eq!(tg[0].meta.deg,2);
                            assert_eq!(tg[0].top(ctx.shape)?,46);
                            tg[0].meta.deg=1;
                        }
                    }
                    
                    let ct=&mut tg[0];let k=ct.k();
                    assert_eq!((ct.top(ctx.shape)?,ct.meta.deg as i32),(gs_v.em_in.top as usize,gs_v.em_in.nl));
                    assert!((ct.meta.nf/gs_v.em_in.nf-1.).abs()<1.0e-14);
                    er_lift!(gs_even,2,gs_out,ct,cx,k);
                    ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,gs_out.top as u32)?,deg:gs_out.nl as u8,nf:gs_out.nf,..ct.meta.clone()};
                    
        assert_eq!((ct.top(ctx.shape)?,ct.meta.deg,ct.k()),(28,2,1));
        ct.meta.slots=state.old_slots;
    }}}
    macro_rules! gm_lift{($ct:expr,$test:expr)=>{{
        let mut state=route.begin_meta(&ctx,&request,1,&gm_call,true)?;
        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
        let boot=$ct;
        forward(&ctx,&cx.ex.compute,&mut boot.buf,Span::Q{top:1},Parts::Both)?;
        let tg=one!(boot);
                            route.mod_raise(&mut cx,&mut state,tg)?;
                    
                    let inp=tg[0].buf.r();
                    let checking=$test;
                    if checking{
                    unsafe{
                        if checking{
                            assert_eq!(dj_apply(handle,stream,inp.part_stride,inp.base,spare.buf.w().base),0);
                        }
                        assert_eq!(gm_apply(handle,stream,inp.part_stride,inp.base,spare.buf.w().base,i32::from(checking)),0);
                    }
                    }else{ordered_bank!(inp,41,1,spare.buf.w().base);}
                    if checking{println!("gm verify prefix words {}",41*2*n);}
                    std::mem::swap(&mut tg[0].buf,&mut spare.buf);
                    tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&gm_pt)?.out;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                    for l in 1..state.n_cts{route.cts_stage(&mut cx,&state,tg,l)?;
                        if l==1{
                            assert_eq!(tg[0].meta.deg,2);
                            assert_eq!(tg[0].top(ctx.shape)?,38);
                            tg[0].meta.deg=1;
                        }
                    }
                    
                    let ct=&mut tg[0];let k=ct.k();
                    assert_eq!((ct.top(ctx.shape)?,ct.meta.deg as i32),(gm_v.em_in.top as usize,gm_v.em_in.nl));
                    assert!((ct.meta.nf/gm_v.em_in.nf-1.).abs()<1.0e-14);
                    er_lift!(gm_even,1,gm_out,ct,cx,k);
                    ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,gm_out.top as u32)?,deg:gm_out.nl as u8,nf:gm_out.nf,..ct.meta.clone()};
                    
                    route.stc_first_output(&mut cx,&state,tg)?;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;

        assert_eq!(boot.top(ctx.shape)?,18);
        assert!((boot.meta.nf/ctx.scale.sf(18)?-1.).abs()<1.0e-7);
    }}}
    let mlanes=std::env::var("T1_MLANES")?.parse::<usize>()?;
    assert!(mlanes==1||mlanes==2);
    assert!(rk.reads_in_place(KskSource::Regen));
    let mshape:[(&str,usize,&[usize],usize,&[usize],usize);59]=[
        ("rot",18,&[0],1,&[0],1),
("add",18,&[0, 1],2,&[0, 1],2),
("rot",18,&[2],1,&[2],1),
("add",18,&[2, 1],3,&[2, 1],3),
("rot",18,&[3],1,&[3],1),
("add",18,&[3, 1],2,&[3, 1],2),
("rot",18,&[2],1,&[2],1),
("add",18,&[2, 1],3,&[2, 1],3),
("add",18,&[0, 0],1,&[0, 0],1),
("add",18,&[1, 1],0,&[1, 1],0),
("add",18,&[0, 0],1,&[0, 0],1),
("add",18,&[1, 1],0,&[1, 1],0),
("sub",18,&[0, 3],1,&[0, 3],1),
("mask",16,&[1],0,&[1],0),
("rot",16,&[0],1,&[0],1),
("add",16,&[0, 1],2,&[0, 1],2),
("twosq",16,&[3],0,&[3],11),
("ws",16,&[3],1,&[3],12),
("add",16,&[0, 1],4,&[11, 12],4),
("twosq",14,&[4],1,&[4],12),
("ws",14,&[0, 3],4,&[11, 3],4),
("add",14,&[1, 4],5,&[12, 4],5),
("ws",14,&[0, 3],1,&[11, 3],12),
("add",14,&[5, 1],4,&[5, 12],4),
("ws",13,&[5, 0, 3],1,&[5, 11, 3],12),
("mul",13,&[5, 4],6,&[5, 4],13),
("add",13,&[6, 1],4,&[13, 12],4),
("ws",16,&[3],1,&[3],1),
("mul",14,&[2, 1],6,&[2, 1],6),
("ws",14,&[2],1,&[2],1),
("ws",14,&[0, 3],2,&[11, 3],2),
("pair",13,&[5, 6, 1, 2],0,&[5, 6, 1, 2],0),
("mul",11,&[4, 0],1,&[4, 0],1),
("conj",11,&[1],0,&[1],0),
("add",11,&[1, 0],2,&[1, 0],2),
("sub",11,&[0, 1],3,&[0, 1],3),
("i",11,&[3],0,&[3],0),
("twosq",10,&[2],1,&[2],1),
("ws",10,&[0],3,&[0],3),
("twosq",8,&[1],4,&[1],4),
("ws",8,&[1],5,&[1],5),
("add",8,&[4, 5],6,&[4, 5],6),
("twosq",7,&[6],5,&[6],5),
("ws",7,&[4, 1],6,&[4, 1],6),
("add",7,&[5, 6],7,&[5, 6],7),
("ws",5,&[5, 4, 1],6,&[5, 4, 1],6),
("mul",5,&[5, 7],8,&[5, 7],8),
("add",5,&[8, 6],7,&[8, 6],7),
("add",10,&[1, 1],6,&[1, 1],14),
("mul",8,&[3, 6],8,&[3, 14],16),
("ws",8,&[3],6,&[3],14),
("ws",8,&[1],9,&[1],9),
("pair",7,&[4, 8, 6, 9],10,&[4, 16, 14, 9],10),
("ws",7,&[4, 3],6,&[4, 3],14),
("ws",7,&[4, 1],3,&[4, 1],3),
("pair",5,&[5, 10, 6, 3],1,&[5, 10, 14, 3],16),
("ws",5,&[5, 0],3,&[5, 0],3),
("ws",5,&[5, 2],0,&[5, 2],0),
("pair",4,&[1, 7, 3, 0],2,&[16, 7, 3, 0],2),
    ];
    let mut mplan=MemPlan::build::<W,M>(&chain,MemCfg{k_max:1,pool:Vec::new(),events:32,scratch_cts:2})?;
    mplan.reserve("ks.regen_a",pc_gpu::ks::KsWork::<W>::regen_bytes(&lay,chain.dnum()));
    mplan.reserve("relin.rr",pc_gpu::relin::RelinRescaler::<W>::bytes(&chain,&lay,1)?);
    Ops::<W>::reserve(&mut mplan,&OpsCfg::default());
    let marena=mplan.allocate(&dev)?;
    let mut mex=Executor::<W>::new(&dev,&marena,&mplan)?;
    mex.ks.carve_regen(&marena,&lay)?;
    let mut mops=Ops::new(&marena,&dev,&mex.compute,&ctx,OpsCfg::default())?;
    mops.rr=Some(pc_gpu::relin::RelinRescaler::new(&marena,&mex.compute,&ctx,1)?);
    let mready=pc_cuda::Event::new(&dev)?;
    let mpower=pc_cuda::Event::new(&dev)?;
    let mcube=pc_cuda::Event::new(&dev)?;
    let mdone=pc_cuda::Event::new(&dev)?;
    mex.compute.sync()?;
    marena.freeze();

    macro_rules! mparallel{($code:expr,$retag:expr,$mask:expr,$fold:expr,$pair:expr,$square:expr)=>{{
        let (fold_ops,fold_pair,fold_square)=($fold,$pair,$square);
        let mut last_reg=0;
        let program:&[Op]=$code;
        let mut skip=0;
        for (index,op) in program.iter().enumerate(){
            if index<skip{continue;}
            // Events before the first operation of each parallel region.
            if index==8 || index==39{
                ex.join_aux()?;
                mready.record(&ex.compute)?;
                mex.compute.wait(&mready)?;
            }
            if index==40{ex.join_aux()?;mpower.record(&ex.compute)?;}
            if index==43{ex.join_aux()?;mcube.record(&ex.compute)?;}
            if index==52{mex.compute.wait(&mpower)?;}
            if index==55{mex.compute.wait(&mcube)?;}
            if index==30 || index==58{
                mex.join_aux()?;
                mdone.record(&mex.compute)?;
                ex.compute.wait(&mdone)?;
            }
            let side=(16..=26).contains(&index)||(48..=57).contains(&index);
            let (lane_ex,lane_ops)=if side{(&mut mex,&mut mops)}else{(&mut ex,&mut ops)};
            if fold_ops{
                let chain=t1_run(program,$retag,index);
                let rotate=t1_rotadd(program,$retag,index);
                if chain>=2 || rotate{
                    let len=if rotate{2}else{chain};
                    skip=index+len;
                    let end=&program[skip-1];
                    let dst=end.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let from=regs[op.read[0]].as_ref();
                    if rotate{
                        pc_gpu::rotate::rotate_sum(&ctx,lane_ex,kc,&sh,&rot[&op.shift],from.unwrap(),&[op.shift],&mut ct)?;
                    }else{
                        assert_eq!(from.is_none(),dst==op.read[0]);
                        lane_ops.t1_double(&ctx,lane_ex,&sh,&mut ct,from,chain)?;
                    }
                    assert_eq!(ct.top(ctx.shape)?,end.top);
                    assert_eq!(ct.meta.deg,1);
                    assert!((ct.meta.nf/ctx.scale.sf(end.top as i32)?-1.).abs()<1e-6);
                    if skip==$retag{relabel(&mut ct,22)?;}
                    regs[dst]=Some(ct);last_reg=dst;
                    continue;
                }
            }
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "add"=>lane_ops.add(&ctx,lane_ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>lane_ops.sub(&ctx,lane_ex,&sh,out,&[a],&[src(1)])?,
                        "i"=>lane_ops.mult_i(&ctx,lane_ex,&sh,out,&[a])?,
                        "rot"=>rotate(&ctx,lane_ex,kc,&sh,&rot[&op.shift],a,op.shift,&mut ct)?,
                        "conj"=>conjugate(&ctx,lane_ex,kc,&sh,&cj,a,&mut ct)?,
                        "mask"=>lane_ops.mult_pt(&ctx,lane_ex,&sh,out,&[a],&[$mask])?,
                        "ws"=>{
                            let inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            lane_ops.eval_linear_wsum(&ctx,lane_ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq" if rr_on=>lane_ops.mult_rescale(&ctx,lane_ex,kc,&sh,&rk,&mut ct,Some(a),None,fold_square)?,
                        "mul" if rr_on=>lane_ops.mult_rescale(&ctx,lane_ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "twosq"=>lane_ops.square(&ctx,lane_ex,kc,&sh,&rk,&mut ct,a)?,
                        "mul"=>lane_ops.mult(&ctx,lane_ex,kc,&sh,&rk,&mut ct,a,src(1))?,
                        "pair" if fold_pair=>lane_ops.t1_pair_rescale(&ctx,lane_ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        "pair"=>lane_ops.mult_sum(&ctx,lane_ex,kc,&sh,&rk,&mut ct,&mut y,&[(a,src(1)),(src(2),src(3))])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{lane_ops.rescale(&ctx,lane_ex,&sh,std::slice::from_mut(&mut ct))?;}
                    if op.name=="twosq"&&!fold_square{assert!(lane_ops.add_self_inplace(&ctx,lane_ex,&sh,&mut ct,false)?);}
                    if op.offset!=0.{lane_ops.add_scalar_inplace(&ctx,lane_ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            if index+1==$retag{relabel(&mut ct,22)?;}
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}
    macro_rules! polynomial{($code:expr,$retag:expr,$mask:expr,$fold:expr,$pair:expr,$square:expr)=>{{
        let (fold_ops,fold_pair,fold_square)=($fold,$pair,$square);
        let mut last_reg=0;
        let program:&[Op]=$code;
        let mut skip=0;
        for (index,op) in program.iter().enumerate(){
            if index<skip{continue;}
            if fold_ops{
                let chain=t1_run(program,$retag,index);
                let rotate=t1_rotadd(program,$retag,index);
                if chain>=2 || rotate{
                    let len=if rotate{2}else{chain};
                    skip=index+len;
                    let end=&program[skip-1];
                    let dst=end.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let from=regs[op.read[0]].as_ref();
                    if rotate{
                        pc_gpu::rotate::rotate_sum(&ctx,&mut ex,kc,&sh,&rot[&op.shift],from.unwrap(),&[op.shift],&mut ct)?;
                    }else{
                        assert_eq!(from.is_none(),dst==op.read[0]);
                        ops.t1_double(&ctx,&mut ex,&sh,&mut ct,from,chain)?;
                    }
                    assert_eq!(ct.top(ctx.shape)?,end.top);
                    assert_eq!(ct.meta.deg,1);
                    assert!((ct.meta.nf/ctx.scale.sf(end.top as i32)?-1.).abs()<1e-6);
                    if skip==$retag{relabel(&mut ct,22)?;}
                    regs[dst]=Some(ct);last_reg=dst;
                    continue;
                }
            }
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "add"=>ops.add(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>ops.sub(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "i"=>ops.mult_i(&ctx,&mut ex,&sh,out,&[a])?,
                        "rot"=>rotate(&ctx,&mut ex,kc,&sh,&rot[&op.shift],a,op.shift,&mut ct)?,
                        "conj"=>conjugate(&ctx,&mut ex,kc,&sh,&cj,a,&mut ct)?,
                        "mask"=>ops.mult_pt(&ctx,&mut ex,&sh,out,&[a],&[$mask])?,
                        "ws"=>{
                            let inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            ops.eval_linear_wsum(&ctx,&mut ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq" if rr_on=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),None,fold_square)?,
                        "mul" if rr_on=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "twosq"=>ops.square(&ctx,&mut ex,kc,&sh,&rk,&mut ct,a)?,
                        "mul"=>ops.mult(&ctx,&mut ex,kc,&sh,&rk,&mut ct,a,src(1))?,
                        "pair" if fold_pair=>ops.t1_pair_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        "pair"=>ops.mult_sum(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&mut y,&[(a,src(1)),(src(2),src(3))])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct))?;}
                    if op.name=="twosq"&&!fold_square{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,&mut ct,false)?);}
                    if op.offset!=0.{ops.add_scalar_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            if index+1==$retag{relabel(&mut ct,22)?;}
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}
    let mut matrix=Vec::new();
    let mut masks=Vec::new();
    for ix in 0..31{
        let layer=&(ix as i32);
        let setup=Instant::now();unsafe{assert_eq!(cv_layer(bridge,stream,*layer),0);}
        layer_s.push(setup.elapsed().as_secs_f64());
        let dw_t=Instant::now();
        let cfg=&tables[ix];
        assert_eq!(cfg["layer"],*layer);
        let amp=8*cfg["o"]["amp"].as_i64().unwrap()as i32;
        assert_eq!(amp,8);
        unsafe{assert_eq!(dw_load(projection,*layer+1,ix as i32,amp,32,stream),0);}
        dw_load_s.push(dw_t.elapsed().as_secs_f64());
        let program=|name:&str|{
            let u=&doc[name][layer.to_string()];
            assert!(regs.len()>=u["regs"].as_u64().unwrap()as usize);
            u["insns"].as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>()
        };
        assert_eq!(ix,*layer as usize);
        let gj_record=&gj["layers"][ix.to_string()];
        assert!(regs.len()>=gj_record["regs"].as_u64().unwrap()as usize);
        let gu=gj_record["insns"].as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>();
        let qkv=program("qkv");
        let retag=doc["qkv"][layer.to_string()]["retag"].as_u64().unwrap()as usize;

        if ix==0{let bank=&mut banks;
                let mut pt=Vec::new();
                let prep=Instant::now();
                let begin=ix*29;
                let rr=mask_bytes.chunks_exact(slots*16).skip(begin);
                for ((z,top),raw)in bank.iter_mut().zip(ranges.iter().copied()).zip(rr){
                    let val=raw.chunks_exact(16).map(|s|Complex::new(f64::from_le_bytes(s[..8].try_into().unwrap()),f64::from_le_bytes(s[8..].try_into().unwrap()))).collect::<Vec<_>>();
                    let nf=if (3..7).contains(&pt.len())||top<=5{1.}else{ctx.scale.sf(top as i32)?};
                    let val=if (11..15).contains(&pt.len()){val.into_iter().map(|x|x*(47./70.)).collect::<Vec<_>>()}else{val};
                    let plain=enc.encode_slots(&val,slots,top,Payload::Complex,nf)?;
                    let vals=plain.iter().flatten().map(|&u|u as W).collect::<Vec<_>>();
                    z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
                    forward(&ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
                    let m=PtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?,deg:1,nf,tag:Default::default()};
                    pt.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
                }
                ex.compute.sync()?;mask_s.push(prep.elapsed().as_secs_f64());

        masks.push(pt);}matrix.push((gu,qkv,retag,amp));
        let mut room=[0usize;2];
        unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}
        memory.push(room);println!("ready {ix} free {}",room[0]);
    }

    unsafe{assert_eq!(cv_layer(bridge,stream,31),0);assert_eq!(dw_load(projection,32,31,8,32,stream),0);}
    let mut ek=std::ptr::null_mut();let mut public_b=0usize;
    let output=banks.iter().map(|x|x.buf.r().base as *const c_void).collect::<Vec<_>>();
    let base_roots=chain.q_roots.iter().map(|&v|v as u32).collect::<Vec<_>>();
    let ptime=Instant::now();
    unsafe{assert_eq!(em_start(&mut ek,output.as_ptr(),q.as_ptr(),base_roots.as_ptr(),&mut public_b),0);}
    // Public FR attention programs. The same Q, P, input, evaluation keys,
    // noise distribution and secret distribution serve both schedules.
    #[link(name="t1hs_opt")]
    unsafe extern "C" {
        fn ft_start(addr:*mut *mut c_void,target:*const *const c_void,coeff:*const *const c_void,qs:*const u32,scale:*const f64,gain:*const f64,vg:f64,tables:*const u32,bytes:*mut usize)->i32;
        fn ft_pos(ctx:*mut c_void,st:*mut c_void,n:u32,minimum:u32)->i32;
        fn ft_row(ctx:*mut c_void,st:*mut c_void,n:u32,ix:u32)->i32;
        fn ft_end(ctx:*mut c_void)->i32;
        fn t1_split_init(q:*const u32)->i32;
        fn t1_split(stream:*mut c_void,stride:u64,x:*const c_void,y:*const c_void,z:*mut c_void,w:*mut c_void,a:u32,b:u32,test:i32)->i32;
        fn gs_split(stream:*mut c_void,stride:u64,x:*const c_void,y:*const c_void,z:*mut c_void,w:*mut c_void,a:u32,b:u32,test:i32)->i32;
    }
    let ft_job:Value=serde_json::from_slice(&std::fs::read("tmp/ee/ft_joint.json")?)?;
    let ft_min=std::env::var("T1_MIN")?.parse::<u32>()?;
    assert!((64..=512).contains(&ft_min)&&ft_min%64==0);
    let mut ft_chain=chain.clone();
    let mut at=0;
    let mut groups=Vec::new();
    for &g in &chain.groups{if at==6{break;}at+=g;groups.push(g);}
    assert_eq!((at,groups.len()),(6,4));
    let sp=ft_chain.spec.sp.as_mut().unwrap();
    sp.levels=1;sp.scale=ctx.scale.sf(5)?.log2();
    groups.extend([1;23]);groups.extend([2;11]);ft_chain.groups=groups;
    assert_eq!(chain.q,ft_chain.q);assert_eq!(chain.p,ft_chain.p);
    assert_eq!(chain.dnum(),ft_chain.dnum());
    let mut plan2=MemPlan::build::<W,M>(&ft_chain,MemCfg{k_max:1,pool:vec![PoolClass{k:1,count:1}],events:16,scratch_cts:2})?;
    let ft_config=OpsCfg::default();
    Ops::<W>::reserve(&mut plan2,&ft_config);
    plan2.reserve("ks.plans",KsPlans::bytes::<W>(&ft_chain,1)?);
    if rr_on{plan2.reserve("relin.rr",pc_gpu::relin::RelinRescaler::<W>::bytes(&ft_chain,&lay,1)?);}
    plan2.reserve("ft.reg",12*full_B+8*full_B+10*full_B+256*full_B);
    let pages_mode=std::env::var("T1_PAGES")?.parse::<usize>()?;
    assert!((1..=2).contains(&pages_mode));
    plan2.reserve("pages.temp",32*full_B);
    if pages_mode==2||gs_check{plan2.reserve("pages.check",32*full_B);}
    plan2.reserve("rowlist.roff",65536);plan2.reserve("rowlist.rprime",65536);
    let ft_arena=plan2.allocate(&dev)?;
    let ft_ctx=Context::<W,M>::new(&ft_arena,&ex.copy,ft_chain.clone(),&plan2)?;
    let ft_plans=KsPlans::new(&ft_arena,&ex.compute,&ft_ctx,1)?;
    let mut ft_ops=Ops::new(&ft_arena,&dev,&ex.compute,&ft_ctx,ft_config)?;
    if rr_on{ft_ops.rr=Some(pc_gpu::relin::RelinRescaler::new(&ft_arena,&ex.compute,&ft_ctx,1)?);}
    let flow=std::env::var("T1_FLOW")?.parse::<usize>()?;
    assert!((1..=2).contains(&flow)&&rr_on);
    // Both streams must use the attention grouping of the same primes.
    assert!(rk.reads_in_place(KskSource::Regen));
    let mut vplan=MemPlan::build::<W,M>(&ft_chain,MemCfg{k_max:1,pool:Vec::new(),events:32,scratch_cts:2})?;
    vplan.reserve("ks.regen_a",pc_gpu::ks::KsWork::<W>::regen_bytes(&lay,ft_chain.dnum()));
    vplan.reserve("relin.rr",pc_gpu::relin::RelinRescaler::<W>::bytes(&ft_chain,&lay,1)?);
    Ops::<W>::reserve(&mut vplan,&OpsCfg::default());
    let varena=vplan.allocate(&dev)?;
    let mut vex=Executor::<W>::new(&dev,&varena,&vplan)?;
    vex.ks.carve_regen(&varena,&lay)?;
    let mut vops=Ops::new(&varena,&dev,&vex.compute,&ft_ctx,OpsCfg::default())?;
    vops.rr=Some(pc_gpu::relin::RelinRescaler::new(&varena,&vex.compute,&ft_ctx,1)?);
    let mut vready=Vec::new();
    for _ in 0..8{vready.push(pc_cuda::Event::new(&dev)?);}
    let vdone=pc_cuda::Event::new(&dev)?;
    vex.compute.sync()?;varena.freeze();
    let flow_bytes=vplan.total()+10*full_B;
    let dual=std::env::var("T1_DUAL")?.parse::<usize>()?;
    assert!((1..=2).contains(&dual)&&rr_on);
    assert!(qgroup.reads_in_place(KskSource::Regen));
    for k in qk_keys {assert!(k.reads_in_place(KskSource::Regen));}
    for k in [16,-16,32]{assert!(rot[&k].reads_in_place(KskSource::Regen));}
    let split=std::env::var("T1_SPLIT")?.parse::<usize>()?;
    assert!((1..=2).contains(&split));
    assert!(rot[&1024].reads_in_place(KskSource::Regen));
    assert!(vgroup.reads_in_place(KskSource::Regen));
    let fxlanes=std::env::var("T1_FXLANES")?.parse::<usize>()?;
    assert!((1..=2).contains(&fxlanes));
    let fxmap:[(&[usize],usize,&[usize],usize);31]=[
        (&[0],1,&[0],1),
        (&[1],2,&[1],2),
        (&[2],3,&[2],3),
        (&[3],4,&[3],4),
        (&[0],5,&[0],5),
        (&[1, 5],6,&[1, 5],6),
        (&[2],5,&[2],5),
        (&[1, 0],7,&[1, 0],7),
        (&[0],8,&[0],8),
        (&[1, 8],9,&[1, 8],9),
        (&[7, 9],8,&[7, 9],8),
        (&[2, 8],7,&[2, 8],7),
        (&[6, 1, 0],8,&[6, 1, 0],8),
        (&[7, 8],9,&[7, 8],9),
        (&[6, 1, 0],7,&[6, 1, 0],7),
        (&[3, 9, 5, 7],8,&[3, 9, 5, 7],8),
        (&[3, 6, 1, 0],7,&[3, 6, 1, 0],7),
        (&[8, 7],9,&[8, 7],9),
        (&[4, 9],7,&[4, 9],7),
        (&[1, 0],4,&[1, 0],14),
        (&[0],8,&[0],18),
        (&[1, 8],9,&[1, 18],19),
        (&[4, 9],8,&[14, 19],18),
        (&[2, 8],4,&[2, 18],14),
        (&[6, 1, 0],2,&[6, 1, 0],12),
        (&[4, 2],8,&[14, 12],18),
        (&[6, 1, 0],2,&[6, 1, 0],12),
        (&[3, 8, 5, 2],4,&[3, 18, 5, 12],14),
        (&[3, 6, 1, 0],2,&[3, 6, 1, 0],12),
        (&[4, 2],0,&[14, 12],10),
        (&[7, 0],1,&[7, 10],1),
    ];
    let nlanes=std::env::var("T1_NLANES")?.parse::<usize>()?;
    assert!((1..=2).contains(&nlanes));
    let nfull:[(&[usize],usize,&[usize],usize);19]=[
        (&[0],2,&[0],2),
        (&[0],3,&[0],3),
        (&[2, 3],4,&[2, 3],4),
        (&[4],3,&[4],5),
        (&[2, 0],4,&[2, 0],6),
        (&[3, 4],5,&[5, 6],7),
        (&[1],4,&[1],8),
        (&[2, 1],6,&[2, 1],9),
        (&[0],7,&[0],10),
        (&[1, 7],8,&[1, 10],11),
        (&[0],1,&[0],12),
        (&[2, 8, 4, 1],7,&[2, 11, 8, 12],13),
        (&[2, 0],1,&[2, 0],14),
        (&[3, 7, 6, 1],4,&[5, 13, 9, 14],15),
        (&[3, 5],1,&[5, 7],16),
        (&[3, 2, 0],5,&[5, 2, 0],17),
        (&[1, 5],0,&[16, 17],18),
        (&[4, 0],1,&[15, 18],19),
        (&[1, 1],0,&[19, 19],20),
    ];
    let nsmall:[(&[usize],usize,&[usize],usize);12]=[
        (&[0],2,&[0],2),
        (&[0],3,&[0],3),
        (&[2, 3],4,&[2, 3],4),
        (&[4],3,&[4],5),
        (&[2, 0],4,&[2, 0],6),
        (&[3, 4],5,&[5, 6],7),
        (&[1],3,&[1],8),
        (&[0],4,&[0],9),
        (&[1, 4],6,&[1, 9],10),
        (&[0],1,&[0],11),
        (&[2, 6, 3, 1],0,&[2, 10, 8, 11],12),
        (&[5, 0],1,&[7, 12],13),
    ];
    let dual_bytes=8*full_B;
    let ft_sh=Shadow::new(ShadowConfig{chain:ft_ctx.shape,bts:BtsConfig::n32_shipped(),quirks:Quirks::none()},Some(Arc::new(ft_ctx.scale.clone())));
    ex.copy.sync()?;ex.compute.sync()?;
    for top in 5..=27{
        assert!((ft_ctx.scale.sf(top as i32)?/ft_job["scale"][top].as_f64().unwrap()-1.).abs()<1.0e-9);
    }
    // The FP64 exp2(log2(sf5)) round trip may change the last mantissa bits.
    for top in [4,5]{assert!((ft_ctx.scale.sf(top)?/ctx.scale.sf(top)?-1.).abs()<1.0e-13);}
    let hn=std::env::var("T1_HN")?.parse::<usize>()?;
    assert!((1..=2).contains(&hn));
    let hn_bits=20-hn;
    let hn_mask=if hn==1{104usize}else{40usize};
    let hn_omit=|length:usize,j:usize| hn_mask>>(8-length+j)&1!=0;
    let hn_exponents=|length:usize|{
        assert!((7..=8).contains(&length));
        let mut e=[0i32;8];
        for j in 0..length-1{e[j+1]=2*e[j]+i32::from(hn_omit(length,j));}
        assert_eq!(e.iter().sum::<i32>(),hn_bits as i32);
        e
    };
    let hn_early=hn_exponents(8);
    let hn_late=hn_exponents(7);
    assert_eq!(chain.q[6],65929217);
    let hn_ratio=2f64.powi(hn_bits as i32)/chain.q[6]as f64;
    assert!((ft_ctx.scale.sf(6)?.powi(2)/ft_ctx.scale.sf(5)?/chain.q[6]as f64-1.).abs()<1e-12);
    // This gain is used by both the warm BOS values and the 32 live writes.
    let ft_vgain=ft_job["vgain"].as_f64().unwrap()*8.*hn_ratio;
    let share_mode=std::env::var("T1_SHARE")?;
    let share_plan:Value=serde_json::from_slice(&std::fs::read(format!("{}/share.json", ni_paths.plans_dir))?)?;
    assert!(share_plan["maximum"].as_f64().unwrap()<3.0e-13&&share_plan["rounding"].as_f64().unwrap()<3.0e-8);
    let late_job:Value=serde_json::from_slice(&std::fs::read(format!("{}/gs.json", ni_paths.plans_dir))?)?;
    let gs_common:Value=serde_json::from_slice(&std::fs::read(format!("{}/gs_share.json", ni_paths.plans_dir))?)?;
    assert!(gs_common["maximum"].as_f64().unwrap()<3.0e-13&&gs_common["rounding"].as_f64().unwrap()<3.0e-8);
    let mut ft_gain=[share_plan["common"].as_f64().unwrap();31];
    let mut gs_factors=[(0u32,0u32);31];
    if use_gs{for j in 4..31{
        let row=&gs_common["layers"][j.to_string()];
        ft_gain[j]=row["restore"].as_f64().unwrap();
        gs_factors[j]=(row["ku"].as_u64().unwrap()as u32,row["kw"].as_u64().unwrap()as u32);
        assert!(gs_factors[j].0>0&&gs_factors[j].0<131072&&gs_factors[j].1>0&&gs_factors[j].1<131072&&ft_gain[j]==gs_common["common"].as_f64().unwrap());
    }}
    let gs_theta=late_job["theta"].as_f64().unwrap();
    let share_factors=(0..31).map(|j|{
        let a=&share_plan["layers"][j.to_string()];
        (a["ku"].as_u64().unwrap()as u32,a["kw"].as_u64().unwrap()as u32)
    }).collect::<Vec<_>>();
    unsafe{assert_eq!(t1_split_init(q.as_ptr()),0);}
    macro_rules! ftreg{()=>{Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&ft_arena,"ft.reg",lay,1)?)}}
    macro_rules! ftvec{($len:expr)=>{{let mut v=Vec::new();for _ in 0..$len{v.push(ftreg!());}v}}}
    let mut ft_units=ftvec!(36);
    let mut dual_work=ftvec!(4);
    let mut dual_av=ftvec!(3);
    let mut dual_probe=ftreg!();
    let mut vfactor=ftvec!(8);
    let mut vsrc=ftreg!();
    let mut vdst=ftreg!();
    let mut ft_pt=Vec::new();
    let gi:Value=serde_json::from_slice(&std::fs::read(format!("{}/gi.json", ni_paths.plans_dir))?)?;
    assert!(gi["maximum"].as_f64().unwrap()<2.0e-13);
    let mut ft_programs=Vec::new();
    let mut monomials:Vec<(usize,usize,i64)>=vec![(23,1,1),(23,n-8,-1),(23,n-16,-1),(23,n-32,-1),(28,0,1)];
    for ix in 0..31{
        let rec=&ft_job["layers"][ix.to_string()];
        assert_eq!(rec["kw"].as_i64(),Some(256));
        monomials.push((28,0,1));
        let source=if !use_gs||ix<4{&share_plan["layers"][ix.to_string()]["instructions"]}
            else{&gs_common["layers"][ix.to_string()]["insns"]};
        ft_programs.push(source.as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>());
    }
    let ft_level=|top:usize|pc_shadow::meta::level_from_top_limb(ft_ctx.shape,top as u32);
    for ((top,i,k),z) in monomials.into_iter().zip(&mut ft_units){
        let mut vals=vec![0u32;(top+1)*n];
        for row in 0..=top{vals[row*n+i]=k.rem_euclid(chain.q[row] as i64) as u32;}
        z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
        forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        let m=PtMeta{level:ft_level(top)?,deg:1,nf:1.,tag:Default::default()};
        ft_pt.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    let mut late_units=ftvec!(5);
    let mut late_pt=Vec::new();
    let monomials:Vec<(usize,usize,i64)>=vec![(22,1,1),(22,n-8,-1),(22,n-16,-1),(22,n-32,-1),(26,0,1)];
    for ((top,i,k),z) in monomials.into_iter().zip(&mut late_units){
        let mut vals=vec![0u32;(top+1)*n];
        for row in 0..=top{vals[row*n+i]=k.rem_euclid(chain.q[row] as i64) as u32;}
        z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
        forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        let m=PtMeta{level:ft_level(top)?,deg:1,nf:1.,tag:Default::default()};
        late_pt.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    // Same FV80n target, rebalanced degree-31 complex factors.
    let fx_schedule:Value=serde_json::from_str(r###"{"insns":[{"op":"twosq","args":[0],"offset":-1.0,"w":[],"shift":0,"top":18,"im":0.0,"wi":[],"read":[0],"write":1},{"op":"twosq","args":[1],"offset":-1.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[1],"write":2},{"op":"twosq","args":[2],"offset":-1.0,"w":[],"shift":0,"top":16,"im":0.0,"wi":[],"read":[2],"write":3},{"op":"twosq","args":[3],"offset":-1.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[3],"write":4},{"op":"ws","args":[0],"offset":0.0,"w":[1.0],"shift":0,"top":18,"im":0.0,"wi":[0.0],"read":[0],"write":5},{"op":"mul","args":[1,5],"offset":0.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[1,5],"write":6},{"op":"ws","args":[2],"offset":0.0,"w":[1.0],"shift":0,"top":16,"im":0.0,"wi":[0.0],"read":[2],"write":5},{"op":"ws","args":[1,0],"offset":1.4374743420851865,"w":[0.0,1.3081452001616367],"shift":0,"top":17,"im":4.30923440197764,"wi":[0.0,5.016650156712927],"read":[1,0],"write":7},{"op":"ws","args":[0],"offset":3.9173923928565757,"w":[6.093229989525212],"shift":0,"top":18,"im":2.8070921630414203,"wi":[0.32557621362412537],"read":[0],"write":8},{"op":"mul","args":[1,9],"offset":0.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[1,8],"write":9},{"op":"add","args":[8,10],"offset":0.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[7,9],"write":8},{"op":"mul","args":[2,11],"offset":0.0,"w":[],"shift":0,"top":16,"im":0.0,"wi":[],"read":[2,8],"write":7},{"op":"ws","args":[6,1,0],"offset":0.5893356977856413,"w":[-2.954321201243463,-1.956710737043174,0.17013788738031055],"shift":0,"top":16,"im":2.6761321959536244,"wi":[7.036378367234884,5.808572287459498,3.5023757327553917],"read":[6,1,0],"write":8},{"op":"add","args":[12,13],"offset":0.0,"w":[],"shift":0,"top":16,"im":0.0,"wi":[],"read":[7,8],"write":9},{"op":"ws","args":[6,1,0],"offset":-1.0339491797429055,"w":[2.4654074205746683,2.1532287793527667,-0.08213259854869959],"shift":0,"top":16,"im":-6.166451412296835,"wi":[-9.10604513593548,-8.834923748783357,-7.115856559198787],"read":[6,1,0],"write":7},{"op":"pair","args":[3,14,7,15],"offset":0.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[3,9,5,7],"write":8},{"op":"ws","args":[3,6,1,0],"offset":-2.4126405153309793,"w":[0.0,-6.977328590780673,-5.112918565147526,-2.723996245791388],"shift":0,"top":15,"im":-1.6627188492100553,"wi":[0.0,0.20133528959297564,-0.5133631111383545,-1.4871249782721536],"read":[3,6,1,0],"write":7},{"op":"add","args":[16,17],"offset":0.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[8,7],"write":9},{"op":"add","args":[4,18],"offset":0.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[4,9],"write":7},{"op":"ws","args":[1,0],"offset":1.2126482066082604,"w":[0.0,1.2672434626057167],"shift":0,"top":17,"im":-0.2590015334269254,"wi":[0.0,-0.29378028450563265],"read":[1,0],"write":4},{"op":"ws","args":[0],"offset":0.9473416641661787,"w":[0.7851570053092051],"shift":0,"top":18,"im":-0.4054608117079622,"wi":[-0.5315007407200054],"read":[0],"write":8},{"op":"mul","args":[1,21],"offset":0.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[1,8],"write":9},{"op":"add","args":[20,22],"offset":0.0,"w":[],"shift":0,"top":17,"im":0.0,"wi":[],"read":[4,9],"write":8},{"op":"mul","args":[2,23],"offset":0.0,"w":[],"shift":0,"top":16,"im":0.0,"wi":[],"read":[2,8],"write":4},{"op":"ws","args":[6,1,0],"offset":0.35111228674057215,"w":[1.2912085675489515,1.0259420864300395,0.370491754471427],"shift":0,"top":16,"im":0.21549224506503453,"wi":[0.3308328378726816,0.3154648941471687,0.31150212010074746],"read":[6,1,0],"write":2},{"op":"add","args":[24,25],"offset":0.0,"w":[],"shift":0,"top":16,"im":0.0,"wi":[],"read":[4,2],"write":8},{"op":"ws","args":[6,1,0],"offset":-0.4429399571645838,"w":[-2.085788195872905,-1.7101271464925236,-0.6292576655705626],"shift":0,"top":16,"im":-0.2460329490656076,"wi":[-0.13856117617078334,-0.19621706678524342,-0.27842466861872417],"read":[6,1,0],"write":2},{"op":"pair","args":[3,26,7,27],"offset":0.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[3,8,5,2],"write":4},{"op":"ws","args":[3,6,1,0],"offset":0.8269969119794285,"w":[0.0,2.0522368127190074,1.7179755308099218,0.9095068856695985],"shift":0,"top":15,"im":-0.052205297979158086,"wi":[0.0,-0.14079661861272225,-0.07799438048974763,0.00044891534255742105],"read":[3,6,1,0],"write":2},{"op":"add","args":[28,29],"offset":0.0,"w":[],"shift":0,"top":15,"im":0.0,"wi":[],"read":[4,2],"write":0},{"op":"mul","args":[19,30],"offset":0.0,"w":[],"shift":0,"top":14,"im":0.0,"wi":[],"read":[7,0],"write":1}],"marks":{"a":19,"b":30,"end":31},"regs":10,"counts":{"twosq":4,"ws":12,"mul":6,"add":7,"pair":2},"levels":[19,18,17,16,15,14],"source":{"fz/guard.py":"e16d3988f3ba61c8225bca65c3ee069408c2a009bff65f1db8bdc44ef7d2b501","prototypes/fx/bridge.py":"2f5d1395d5b0a5999f4bb594e6803cb2ab72d9a3d71199efcce0a3a1ec45cfb7","results/fr/fv80nz.json":"27dfcb157cb6a588b29550330983b796579919765c7a65ebb47fe56494a8f913","prototypes/fp/factor.py":"6157abba21091170c49400cf4fc063ed18563906388ea5a669112000f8f5aec2","prototypes/fp/roots.py":"1d141bddb4f609f9ca55369ebfac0f4e569fb00ca52281d40870f22c6d1ae45b","prototypes/fd/product.py":"8d4b853f101e871503d925290332325080bd0f5b7f0f814a043f3cbe80ba5fe6","prototypes/eg/schedule.py":"720f404c3b9380892abf2ff49aaae99eaf94c51b9eff29ed302400dd84fb6624"},"name":"fv80nz","rank":{"cost":193.23875332492133,"peak":87.44625840436085,"real_err":5.002220859751105e-12,"argument_peak":87.44625840436085,"tail":671.9325600700774,"central_rms":54.79756152093592},"grid_error":1.6370904631912708e-11,"imag_basis":[0,1,6],"partition":[1,2,4,6,8,10,12,14,16,18,20,23,24,26,28,30],"real_partition":{"score":1.935645785270967,"part":[0,3,4,7,8,10,13,14,16,18,20,22,24,26,28],"shift":-0.8234358662796691,"raw_peak":7644.22688592399},"searched":640,"identity":"2 Re(A(x)^2) equals 65536 h(x)/(512 r) on real arguments, up to rounded coefficient errors."}"###)?;
    let fx_ins=fx_schedule["insns"].as_array().unwrap();
    let mut ft_prog=fx_ins.iter().map(Op::parse).collect::<Vec<_>>();
    for op in ft_prog.iter_mut(){op.top+=1;}
    assert_eq!(ft_prog.len(),31);
    let fx_basis=[0usize,1,6];
    let mut fx_imag=ftvec!(3);
    let mut fx_const=ftvec!(10);
    let mut fx_pt=Vec::new();
    let mut fx_bias=vec![None;ft_prog.len()];
    let mut fx_terms=vec![Vec::new();ft_prog.len()];
    let fx_enc=Encoder::new(&ft_chain);
    let mut fx_plain_bytes=0usize;
    for (j,ins) in fx_ins.iter().enumerate(){
        let args:Vec<usize>=serde_json::from_value(ins["args"].clone())?;
        let wi:Vec<f64>=serde_json::from_value(ins["wi"].clone())?;
        let op=&mut ft_prog[j];
        assert_eq!(op.w.len(),wi.len());
        for (i,&w) in args.iter().zip(wi.iter()){
            if w!=0.{
                assert_eq!(op.name,"ws");
                fx_terms[j].push(fx_basis.iter().position(|v|v==i).unwrap());
                op.w.push(w);
            }
        }
        let im=ins["im"].as_f64().unwrap();
        if im==0.{continue;}
        assert_ne!(op.name,"plus");
        let idx=fx_pt.len();
        let top=op.top;
        let nf=ft_ctx.scale.sf(top as i32)?;
        let plain=fx_enc.encode_slots(&vec![Complex::new(op.offset,im);slots],slots,top,Payload::Complex,nf)?;
        let vals=plain.iter().flatten().map(|&u|u as W).collect::<Vec<_>>();
        let z=&mut fx_const[idx];
        fx_plain_bytes+=vals.len()*std::mem::size_of::<W>();
        z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
        forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        let m=PtMeta{level:ft_level(top)?,deg:1,nf,tag:Default::default()};
        fx_bias[j]=Some(idx);
        fx_pt.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    assert_eq!(fx_pt.len(),10);
    let mut late_prog=fx_ins.iter().map(Op::parse).collect::<Vec<_>>();
    assert_eq!(late_prog.last().unwrap().top,14);
    assert_eq!(late_prog.len(),31);


    let mut late_fx_const=ftvec!(10);
    let mut late_fx_pt=Vec::new();
    let mut late_fx_bias=vec![None;late_prog.len()];
    let mut late_fx_terms=vec![Vec::new();late_prog.len()];
    let fx_enc=Encoder::new(&ft_chain);

    for (j,ins) in fx_ins.iter().enumerate(){
        let args:Vec<usize>=serde_json::from_value(ins["args"].clone())?;
        let wi:Vec<f64>=serde_json::from_value(ins["wi"].clone())?;
        let op=&mut late_prog[j];
        assert_eq!(op.w.len(),wi.len());
        for (i,&w) in args.iter().zip(wi.iter()){
            if w!=0.{
                assert_eq!(op.name,"ws");
                late_fx_terms[j].push(fx_basis.iter().position(|v|v==i).unwrap());
                op.w.push(w);
            }
        }
        let im=ins["im"].as_f64().unwrap();
        if im==0.{continue;}
        assert_ne!(op.name,"plus");
        let idx=late_fx_pt.len();
        let top=op.top;
        let nf=ft_ctx.scale.sf(top as i32)?;
        let plain=fx_enc.encode_slots(&vec![Complex::new(op.offset,im);slots],slots,top,Payload::Complex,nf)?;
        let vals=plain.iter().flatten().map(|&u|u as W).collect::<Vec<_>>();
        let z=&mut late_fx_const[idx];
        fx_plain_bytes+=vals.len()*std::mem::size_of::<W>();
        z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
        forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        let m=PtMeta{level:ft_level(top)?,deg:1,nf,tag:Default::default()};
        late_fx_bias[j]=Some(idx);
        late_fx_pt.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    assert_eq!(late_fx_pt.len(),10);
    let kv_primes=chain.q.iter().take(24).map(|&v|v as u32).collect::<Vec<_>>();
    let write_test=std::env::var("T1_WRITE")?=="2";
    #[link(name="t1writer")]
    unsafe extern "C"{fn t1_gg_write(pages:*const [usize;4],q:*const u32,stream:*mut c_void,test:i32)->i32;}
    unsafe extern "C"{fn gs_gg_write(pages:*const [usize;4],q:*const u32,stream:*mut c_void,test:i32)->i32;}
    let mut ft_bank=ftvec!(36);
    let mut ft_masks=Vec::new();
    let ft_ranges=[23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 6, 6, 6, 6, 6, 6, 6, 6, 23, 23, 23, 23, 21, 21, 21, 20, 21, 21, 21, 4];
    let bank_mode=std::env::var("T1_BANK")?.parse::<usize>()?;
    assert!((1..=2).contains(&bank_mode));
    let bank_rows=(0..32).filter(|&i|i<=24||i>=29).flat_map(|i|(0..=ft_ranges[i]).map(move |p|((i*128+p)as u32,p as i32))).collect::<Vec<_>>();
    assert_eq!(bank_rows.len(),529);
    let bank_full=pc_gpu::ntt::RowList::new(&ft_arena,&ex.compute,&bank_rows)?;
    assert_eq!(bank_rows[464],(29*128,0));
    let bank_tail=pc_gpu::ntt::RowList::new(&ft_arena,&ex.compute,&bank_rows[464..])?;
    let base0=ft_bank[0].buf.r().base as usize;
    assert_eq!(n,65536);
    assert_eq!(std::mem::size_of::<W>(),4);
    assert_eq!(lay.rows(),64);
    for (i,z) in ft_bank.iter().take(32).enumerate(){
        assert_eq!(z.buf.r().base as usize,base0+i*128*n*4);
        assert_eq!(z.buf.buf.len(),128*n);
        assert_eq!(z.buf.lay,lay);
    }
    let ft_constants=std::fs::read(format!("{}/gg/static.c128", ni_paths.tables_dir))?;
    let mut fixed=ft_constants.chunks_exact(slots*16);
    let ft_enc=Encoder::new(&ft_chain);
    for (i,z) in ft_bank.iter_mut().enumerate(){
        let top=ft_ranges[i];let nf=if top<=5{1.}else{ft_ctx.scale.sf(top as i32)?};
        if i>=32{
            let val=fixed.next().unwrap().chunks_exact(16).map(|s|Complex::new(f64::from_le_bytes(s[..8].try_into().unwrap()),f64::from_le_bytes(s[8..].try_into().unwrap()))).collect::<Vec<_>>();
            let plain=ft_enc.encode_slots(&val,slots,top,Payload::Complex,nf)?;
            let vals=plain.iter().flatten().map(|&u|u as W).collect::<Vec<_>>();
            z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
            forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        }
        let m=PtMeta{level:ft_level(top)?,deg:1,nf,tag:Default::default()};
        ft_masks.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    assert!(fixed.next().is_none());
    let late_ranges=ft_ranges.map(|top|if top>6{top-1}else{top});
    let late_rows=(0..32).filter(|&i|i<=24||i>=29).flat_map(|i|(0..=late_ranges[i]).map(move |p|((i*128+p)as u32,p as i32))).collect::<Vec<_>>();
    assert_eq!(late_rows.len(),509);
    let late_full=pc_gpu::ntt::RowList::new(&ft_arena,&ex.compute,&late_rows)?;
    assert_eq!(late_rows[447],(29*128,0));
    let late_tail=pc_gpu::ntt::RowList::new(&ft_arena,&ex.compute,&late_rows[447..])?;
    assert_eq!(late_tail.len(),62);
    let mut late_masks=Vec::new();
    for (i,z) in ft_bank.iter().take(32).enumerate(){
        let top=late_ranges[i];
        let meta=PtMeta{level:ft_level(top)?,deg:1,nf:ft_ctx.scale.sf(top as i32)?,tag:Default::default()};
        late_masks.push(unsafe{Pt::from_raw(meta,z.buf.r().base)});
    }
    let mut late_static=ftvec!(4);
    let mut fixed=ft_constants.chunks_exact(slots*16);
    let ft_enc=Encoder::new(&ft_chain);
    for (i,z) in late_static.iter_mut().enumerate(){
        let i=i+32;let top=late_ranges[i];let nf=if top<=5{1.}else{ft_ctx.scale.sf(top as i32)?};
        if i>=32{
            let val=fixed.next().unwrap().chunks_exact(16).map(|s|Complex::new(f64::from_le_bytes(s[..8].try_into().unwrap()),f64::from_le_bytes(s[8..].try_into().unwrap()))).collect::<Vec<_>>();
            let plain=ft_enc.encode_slots(&val,slots,top,Payload::Complex,nf)?;
            let vals=plain.iter().flatten().map(|&u|u as W).collect::<Vec<_>>();
            z.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
            forward(&ft_ctx,&ex.compute,&mut z.buf,Span::Q{top},Parts::C0)?;
        }
        let m=PtMeta{level:ft_level(top)?,deg:1,nf,tag:Default::default()};
        late_masks.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    assert!(fixed.next().is_none());
    // 8 public-length choices share fixed device addresses in every CUDA graph.
    let hs=std::env::var("T1_HS")?.parse::<usize>()?;
    assert!((1..=2).contains(&hs)&&hn==1);
    let hs_job:Value=serde_json::from_slice(&std::fs::read(format!("{}/hs.json", ni_paths.plans_dir))?)?;
    assert_eq!(hs_job["checked"],1048576);
    let ft_scalars=ftvec!(23);
    let mut ft_co=Vec::new();let mut ft_tables=Vec::new();
    const FT_TOP:[usize;23]=[14,14,14,13,12,11,10,9,8,7,6,13,12,11,10,9,8,13,12,11,10,7,6];
    for (i,z) in ft_scalars.iter().enumerate(){
        let top=FT_TOP[i];
        let m=PtMeta{level:ft_level(top)?,deg:1,nf:if (17..=20).contains(&i){1.}else{ft_ctx.scale.sf(top as i32)?},tag:Default::default()};
        ft_co.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    for page in ft_job["pages"].as_array().unwrap(){
        let b=page["factors"].as_array().unwrap().iter().map(|z|z.as_f64().unwrap().abs()).collect::<Vec<_>>();
        let mut c=["initial","row","value"].map(|k|page[k].as_f64().unwrap()).to_vec();
        c.extend(b.iter().enumerate().map(|(i,x)|if i<5{-2.*x}else{*x}));
        c.extend((0..5).map(|j|4.*b[j]/(4096.*(-0.5f64).powi(j as i32))));
        c.push(b[5]);assert_eq!(c.len(),17);
        let depth=b.len();
        let z=&hs_job["pages"][depth.to_string()][page["last"].as_u64().unwrap().to_string()];
        assert_eq!(z["depth"],depth);
        assert_eq!(z["omit"],hn_mask>>(8-depth));
        let factors=z["factors"].as_array().unwrap();
        assert_eq!(factors.len(),depth);
        c[0]=z["initial"].as_f64().unwrap();
        c[1]=z["amp"].as_f64().unwrap();
        c[2]=z["scalar"].as_f64().unwrap();
        for (j,f) in factors.iter().enumerate(){
            let tau=f["tau"].as_f64().unwrap();
            assert!((f["beta"].as_f64().unwrap()-b[j]).abs()<1e-10);
            assert_eq!(f["rho"].as_f64().unwrap(),if hn_omit(depth,j){0.5}else{1.});
            c[3+j]*=tau;
            if j<5{c[11+j]=f["c"].as_f64().unwrap();}
        }
        c[16]*=factors[5]["tau"].as_f64().unwrap();
        for j in 1..5{
            let gain=factors[j]["gain"].as_u64().unwrap();
            assert!((1024..=8192).contains(&gain));
            c.push(gain as f64);
        }
        for j in 6..8{c.push(if j<depth{-factors[j]["tau"].as_f64().unwrap()}else{0.});}
        assert_eq!(c.len(),23);
        for (i,&x) in c.iter().enumerate(){
            let top=FT_TOP[i]as i32;
            let add=(3..=10).contains(&i)||i==16||i>=21;
            let mut vals=if (17..=20).contains(&i){vec![x as u64;top as usize+1]}else if add{ft_ctx.scale.elem_for_eval_add(top,x.abs(),1)?}else{ft_ctx.scale.elem_for_eval_mult(top,x,-1)?};
            if add&&x<0.{for (r,v)in vals.iter_mut().enumerate(){*v=chain.q[r]-*v;}}
            assert_eq!(vals.len(),FT_TOP[i]+1);vals.resize(15,0);
            ft_tables.extend(vals.into_iter().map(|z|z as u32));
        }
    }
    assert_eq!(ft_tables.len(),8*23*15);
    let late_scalars=ftvec!(23);
    let mut late_co=Vec::new();let mut late_tables=Vec::new();
    const LATE_TOP:[usize;23]=[13,13,13,12,11,10,9,8,7,6,6,12,11,10,9,8,7,12,11,10,9,6,6];
    for (i,z) in late_scalars.iter().enumerate(){
        let top=LATE_TOP[i];
        let m=PtMeta{level:ft_level(top)?,deg:1,nf:if (17..=20).contains(&i){1.}else{ft_ctx.scale.sf(top as i32)?},tag:Default::default()};
        late_co.push(unsafe{Pt::from_raw(m,z.buf.r().base)});
    }
    for page in late_job["pages"].as_array().unwrap(){
        let b=page["factors"].as_array().unwrap().iter().map(|z|z.as_f64().unwrap().abs()).collect::<Vec<_>>();
        let mut c=["initial","row","value"].map(|k|page[k].as_f64().unwrap()).to_vec();
        c.extend(b.iter().enumerate().map(|(i,x)|if i<5{-2.*x}else{*x}));
        assert_eq!(c.len(),10);c.push(0.);
        c.extend((0..5).map(|j|4.*b[j]/(4096.*(-0.5f64).powi(j as i32))));
        c.push(b[5]);assert_eq!(c.len(),17);
        let depth=b.len();
        let z=&hs_job["pages"][depth.to_string()][page["last"].as_u64().unwrap().to_string()];
        assert_eq!(z["depth"],depth);
        assert_eq!(z["omit"],hn_mask>>(8-depth));
        let factors=z["factors"].as_array().unwrap();
        assert_eq!(factors.len(),depth);
        c[0]=z["initial"].as_f64().unwrap();
        c[1]=z["amp"].as_f64().unwrap();
        c[2]=z["scalar"].as_f64().unwrap();
        for (j,f) in factors.iter().enumerate(){
            let tau=f["tau"].as_f64().unwrap();
            assert!((f["beta"].as_f64().unwrap()-b[j]).abs()<1e-10);
            assert_eq!(f["rho"].as_f64().unwrap(),if hn_omit(depth,j){0.5}else{1.});
            c[3+j]*=tau;
            if j<5{c[11+j]=f["c"].as_f64().unwrap();}
        }
        c[16]*=factors[5]["tau"].as_f64().unwrap();
        for j in 1..5{
            let gain=factors[j]["gain"].as_u64().unwrap();
            assert!((1024..=8192).contains(&gain));
            c.push(gain as f64);
        }
        for j in 6..8{c.push(if j<depth{-factors[j]["tau"].as_f64().unwrap()}else{0.});}
        assert_eq!(c.len(),23);
        for (i,&x) in c.iter().enumerate(){
            let top=LATE_TOP[i]as i32;
            let add=(3..=10).contains(&i)||i==16||i>=21;
            let mut vals=if (17..=20).contains(&i){vec![x as u64;top as usize+1]}else if add{ft_ctx.scale.elem_for_eval_add(top,x.abs(),1)?}else{ft_ctx.scale.elem_for_eval_mult(top,x,-1)?};
            if add&&x<0.{for (r,v)in vals.iter_mut().enumerate(){*v=chain.q[r]-*v;}}
            assert_eq!(vals.len(),LATE_TOP[i]+1);vals.resize(15,0);
            late_tables.extend(vals.into_iter().map(|z|z as u32));
        }
    }
    assert_eq!(late_tables.len(),8*23*15);
    ft_tables.extend(late_tables);
    let ft_outputs=ft_bank.iter().map(|c|c.buf.r().base as *const c_void).collect::<Vec<_>>();
    let ft_coeff=ft_scalars.iter().chain(late_scalars.iter()).map(|c|c.buf.r().base as *const c_void).collect::<Vec<_>>();
    let ft_sf=(0..24).map(|i|if i<5{1.}else{ft_ctx.scale.sf(i).unwrap()}).collect::<Vec<_>>();
    let mut ft_handle=std::ptr::null_mut();let mut ft_bytes=0usize;
    unsafe{assert_eq!(ft_start(&mut ft_handle,ft_outputs.as_ptr(),ft_coeff.as_ptr(),q.as_ptr(),ft_sf.as_ptr(),ft_gain.as_ptr(),
        ft_vgain*4.*ft_sf[6]/ft_sf[23],ft_tables.as_ptr(),&mut ft_bytes),0);}
    public_b+=ft_bytes;
    let mut ft_scratch=ftvec!(16);
    let mut ft_local=ftvec!(48);
    let mut pages_tmp=CtBuf::<Compute,W>::new(&ft_arena,"pages.temp",lay,32)?;
    let mut pages_guard=Vec::new();
    if pages_mode==2||gs_check{
        for _ in 0..32{
            pages_guard.push(Ct::new(CtMeta::new(0,1),CtBuf::<Compute,W>::new(&ft_arena,"pages.check",lay,1)?));
        }
    }
    let late_map=pc_gpu::rescale::T1Rows::new(&ft_arena,&ex.compute,22,16)?;
    let page_maps=[pc_gpu::rescale::T1Rows::new(&ft_arena,&ex.compute,23,16)?,
        pc_gpu::rescale::T1Rows::new(&ft_arena,&ex.compute,6,32)?];
    unsafe extern "C"{fn t1_verify_cache_pages(x:*const c_void,y:*const c_void,top:i32,count:i32,s:*mut c_void)->i32;}
    let mut ft_head=ftvec!(4);
    let mut ft_work=ftvec!(8);
    let mut ft_tmp=ftvec!(6);let mut ft_av=ftvec!(3);
    let mut m3_ft_in=ftreg!();let mut m3_ft_out=ftreg!();let mut m3_ft_ptk=ftreg!();let mut m3_ft_ptv=ftreg!();
    ex.compute.sync()?;ft_arena.freeze();
    println!("FR ready {ft_bytes} floor {ft_min} Q and P equal");
    let bank_s=ptime.elapsed().as_secs_f64();
    let mut room=[0usize;2];unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}memory.push(room);

    unsafe extern "C" {
        fn cudaStreamBeginCapture(stream:*mut c_void,mode:i32)->i32;
        fn cudaStreamEndCapture(stream:*mut c_void,g:*mut *mut c_void)->i32;
        fn cudaGraphGetNodes(g:*mut c_void,nodes:*mut *mut c_void,n:*mut usize)->i32;
        fn cudaGraphInstantiate(exec:*mut *mut c_void,g:*mut c_void,flags:u64)->i32;
        fn cudaGraphLaunch(exec:*mut c_void,stream:*mut c_void)->i32;
        fn cudaGraphDestroy(g:*mut c_void)->i32;
        fn cudaGraphExecDestroy(exec:*mut c_void)->i32;
        fn cudaMemcpyAsync(dst:*mut c_void,src:*const c_void,bytes:usize,kind:i32,stream:*mut c_void)->i32;
    }

    #[link(name="t1both")]
    unsafe extern "C"{
        fn t1_both(h:*mut c_void,s:*mut c_void,dst:*mut c_void,stride:u64,
            k:i32,g:i32,page:i32,q:*const u32,verify:i32,tile:i32)->i32;
    }
    let both=std::env::var("T1_BOTH")?.parse::<i32>()?;
    assert!(both==2||both==4);
    let verify_both=std::env::var("T1_BOTH_TEST")?=="1";
    let mut pending_both=if verify_both{256usize}else{0};
    let edge_moduli:[u32;5]=std::array::from_fn(|i|q[i]);
    let mut edge=std::ptr::null_mut();
    unsafe{assert_eq!(edge_start(&mut edge,q.as_ptr()),0);}
    let edstart=Instant::now();
    let mut lane=reg!();let mut other=reg!();let mut product=reg!();let mut giant=reg!();
    let mut lookup=take!(2);
    for k in 0..3{
        let top=if k==2{2}else{4};
        unsafe{assert_eq!(edge_load(edge,k),0);}
        for j in 0..8192{
            unsafe{assert_eq!(edge_prep(edge,stream,lane.buf.w().base,k,j),0);}
            forward(&ctx,&ex.compute,&mut lane.buf,Span::Q{top},Parts::C0)?;
            unsafe{assert_eq!(edge_store(edge,stream,lane.buf.w().base,k,j),0);}
        }
        ex.compute.sync()?;
        println!("matrix {k} ready after {} s",edstart.elapsed().as_secs_f64());
    }
    let matrix_s=edstart.elapsed().as_secs_f64();
    let mut fmask=reg!();let mut gmask=reg!();
    let mut build_pt=|u:&mut Ct<'_,W>,top:usize,vec:&[Complex]|->Res<Pt<'static>>{
        let nf=ctx.scale.sf(top as i32)?;
        let plain=enc.encode_slots(vec,slots,top,Payload::Complex,nf)?;
        let vals=plain.iter().flatten().map(|&i|i as W).collect::<Vec<_>>();
        u.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&vals)?;
        forward(&ctx,&ex.compute,&mut u.buf,Span::Q{top},Parts::C0)?;
        let m=PtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?,deg:1,nf,tag:Default::default()};
        Ok(unsafe{Pt::from_raw(m,u.buf.r().base)})
    };
    let sign=std::fs::read("tmp/ee/sign.f64")?.chunks_exact(8).map(|b|Complex::new(f64::from_le_bytes(b.try_into().unwrap()),0.)).collect::<Vec<_>>();
    let finmask=build_pt(&mut fmask,28,&sign)?;
    let gumask=build_pt(&mut gmask,24,&vec_mask)?;
    let more:Value=serde_json::from_slice(&std::fs::read("tmp/ee/extra.json")?)?;
    let extra=|k:&str|{
        assert!(regs.len()>=more[k]["regs"].as_u64().unwrap()as usize);
        more[k]["insns"].as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>()
    };
    assert!(regs.len()>=11);let frontcode=extra("front");let lastgu=extra("gu");let lastnorm=extra("final");
    let block=std::env::var("T1_TAIL")?.parse::<usize>()?;
    assert!(matches!(block,4|8|16|32));
    let tail:Value=serde_json::from_slice(&std::fs::read(format!("{}/tail{block}.json", ni_paths.plans_dir))?)?;
    assert!(tail["error"].as_f64().unwrap()<1e-8);
    assert!(regs.len()>=tail["final"]["regs"].as_u64().unwrap()as usize);
    let compact=tail["final"]["insns"].as_array().unwrap().iter().map(Op::parse).collect::<Vec<_>>();
    println!("final RMSNorm instructions stock {} compact {} block {block}",lastnorm.len(),compact.len());
    
    // Page-locked input and reply buffers live beyond all graph executions.
// The CPU reuses them only after the terminal event and write_all have completed.
unsafe extern "C" {
    fn cudaHostAlloc(p:*mut *mut c_void,n:usize,flags:u32)->i32;
    fn cudaFreeHost(p:*mut c_void)->i32;
}
struct HostPage(*mut u32,usize);
impl HostPage {
    fn new(words:usize)->Self{
        let mut p=std::ptr::null_mut();
        unsafe{
            assert_eq!(cudaHostAlloc(&mut p,words*4,0),0);
            assert!(!p.is_null());
            std::ptr::write_bytes(p.cast::<u32>(),0,words);
        }
        Self(p.cast(),words)
    }
    fn view(&mut self)->&mut [u32]{
        unsafe{std::slice::from_raw_parts_mut(self.0,self.1)}
    }
}
impl Drop for HostPage{
    fn drop(&mut self){unsafe{assert_eq!(cudaFreeHost(self.0.cast()),0);}}
}
let mut input_page=HostPage::new(20*n);
let mut output_page=HostPage::new(12*n);
let query=input_page.view();
let seed_moduli:[u64;5]=std::array::from_fn(|i|chain.q[i] as u64);
    #[link(name="t1frame")]
    unsafe extern "C"{
        fn t1_public_frame(s:*mut c_void,host:*const u32,seed:*mut u32,a:*mut u32,b:*mut u32,
            primes:*const u64,reference:*const u32)->i32;
    }
    let frame_mode=std::env::var("T1_FRAME")?.parse::<usize>()?;
    assert_eq!(frame_mode,1);
    let mut frame_page=HostPage::new(80);
    let frame=frame_page.view();
    assert_eq!(frame.len(),80);
assert!(seed_moduli.iter().all(|p|*p>2 && *p<1u64<<28));
assert_eq!(rayon::current_num_threads(),12);
assert_eq!(n,65536);
let answer=output_page.view();
let mut edges=[std::ptr::null_mut::<c_void>();4];
let mut edge_nodes=[0usize;4];
let mut edge_replays=[0usize;4];
let mut replay_scale=0.0f64;
macro_rules! edge_begin{($make:expr)=>{{
    if $make{
        ex.compute.sync()?;
        unsafe{assert_eq!(cudaStreamBeginCapture(stream,0),0);}
    }
}}}
macro_rules! edge_end{($make:expr,$j:expr)=>{{
    if $make{
        assert!(edges[$j].is_null());
        let mut captured=std::ptr::null_mut::<c_void>();
        unsafe{
            assert_eq!(cudaStreamEndCapture(stream,&mut captured),0);
            assert!(!captured.is_null());
            assert_eq!(cudaGraphGetNodes(captured,std::ptr::null_mut(),&mut edge_nodes[$j]),0);
            assert!(edge_nodes[$j]>0);
            assert_eq!(cudaGraphInstantiate(&mut edges[$j],captured,0),0);
            assert_eq!(cudaGraphDestroy(captured),0);
            assert_eq!(cudaGraphLaunch(edges[$j],stream),0);
        }
    }
}}}
macro_rules! edge_play{($j:expr)=>{{
    assert!(!edges[$j].is_null());
    unsafe{assert_eq!(cudaGraphLaunch(edges[$j],stream),0);}
    edge_replays[$j]+=1;
}}}

    let mtop=|top:usize|->Res<CtMeta>{
        let mut v=CtMeta::new(pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?,1).with_nf(ctx.scale.sf(top as i32)?);
        v.slots=slots as u32;Ok(v)
    };
    macro_rules! babies{($rot:expr,$rows:expr,$pg:expr)=>{{
        for bidx in 0..64{
            let q=lane.buf.r();
            unsafe{assert_eq!(edge_baby(edge,stream,q.base,q.part_stride,$rows,bidx+64*$pg),0);}
            if bidx!=63{
                rotate(&ctx,&mut ex,kc,&sh,&$rot[&1],&lane,1,&mut other)?;
                std::mem::swap(&mut lane,&mut other);
            }
        }
    }}}
    macro_rules! gemv{($rot:expr,$top:expr,$mode:expr,$page:expr)=>{{
        let meta=mtop($top)?;
        for gidx in (0..64).rev(){
            let w=product.buf.w();
            let check=pending_both>0;
            if check{
                unsafe{assert_eq!(edge_dot(edge,stream,w.base,w.part_stride,$mode,gidx,$page),0);}
                pending_both-=1;
            }
            unsafe{assert_eq!(t1_both(edge,stream,w.base,w.part_stride,$mode,gidx,$page,
                edge_moduli.as_ptr(),i32::from(check),both),0);}
            if check&&gidx==0{
                let k=$mode;let page=$page;
                println!("both verify mode {k} page {page} words {}",64*2*n*($top+1));
            }
            product.meta=meta;product.buf.k=1;
            if gidx==63{std::mem::swap(&mut product,&mut giant);}
            else{
                rotate(&ctx,&mut ex,kc,&sh,&$rot[&64],&giant,64,&mut other)?;
                add!(&mut giant,&other,&product);
            }
        }
    }}}
    let twins=std::env::var("T1_TWINS")?.parse::<usize>()?;
    assert!((1..=2).contains(&twins)&&pending_both==0);
    for k in [1,64,4096,8192,16384]{assert!(ar[&k].reads_in_place(KskSource::Regen));}
    assert!(acj.reads_in_place(KskSource::Regen)&&rot[&64].reads_in_place(KskSource::Regen));
    let mut twin_lane=reg!();
    let mut twin_other=reg!();
    let mut twin_product=reg!();
    let mut twin_giant=reg!();
    let mut twin_hold=take!(2);
    macro_rules! twins_start{()=>{{
        ex.join_aux()?;
        mready.record(&ex.compute)?;
        mex.compute.wait(&mready)?;
    }}}
    macro_rules! twins_end{()=>{{
        mex.join_aux()?;
        mdone.record(&mex.compute)?;
        ex.compute.wait(&mdone)?;
    }}}
    macro_rules! twins_save{($value:expr,$slot:expr)=>{{
        let src=$value;
        let dst=&mut twin_hold[$slot];
        for p in 0..2{
            dst.buf.buf.copy_from_at(&ex.compute,p*lay.poly_words(),&src.buf.buf,p*lay.poly_words(),3*n)?;
        }
    }}}
    macro_rules! twins_compare{($op:expr,$a:expr,$b:expr)=>{{
        for (j,t) in [$a,$b].iter().enumerate(){
            unsafe{assert_eq!(t1_verify_cache_pages(t.buf.r().base,twin_hold[j].buf.r().base,3,1,stream),0);}
        }
        println!("twins verify {} words {}",$op,12*n);
    }}}
    macro_rules! twins_select_ingest{($seq:expr)=>{{let num=$seq;
        // The H2D copies precede the fork so the second stream sees the
        // corresponding immutable ciphertext. Each writes 64 disjoint slots.
        for pg in 0..2usize{
            let lane=if pg==0{&mut lane}else{&mut twin_lane};
            lane.meta=mtop(4)?;lane.buf.k=1;
            for part in 0..1{
                let off=(2*part+pg)*5*n;
                let dst=lane.buf.w();
                assert!(off+5*n<=query.len()&&dst.part_stride as usize>=5*n);
                unsafe{assert_eq!(cudaMemcpyAsync(dst.base.cast::<u32>().add(part*dst.part_stride as usize).cast(),
                    query.as_ptr().add(off).cast(),5*n*4,1,stream),0);}
            }
        }
        {
            let a=lane.buf.w();
            let b=twin_lane.buf.w();
            assert!(a.part_stride as usize>5*n+80&&b.part_stride as usize>=5*n);
            unsafe{
                let seed=a.base.cast::<u32>().add(5*n);
                let dst_a=a.base.cast::<u32>().add(a.part_stride as usize);
                let dst_b=b.base.cast::<u32>().add(b.part_stride as usize);
                let reference=if num==0{query.as_ptr().add(10*n)}else{std::ptr::null()};
                assert_eq!(t1_public_frame(stream,frame.as_ptr(),seed,dst_a,dst_b,seed_moduli.as_ptr(),reference),0);
            }
            if num==0{println!("public verify paths 2 words {}",10*n);}
        }
    }}}
    macro_rules! twins_select_rotate{()=>{{
        twins_start!();
        for pg in 0..2i32{
            let (input,tmp,worker)=if pg==0{(&mut lane,&mut other,&mut ex)}else{(&mut twin_lane,&mut twin_other,&mut mex)};
            for bidx in 0..64{
                let q=input.buf.r();
                unsafe{assert_eq!(edge_baby(edge,worker.compute.raw(),q.base,q.part_stride,5,bidx+64*pg),0);}
                if bidx!=63{
                    rotate(&ctx,worker,kc,&sh,&ar[&1],input,1,tmp)?;
                    std::mem::swap(input,tmp);
                }
            }
        }
        twins_end!();
    }}}
    macro_rules! twins_giants{($rot:expr,$top:expr,$lookup:expr)=>{{
        let meta=mtop($top)?;
        // Exactly one call populates both 64-entry banks. Record the fork
        // only after that call, before either chain consumes its next row.
        let w=product.buf.w();
        unsafe{assert_eq!(t1_both(edge,stream,w.base,w.part_stride,if $lookup{0}else{2},63,0,
            edge_moduli.as_ptr(),0,both),0);}
        twins_start!();
        for branch in 0..2i32{
            let (product,giant,tmp,worker,arith)=if branch==0{
                (&mut product,&mut giant,&mut other,&mut ex,&mut ops)
            }else{
                (&mut twin_product,&mut twin_giant,&mut twin_other,&mut mex,&mut mops)
            };
            let (mode,page)=if $lookup{(branch,0)}else{(2,branch)};
            for gidx in (0..64).rev(){
                if branch!=0||gidx!=63{
                    let w=product.buf.w();
                    unsafe{assert_eq!(t1_both(edge,worker.compute.raw(),w.base,w.part_stride,mode,gidx,page,
                        edge_moduli.as_ptr(),0,both),0);}
                }
                product.meta=meta;product.buf.k=1;
                if gidx==63{std::mem::swap(product,giant);}
                else{
                    rotate(&ctx,worker,kc,&sh,&$rot[&64],giant,64,tmp)?;
                    arith.add(&ctx,worker,&sh,one!(giant),&[tmp],&[product])?;
                }
            }
            if $lookup{
                conjugate(&ctx,worker,kc,&sh,&acj,giant,tmp)?;
                arith.add_inplace(&ctx,worker,&sh,one!(giant),&[tmp])?;
                for r in [4096i64,8192,16384]{
                    rotate(&ctx,worker,kc,&sh,&ar[&r],giant,r,tmp)?;
                    arith.add_inplace(&ctx,worker,&sh,one!(giant),&[tmp])?;
                }
                giant.meta.deg=2;giant.meta.nf=ctx.scale.sf(4)?.powi(2);
                arith.rescale(&ctx,worker,&sh,one!(giant))?;
                assert_eq!(giant.top(ctx.shape)?,2);
                for r in 0..2{
                    lookup[branch as usize].buf.buf.copy_from_at(&worker.compute,r*lay.poly_words(),
                        &giant.buf.buf,r*lay.poly_words(),3*n)?;
                }
            }
        }
        twins_end!();
    }}}

    macro_rules! select{()=>{{
        for pg in 0..2usize{
            lane.meta=mtop(4)?;lane.buf.k=1;
            for part in 0..2{
                let off=(2*part+pg)*5*n;
                let dst=lane.buf.w();
                assert!(off+5*n<=query.len() && dst.part_stride as usize>=5*n);
                unsafe{assert_eq!(cudaMemcpyAsync(dst.base.cast::<u32>().add(part*dst.part_stride as usize).cast(),
                    query.as_ptr().add(off).cast(),5*n*4,1,stream),0);}
            }
            babies!(ar,5,pg as i32);
        }
        for mode in 0..2usize{
            gemv!(ar,4,mode as i32,0);
            conjugate(&ctx,&mut ex,kc,&sh,&acj,&giant,&mut other)?;
            accum!(&mut giant,&other);
            for r in [4096i64,8192,16384]{
                rotate(&ctx,&mut ex,kc,&sh,&ar[&r],&giant,r,&mut other)?;
                accum!(&mut giant,&other);
            }
            giant.meta.deg=2;giant.meta.nf=ctx.scale.sf(4)?.powi(2);
            settle!(&mut giant);assert_eq!(giant.top(ctx.shape)?,2);
            for r in 0..2{lookup[mode].buf.buf.copy_from_at(&ex.compute,r*lay.poly_words(),&giant.buf.buf,r*lay.poly_words(),3*n)?;}
        }
    }}}
    macro_rules! classify{($id:expr)=>{{
        let h=regs[$id].as_ref().unwrap();
        let nf=h.meta.nf*1073741824.;
        assert_eq!(h.top(ctx.shape)?,7);
        lane.meta=mtop(2)?;lane.buf.k=1;
        for p in 0..2{lane.buf.buf.copy_from_at(&ex.compute,p*lay.poly_words(),&h.buf.buf,p*lay.poly_words(),3*n)?;}
        babies!(rot,3,0);
        for page in 0..2{
            gemv!(rot,2,2,page);
            twins_save!(&giant,page as usize);
            for part in 0..2{
                let pos=(page as usize*2+part)*3*n;
                let q=giant.buf.r();
                assert!(pos+3*n<=answer.len() && q.part_stride as usize>=3*n);
                unsafe{assert_eq!(cudaMemcpyAsync(answer.as_mut_ptr().add(pos).cast(),
                    q.base.cast::<u32>().add(part*q.part_stride as usize).cast(),3*n*4,2,stream),0);}
            }
        }
        nf
    }}}
    macro_rules! twin_head{($id:expr,$check:expr)=>{{
        let h=regs[$id].as_ref().unwrap();
        let nf=h.meta.nf*1073741824.;
        assert_eq!(h.top(ctx.shape)?,7);
        lane.meta=mtop(2)?;lane.buf.k=1;
        for p in 0..2{lane.buf.buf.copy_from_at(&ex.compute,p*lay.poly_words(),&h.buf.buf,p*lay.poly_words(),3*n)?;}
        babies!(rot,3,0);
        twins_giants!(rot,2,false);
        if $check{twins_compare!("head",&giant,&twin_giant);}
        for page in 0..2{
            let giant=if page==0{&giant}else{&twin_giant};
            for part in 0..2{
                let pos=(page as usize*2+part)*3*n;
                let q=giant.buf.r();
                assert!(pos+3*n<=answer.len() && q.part_stride as usize>=3*n);
                unsafe{assert_eq!(cudaMemcpyAsync(answer.as_mut_ptr().add(pos).cast(),
                    q.base.cast::<u32>().add(part*q.part_stride as usize).cast(),3*n*4,2,stream),0);}
            }
        }
        nf
    }}}
    let mut jobs=vec![std::ptr::null_mut::<c_void>();count];
    let mut nodes=vec![0usize;count];
    let mut launches=0usize;
    let mut position_updates=0usize;
    let mut row_updates=0usize;
    let mut stores=[0usize;2];
    let addresses=caches.iter().map(|bank|bank.iter().map(|ct|ct.buf.r().base as usize).collect::<Vec<_>>()).collect::<Vec<_>>();

    let bos_t=Instant::now();
    let full_bos=std::fs::read(format!("{}/gv/bos.c128", ni_paths.tables_dir))?;
    assert_eq!(full_bos.len(),31*2*64*8*16);
    for ix in 0..count{
            let pos=ix;let warm=&mut cold[ix];
            let st=Instant::now();
            for (k,ct)in warm.iter_mut().enumerate(){

                let top=history_layout(ix,k).nq-1;
                let ctx=if ix==31{&ctx}else{&ft_ctx};
                let sf=ctx.scale.sf(top as i32)?;
                let mut m=CtMeta::new(pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?,1).with_nf(sf);
                if ix!=31{m.nf*=sf;m.deg=2;}
                m.slots=slots as u32;
                let st0=(pos*16+k)*slots*8;
                let factor=match(ix==31,k<if ix==31{8}else{16}){(true,true)=>kg,(true,false)=>vg*2f64.powi(-(loss as i32)),(false,true)=>0.125,(false,false)=>ft_vgain};
                let val=if ix<31{
                    let (position,delta,gain)=if k<16{(4*(k/4),4*(k%4),1.)}else{(k%8,32*(((k-16)/8)%2)+64-(k-16)/16,8192.)};
                    let mut val=vec![Complex::new(0.,0.);slots];
                    for j in 0..64{
                        let d=(4*position+j/16+delta)%64;
                        let offset=(((ix*2+usize::from(k>=16))*64+d)*8+j%8)*16;
                        let s=&full_bos[offset..offset+16];
                        val[position*64+j]=Complex::new(
                            f64::from_le_bytes(s[..8].try_into().unwrap())*gain*factor,
                            f64::from_le_bytes(s[8..].try_into().unwrap())*gain*factor);
                    }
                    val
                }else{raw[st0..st0+8*slots].chunks_exact(8).map(|s|Complex::new(
                   f32::from_le_bytes(s[..4].try_into().unwrap())as f64*factor,
                   f32::from_le_bytes(s[4..].try_into().unwrap())as f64*factor)).collect::<Vec<_>>()};
                let plain=enc.encode_slots(&val,slots,top,Payload::Complex,m.nf)?;

                insertion.buf.buf.zero(&ex.compute)?;
                let words=plain.iter().flatten().map(|&i|i as W).collect::<Vec<_>>();
                insertion.buf.upload_rows(&ex.compute,0,0,&(0..=top).collect::<Vec<_>>(),&words)?;
                forward(&ctx,&ex.compute,&mut insertion.buf,Span::Q{top},Parts::C0)?;
                insertion.meta=m;
                ct.meta=insertion.meta;
                ct.buf.k=1;
                let active=(top+1)*n;
                let src_stride=insertion.buf.r().part_stride as usize;
                assert_eq!(src_stride,lay.poly_words());
                assert_eq!(ct.buf.r().part_stride as usize,active);
                assert_eq!(ct.top(ctx.shape)?,top);
                for part in 0..2{
                    ct.buf.buf.copy_from_at(&ex.compute,part*active,&insertion.buf.buf,part*src_stride,active)?;
                }
            }
            ex.compute.sync()?;fill_s.push(st.elapsed().as_secs_f64());

        }

    let bos_s=bos_t.elapsed().as_secs_f64();
    let rep=1usize;let events_on=false;
    let ready_s=t0.elapsed().as_secs_f64();
    unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}
    let setup=json!({"n":n,"ready_s":ready_s,"gpu_used_B":room[1]-room[0],"capacity_B":room[1],"single":std::env::var("T1_SINGLE")?,"basis":std::env::var("T1_BASIS")?,"fx_ops":ft_prog.len(),"fx_plain_B":fx_plain_bytes,"dot":std::env::var("T1_DOT")?,"pfirst":std::env::var("T1_PFIRST")?,"write":std::env::var("T1_WRITE")?,"spatial":"gg","slot":std::env::var("T1_SLOT")?,"pages":std::env::var("T1_PAGES")?,"bank":std::env::var("T1_BANK")?,"extra_rotations":[72,-320,-384,-448,-512,768,496,-496],"gi_relin":7,"gj_relin":14,"gj_masks_B":31*gj_words*4,"gm":std::env::var("T1_GM")?,"gm_drop":5,"gm_calls":31,"low":std::env::var("T1_LOW")?,"share":share_mode,"share_rows":25,"gv":std::env::var("T1_GV")?,"gv_bank_rows":529,"gv_group":gv_group,"gv_late_rows":509,"share_gain":ft_gain[0],"fixed":std::env::var("T1_FIXED")?,"qend":std::env::var("T1_QEND")?,"er":std::env::var("T1_ER")?,"seeded_input":true,"both":both,"rows":std::env::var("T1_ROWS")?,"forward":std::env::var("HW5X_FWD")?,"gs":std::env::var("T1_GS")?,"gs_common":ft_gain[4],"gs_from":if use_gs{5}else{32},"gs_calls":if use_gs{27}else{0},"flow":flow,"flow_bytes":flow_bytes,"dual":dual,"dual_bytes":dual_bytes,"split":split,"mlanes":mlanes,"mlanes_bytes":mplan.total(),"fxlanes":fxlanes,"nlanes":nlanes,"twins":twins,"bcast":bflag,"bcast_bytes":bbytes,"bcast_s":bsecs,"hs":hs,"hn":hn,"hn_ratio":hn_ratio,"hn_early":hn_early,"hn_late":hn_late,"frame":frame_mode,"cn":std::env::var("T1_CN")?,"ft_fused":true,"direct":31,"lifts":66,"bucket_min":ft_min,"ft_B":ft_bytes,"kv_B":history_bytes,"bos_store_B":history_bytes,
        "mask_B":public_b,"matrix_s":matrix_s,"bos_s":bos_s,"key_import_s":import_s,"weighted_key_s":key_s,
        "config":"t1full","security":"unverified","secret_on_server":false,"layers":32,"mlps":32,"head":true,
        "lookup_B":2u64*4096*65536*10*4,"head_B":2u64*4096*65536*3*4,"slots":slots,
        "gu_QKV_B_each":mem[2],"o_B_each":metrics[3],"o_reference_B_each":metrics[2],"out":std::env::var("T1_OUT")?,"preparation_layer_s":layer_s,"preparation_o_s":dw_load_s});
    std::fs::write("setup.json",setup.to_string())?;
    println!("READY {ready_s:.3} s used {}",room[1]-room[0]);
    let reduction_mode=std::env::var("T1_REDUCE")?.parse::<u8>()?;
    assert!(reduction_mode<=7);
    let hmode=std::env::var("T1_FOLD")?.parse::<u8>()?;
    assert!(hmode<=7);
        let fold_ops=hmode&1!=0;
        let fold_pair=hmode&2!=0;
        let fold_square=hmode&4!=0;
        assert!(rr_on);
        println!("fold operations {fold_ops} pair {fold_pair} square {fold_square}");

    let t1_roll_code=std::env::var("T1_LADDER")?.parse::<u8>()?;
    assert!(t1_roll_code<=11);
        unsafe extern "C"{fn t1_columns(enable:i32)->i32;}
        unsafe{assert_eq!(t1_columns((t1_roll_code&1)as i32),0);}
        let shift_mode=[0,1,2,1,0,2][(t1_roll_code/2)as usize];
        let high_mode=t1_roll_code>=6;
        println!("NTT column option {} head mode {} higher rotation groups {}",t1_roll_code&1,shift_mode,high_mode);

    let t1_turn=std::env::var("T1_TURN")?.parse::<u8>()?;
    assert!(t1_turn<8);
    let level=std::env::var("T1_GRID")?.parse::<u8>()?;
        unsafe extern "C" { fn t1_set_grid(value:i32)->i32; }
        unsafe { assert_eq!(t1_set_grid(level as i32),0); }
        println!("Programmatic launch flags {}",level);
    assert!(level<=7);
    // ── non-interactive argmax: tables and macros (spliced from argmax_lab.rs //@T) ──
    const V:usize=128256;const NQ:usize=4;const PAD_U:f64=-0.3;const USCALE:f64=64.0;const UF:f64=0.09;const UQ:f64=0.25;
    let (cf,pcf,bcf,out_cf)=(7u32,5u32,2u32,3u32);
    let nrounds=10usize;let npt=a_npt;
    let debug=false;let prof=false;let mut pr=[0f64;8];let srv_mode=true;let args:Vec<String>=Vec::new();
    let a_prof=std::env::var("NI_PROF").as_deref()==Ok("1");
    let a_fast_bts=std::env::var("NI_FAST_BTS").map(|v|v!="0").unwrap_or(true);
    let a_gm_fin=std::env::var("NI_GM_FINISH").map(|v|v!="0").unwrap_or(true);
    let a_rdirect:usize=std::env::var("NI_RDIRECT").ok().and_then(|v|v.parse().ok()).unwrap_or(5);
    let a_graph=!a_prof&&std::env::var("NI_ARG_GRAPH").map(|v|v!="0").unwrap_or(true);
    let a_mlut=std::env::var("NI_MLUT").map(|v|v!="0").unwrap_or(true);
    let mut ni_arg_total:usize=0;
    let arg_ev0=Event::timing(&dev)?;let arg_ev1=Event::timing(&dev)?;
    println!("[ni-opt] a_fast_bts={a_fast_bts} a_gm_fin={a_gm_fin} a_rdirect={a_rdirect} a_graph={a_graph} a_mlut={a_mlut} a_prof={a_prof}");
    let (p0,p1)=(chain.q[0],chain.q[1]);
    let q0q2=p0 as f64*p1 as f64*chain.q[2] as f64;
    let lvl=|top:usize|->Res<u32>{Ok(pc_shadow::meta::level_from_top_limb(ctx.shape,top as u32)?)};
    let a_mtop=|top:usize|->Res<CtMeta>{
        let mut v=CtMeta::new(lvl(top)?,1).with_nf(ctx.scale.sf(top as i32)?);
        v.slots=slots as u32;Ok(v)
    };
    let spfile=ni_paths.softplus_path.clone().unwrap_or_else(||format!("{}/softplus.txt", ni_paths.assets_dir));
    let sp:Vec<f64>=std::fs::read_to_string(&spfile)?.split_whitespace().map(|x|x.parse()).collect::<std::result::Result<_,_>>()?;
    let (sp_a,sp_b)=(sp[0],sp[1]);
    let spc:Vec<f64>=sp[2..].to_vec();
    struct NoDec;
    impl NoDec{fn decrypt_slots<A,B,C,D>(&mut self,_:A,_:B,_:C,_:D,_:Payload,_:Which)->Res<Vec<Vec<Complex>>>{Err("the server holds no secret".into())}}
    let mut dec=NoDec;
    let decrypt_nat=|w:&[u32],cnt:usize|->Vec<f64>{vec![0.0;cnt]};
    let s_lwe:Vec<i64>=Vec::new();
    let (u,x):(Vec<f64>,Vec<f64>)=(Vec::new(),Vec::new());
    let (i1,i2,ri)=(0usize,0usize,0usize);let (mu,var)=(0f64,1f64);
    macro_rules! decrypt_vec{($v:expr)=>{Vec::<f64>::new()}}
    macro_rules! decrypt_const{($v:expr)=>{(0f64,0f64)}}
    let mut nfp=2.114e22f64;
    let a_t0=Instant::now();

    let r_val = Route { cf: Some(cf), stc_first: true, real: true, ..Route::dense() };
    let r_p = Route { cf: Some(pcf), stc_first: true, real: true, ..Route::dense() };
    let r_bit = Route { cf: Some(bcf), stc_first: true, real: true, ..Route::dense() };
    let r_page = Route { cf: Some(2), stc_first: false, real: false, ..Route::dense() };
    let opts = CallOpts { prescaled: false, own_cf: true };
    let a_entry = a_mtop(4)?;
    // ── static device tables ────────────────────────────────────────────────────────────────────────────────────
    // positions: [0] single | pos_s: one constant on every real coefficient (64 copies x 512 scatters) |
    // pos_w: two constants, coefficients < N/4 (odd slots) and N/4.. (even slots), 32 copies x 512 scatters each
    let mut a_pos: Vec<u32> = vec![0u32; 64];
    let o_s = a_pos.len();
    for r in 0..512u32 {
        for c in 0..64u32 {
            a_pos.push(c + 64 * r);
        }
    }
    let o_w = a_pos.len();
    for r in 0..512u32 {
        for c in 0..64u32 {
            a_pos.push(if c < 32 { c + 32 * r } else { 16384 + (c - 32) + 32 * r });
        }
    }
    // stage E: class-sum read positions (levels: coefficient-index bits 14..10, 9..5, 4..0), the pair read, the
    // class stores [32 reps][1024 rows] and the quarter store [512 reps][64 rows]
    let mut o_e = Vec::new();
    for l in 0..3usize {
        o_e.push(a_pos.len());
        for c in 0..32u32 {
            a_pos.push(match l { 0 => 1024 * c, 1 => 32 * c, _ => c });
        }
    }
    let o_p2 = a_pos.len();
    a_pos.extend([0u32, 32768]);
    let mut o_st = Vec::new();
    for l in 0..3usize {
        o_st.push(a_pos.len());
        for r in 0..32u32 {
            for c in 0..32u32 {
                for j in 0..32u32 {
                    a_pos.push(match l { 0 => 1024 * c + j + 32 * r, 1 => 32 * c + j + 1024 * r, _ => c + 32 * (j + 32 * r) });
                }
            }
        }
    }
    let o_u = a_pos.len();
    for r in 0..512u32 {
        for q in 0..4u32 {
            for j in 0..16u32 {
                a_pos.push(8192 * q + j + 16 * r);
            }
        }
    }
    d_pos.upload_at(&ex.compute, 0, &a_pos)?;
    let pp = |o: usize| (d_pos.vptr() as *const u32).wrapping_add(o) as *const c_void;
    // index tables (int32 pairs)
    let nw = 18usize;
    let mut a_idx: Vec<i32> = Vec::new();
    let mut o_pref = Vec::new();
    let mut st = 1usize;
    while st < nw {
        o_pref.push(a_idx.len());
        for i in 0..nw {
            a_idx.extend([i as i32, if i >= st { (i - st) as i32 } else { -1 }]);
        }
        st *= 2;
    }
    let mut o_fold = Vec::new();
    let mut cnt = nw;
    while cnt > 1 {
        o_fold.push((a_idx.len(), cnt.div_ceil(2)));
        for i in 0..cnt.div_ceil(2) {
            a_idx.extend([2 * i as i32, if 2 * i + 1 < cnt { (2 * i + 1) as i32 } else { -1 }]);
        }
        cnt = cnt.div_ceil(2);
    }
    let o_same = a_idx.len();
    for i in 0..64 {
        a_idx.extend([i as i32, -1]);
    }
    let o_cp1 = a_idx.len();
    for _ in 0..64 {
        a_idx.extend([0i32, -1]);
    }
    let o_cp2 = a_idx.len();
    for i in 0..64 {
        a_idx.extend([if i < 32 { 0i32 } else { 1 }, -1]);
    }
    // stage E tables
    let mut tab = |v: Vec<[i32; 2]>| -> usize {
        let o = a_idx.len();
        for p in v {
            a_idx.extend(p);
        }
        o
    };
    let o_f32: Vec<(usize, usize)> = [16usize, 8, 4, 2, 1].iter().map(|&c| (tab((0..c).map(|i| [2 * i as i32, 2 * i as i32 + 1]).collect()), c)).collect();
    let o_g32 = tab((0..16).map(|i| [32 + 2 * i, 33 + 2 * i]).collect());
    let o_ct = tab((0..32).map(|c| [c, 0]).collect());
    let o_pp: Vec<usize> = [1i32, 2, 4].iter().map(|&st| tab((0..32).map(|c| [c, if c % 8 >= st { c - st } else { -1 }]).collect())).collect();
    let o_r2 = tab((0..36).map(|r| if r < 32 { [if r % 8 >= 1 { r - 1 } else { -1 }, -1] } else { [8 * (r - 32) + 7, -1] }).collect());
    let o_ea = tab(vec![[32, -1], [32, 33], [32, 33]]);
    let o_eb = tab(vec![[0, -1], [1, -1], [2, 34]]);
    let o_s1 = tab((0..32).map(|c| [32 + c, c]).collect());
    let o_s2 = tab((0..32).map(|c| [c, c]).collect());
    let o_s3 = tab((0..32).map(|c| [c, c / 8 - 1]).collect());
    let o_s4 = tab((0..32).map(|c| [c, 0]).collect());
    let o_z = tab(vec![[2, 35]]);
    let o_dz = tab((0..32).map(|c| [c, if c == 0 { 32 } else { -1 }]).collect());
    let o_c32 = tab((0..1024).map(|r| [r / 32, -1]).collect());
    let o_c16 = tab((0..64).map(|r| [r / 16, -1]).collect());
    let o_m1 = tab(vec![[1, 2], [1, 4], [0, 2], [0, 3]]);
    let o_m2 = tab(vec![[0, 3], [1, 5], [2, 4], [3, 5]]);
    let o_uq = tab(vec![[0, 0], [0, 1], [1, 2], [1, 3]]);
    let o_b0 = tab((0..5usize).flat_map(|b| {
        let ones: Vec<i32> = (0..32i32).filter(|c| ((c >> b) & 1) != 0).collect();
        (0..8usize).map(move |i| [ones[2 * i], ones[2 * i + 1]])
    }).collect());
    let o_b1 = tab((0..20i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_b2 = tab((0..10i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_b3 = tab((0..5i32).map(|i| [2 * i, 2 * i + 1]).collect());
    let o_qb = tab(vec![[1, 3], [2, 3]]);
    let idx_u: Vec<u32> = a_idx.iter().map(|&x| x as u32).collect();
    d_idx.upload_at(&ex.compute, 0, &idx_u)?;
    let ip = |o: usize| (d_idx.vptr() as *const u32).wrapping_add(o) as *const c_void;
    // test vectors
    let qb = sw.params.q_br;
    let natv = |v: f64| ((v * p0 as f64 / 4.0).round() as i64).rem_euclid(p0 as i64) as u64;
    // PBS inputs carry sigma ~ 6e-3 (mod switch to 2 n_br): discrete levels sit 0.1 apart (margin 0.05 = 8 sigma)
    let off64 = ((qb as f64) / 4.0 * 0.05).round() as u64;
    let fa1 = |m: f64| {
        let k = ((10.0 * m + 9.0).round()).clamp(0.0, 18.0);
        0.9f64.sqrt() * 2f64.powf(k.min(9.0) / 2.0) / 32.0
    };
    let fa2 = |m: f64| {
        let k = ((10.0 * m + 9.0).round()).clamp(0.0, 18.0);
        0.5 * 2f64.powf((k - 9.0).max(0.0) / 2.0) / 32.0
    };
    // mean: m = sum_all(u) / 16384 -> 2 mu_valid ; variance: m = sum_valid(d^2) / 512 -> 0.5 / (hw sqrt(var))
    let npad = (NQ * slots - V) as f64;
    let f_mu = |m: f64| 2.0 * (16384.0 * m - npad * PAD_U) / V as f64;
    let hw = (sp_b - sp_a) / 2.0 * 22.0; // tau = z / hw - c_tau
    let c_tau = (2.0 * 3.0 / 22.0 + (sp_a + sp_b)) / (sp_b - sp_a);
    let f_g = |m: f64| 0.5 / (hw * (512.0 * m.max(0.1) / V as f64).sqrt());
    let tvs: Vec<Vec<u64>> = vec![
        pc_tfhe::chain::native_tv(tl, qb, |_| -0.05),                              // 0: window flag (x 1/32, with the offset)
        pc_tfhe::chain::native_tv(tl, qb, |m| if m >= 0.0 { -0.05 } else { 0.05 }), // 1: [m < 0] / 32
        pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value(fa1(m))),                     // 2
        pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value(fa2(m))),                     // 3
        pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value(f_mu(m))),                    // 4
        pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value(f_g(m))),                     // 5
        pc_tfhe::pbs::interleave(&[
            pc_tfhe::pbs::test_vector(tl / 2, qb, |m| sw.lut_value(fa1(m))),
            pc_tfhe::pbs::test_vector(tl / 2, qb, |m| sw.lut_value(fa2(m))),
        ]),                                                                              // 6: kl=2 (fa1, fa2)
        pc_tfhe::pbs::interleave(&[
            pc_tfhe::chain::native_tv(tl / 2, qb, |m| if m >= -0.44 { UF / 2.0 } else { -UF / 2.0 }),
            pc_tfhe::chain::native_tv(tl / 2, qb, |m| if m >= 0.35 { UF / 2.0 } else { -UF / 2.0 }),
        ]),                                                                              // 7: kl=2 (f, g) shifted -0.50
        pc_tfhe::chain::native_tv(tl, qb, |m| if m >= 0.0 { UF / 2.0 } else { -UF / 2.0 }), // 8: [m >= 0] UF (with the offset)
        pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value(if m >= 0.0 { 1.0 } else { 0.0 })), // 9: [m >= 0], the store's format
        pc_tfhe::chain::native_tv(tl, qb, |m| if m >= 0.0 { UQ / 2.0 } else { -UQ / 2.0 }), // 10: [m >= 0] UQ (with the offset)
        pc_tfhe::chain::native_tv(tl, qb, |m| {
            let i = ((m / UQ + 3.5).round().clamp(0.0, 7.0)) as usize; // 11: mux(sel; x1, x0) UQ at index 4 sel + 2 x1 + x0
            let o = if i & 4 != 0 { i & 2 != 0 } else { i & 1 != 0 };
            if o { UQ } else { 0.0 }
        }),
    ];
    let tv12 = pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value((0.4 / m.max(0.02)).clamp(0.5, 16.0) / 16.0)); // 12: renorm 0.8 / T (x 1/16)
    d_tv.upload_at(&ex.compute, 12 * 2 * tl, &pc_gpu::tfhe::tv_residues(&sw.bsk, &tv12))?;
    let tv13 = pc_tfhe::pbs::test_vector(tl, qb, |m| sw.lut_value((0.78 / (1.15 * m).max(0.014)).sqrt().clamp(0.5, 7.5) / 16.0)); // 13: direct sqrt(0.78/S2)/16
    d_tv.upload_at(&ex.compute, 13 * 2 * tl, &pc_gpu::tfhe::tv_residues(&sw.bsk, &tv13))?;
    let off_uf = ((qb as f64) / 4.0 * UF / 2.0).round() as u64;
    let off_uq = ((qb as f64) / 4.0 * UQ / 2.0).round() as u64;
    let tvr: Vec<u32> = tvs.iter().flat_map(|t| pc_gpu::tfhe::tv_residues(&sw.bsk, t)).collect();
    d_tv.upload_at(&ex.compute, 0, &tvr)?;
    let tv_base = d_tv.vptr() as *const u32;
    let tvp = move |k: usize| tv_base.wrapping_add(k * 2 * tl) as *const c_void;
    let shifts: Vec<u32> = (0..nw as u32).collect();
    let a_gain = (1u64 << (out_cf - bcf)) as f64;

    // ── register access and op macros ───────────────────────────────────────────────────────────────────────────
    let rp = a_regs.as_mut_ptr();
    macro_rules! R { ($i:expr) => { unsafe { &*rp.add($i) } } }
    macro_rules! RM { ($i:expr) => { unsafe { &mut *rp.add($i) } } }
    macro_rules! one_r { ($i:expr) => { std::slice::from_mut(RM!($i)) } }
    macro_rules! mul { ($o:expr, $a:expr, $b:expr) => { a_ops.mult(&ctx, &mut ex, kc, &sh, &rk, RM!($o), R!($a), R!($b))? } }
    macro_rules! sqr { ($o:expr, $a:expr) => { a_ops.square(&ctx, &mut ex, kc, &sh, &rk, RM!($o), R!($a))? } }
    macro_rules! addi { ($o:expr, $b:expr) => { a_ops.add_inplace(&ctx, &mut ex, &sh, one_r!($o), &[R!($b)])? } }
    macro_rules! subi { ($o:expr, $b:expr) => { a_ops.sub_inplace(&ctx, &mut ex, &sh, one_r!($o), &[R!($b)])? } }
    macro_rules! addc { ($o:expr, $c:expr) => { a_ops.add_scalar_inplace(&ctx, &mut ex, &sh, one_r!($o), &[$c])? } }
    macro_rules! real { ($x:expr) => { a_ops.realize(&ctx, &mut ex, &sh, one_r!($x))? } }
    macro_rules! dbl { ($x:expr, $n:expr) => { for _ in 0..$n { if !a_ops.add_self_inplace(&ctx, &mut ex, &sh, RM!($x), false)? { real!($x); if !a_ops.add_self_inplace(&ctx, &mut ex, &sh, RM!($x), false)? { return Err("add_self".into()); } } } } }
    macro_rules! rotl { ($o:expr, $a:expr, $s:expr) => { rotate(&ctx, &mut ex, kc, &sh, &rot[&($s as i64)], R!($a), $s as i64, RM!($o))? } }
    macro_rules! topof { ($x:expr) => { ctx.top_of(R!($x).meta.level)? } }
    macro_rules! sync { () => { if a_prof { ex.compute.sync()? } } }
    // registers
    const XV: usize = 0; // 0..4 the vector
    const T2: usize = 4;
    const T3: usize = 5;
    const T4: usize = 6;
    const T8: usize = 7;
    const T16: usize = 8;
    const TA: usize = 9;
    const TB: usize = 10;
    const TC: usize = 11;
    const T1: usize = 12;
    const Y: usize = 13;
    const CC: usize = 14;
    const V2: usize = 15; // 15..19
    const WX: usize = 19; // 19..23
    const TS: usize = 20;
    const PT0: usize = 28;
    const E0: usize = 24; // 24..28 the one-hot output
    const PTG: usize = PT0 + 32; // 3 class-sum polynomials
    const PTM: usize = PT0 + 35; // 4 quarter masks
    const PTP: usize = PT0 + 39; // the pad plaintext (server mode)
    let mut pt_cache: HashMap<(u64, u64, usize), usize> = HashMap::new();
    let mut pt_next = PT0;
    let valid_tops = [4usize, 5, 7, 8, 10, 11, 13, 14, 16, 18, 20, 22, 24, 26, 28];
    let levels_left = |top: usize| valid_tops.iter().position(|&t| t == top).unwrap_or(0);
    let mut split_meta: Option<CtMeta> = None;
    let (mut t_lift, mut t_fin, mut t_tfhe, mut t_ckks) = (0f64, 0f64, 0f64, 0f64);
    let (mut n_lift, mut n_fin, mut n_pbs) = (0usize, 0usize, 0usize);

    // Fast T1EM_RESIDENT + ordered_bank! finish on an already-NTT-forwarded split register (top 2, deg 2)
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
    }
    // sum over all slots of the 4 registers $v.. (degree 1, one level), times the pad mask when $mask, as the
    // coefficient 0 of register Y at top 2: LUT input m = sum / $range
    macro_rules! extract {
        ($v:expr, $mask:expr, $range:expr) => {{
            let m0 = R!($v).meta;
            if m0.deg != 1 {
                return Err("extract: degree 2".into());
            }
            let key = (m0.nf.to_bits(), ($range as f64).to_bits(), $mask as usize);
            let base = match pt_cache.get(&key) {
                Some(&b) => b,
                None => {
                    let nf2 = q0q2 * slots as f64 / (4.0 * m0.nf * $range as f64);
                    let b = pt_next;
                    let kinds = if $mask { 2 } else { 1 };
                    if b + kinds > PTG {
                        return Err("pt pool".into());
                    }
                    for kd in 0..kinds {
                        let vals: Vec<Complex> = (0..slots).map(|i| Complex::new(if kd == 1 && i >= V - 3 * slots { 0.0 } else { 1.0 }, 0.0)).collect();
                        let plain = enc.encode_slots(&vals, slots, 2, Payload::Complex, nf2)?;
                        let w: Vec<W> = plain.iter().flatten().map(|&i| i as W).collect();
                        RM!(b + kd).buf.upload_rows(&ex.compute, 0, 0, &[0, 1, 2], &w)?;
                        forward(&ctx, &ex.compute, &mut RM!(b + kd).buf, Span::Q { top: 2 }, Parts::C0)?;
                    }
                    pt_next += kinds;
                    pt_cache.insert(key, b);
                    b
                }
            };
            let pm = PtMeta { level: lvl(2)?, deg: 1, nf: 1.0, tag: Default::default() };
            for q in 0..NQ {
                let keep = R!($v + q).meta;
                RM!($v + q).meta.level = lvl(2)?;
                let pi = if $mask && q == NQ - 1 { base + 1 } else { base };
                let pt = unsafe { Pt::from_raw(pm, R!(pi).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(WX + q), R!($v + q), &pt)?;
                RM!($v + q).meta = keep;
            }
            for q in 1..NQ {
                addi!(WX, WX + q);
            }
            std::mem::swap(RM!(Y), RM!(WX));
        }};
    }
    // single-constant scalar LUT: coefficient 0 of Y through test vector $tv, the constant on every slot of Y / gain
    macro_rules! scalar_lut_opt {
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
    }
    // wide normalisation: Y holds theta = S / R at coefficient 0 (m = 4 theta); leaves CC = 2^(k/2) (k = windows
    // before the first set flag) x 2^-(6 - $dbl) on every slot. Returns k (debug: decrypted).
    macro_rules! wide_norm {
        ($dbl:expr) => {{
            sync!();
            let t = Instant::now();
            ts.native_load_shifted(&ctx, &ex.compute, &blt.inner, RM!(Y), pp(0), 1, &shifts, tvp(0), &[off64], &[d_w.vptr_mut()], false)?;
            if prof { sync!(); pr[0] += t.elapsed().as_secs_f64() * 1e3; }
            // prefix sums (ping-pong)
            let (mut src, mut dst) = (d_w.vptr_mut(), d_p.vptr_mut());
            let mut other = d_q.vptr_mut();
            for &o in &o_pref {
                ts.native_lin(&ctx, &ex.compute, dst, src as *const c_void, src as *const c_void, ip(o), nw, 1, 1)?;
                if src == d_w.vptr_mut() {
                    src = dst;
                    dst = other;
                } else {
                    std::mem::swap(&mut src, &mut dst);
                }
            }
            // e_i = [P_i < 1/64] / 32
            ts.native_lin_c(&ctx, &ex.compute, dst, src as *const c_void, src as *const c_void, ip(o_same), nw, 1, 0, p0 - natv(0.05))?;
            if prof { sync!(); pr[1] += t.elapsed().as_secs_f64() * 1e3; }
            ts.native_pbs(&ctx, &ex.compute, &blt.inner, dst as *const c_void, nw, tvp(1), &[off64], &[d_e.vptr_mut()])?;
            if prof { sync!(); pr[2] += t.elapsed().as_secs_f64() * 1e3; }
            // k / 32 = sum e_i
            let (mut src, mut dst) = (d_e.vptr_mut(), d_f.vptr_mut());
            let mut other = d_g.vptr_mut();
            for &(o, c) in &o_fold {
                ts.native_lin(&ctx, &ex.compute, dst, src as *const c_void, src as *const c_void, ip(o), c, 1, 1)?;
                if src == d_e.vptr_mut() {
                    src = dst;
                    dst = other;
                } else {
                    std::mem::swap(&mut src, &mut dst);
                }
            }
            ts.native_lin_c(&ctx, &ex.compute, dst, src as *const c_void, src as *const c_void, ip(o_same), 1, 1, 0, p0 - natv(0.9))?;
            let kptr = dst;
            if prof { sync!(); pr[3] += t.elapsed().as_secs_f64() * 1e3; }
            let o1 = (d_o.vptr_mut() as *mut u32).wrapping_add(a_row) as *mut c_void;
            if a_mlut {
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(6), &[0, 0], &[d_o.vptr_mut(), o1])?;
            } else {
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(2), &[0], &[d_o.vptr_mut()])?;
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, kptr as *const c_void, 1, tvp(3), &[0], &[o1])?;
            }
            if prof { sync!(); pr[4] += t.elapsed().as_secs_f64() * 1e3; }
            ts.native_lin(&ctx, &ex.compute, d_r.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_cp2), 64, 1, 0)?;
            ts.native_store(&ctx, &ex.compute, &blt.inner, d_r.vptr(), pp(o_w), 64, 512, RM!(Y))?;
            sync!();
            if prof { pr[5] += t.elapsed().as_secs_f64() * 1e3; }
            t_tfhe += t.elapsed().as_secs_f64() * 1e3;
            n_pbs += 4;
            let kdbg = if debug {
                let w = if kptr == d_f.vptr_mut() { d_f.download_range(&ex.compute, 0, a_row)? } else { d_g.download_range(&ex.compute, 0, a_row)? };
                let fl = decrypt_nat(&d_w.download_range(&ex.compute, 0, nw * a_row)?, nw);
                let s: String = fl.iter().map(|&v| if v > 0.05 { '1' } else { '0' }).collect();
                println!("[argmax]   windows {s}  k = {:.3}", decrypt_nat(&w, 1)[0] * 10.0 + 9.0);
                (decrypt_nat(&w, 1)[0] * 10.0 + 9.0).round()
            } else {
                -1.0
            };
            finish_opt!(topof!(XV) <= 16);
            if debug {
                let ph = decrypt_nat(&d_o.download_range(&ex.compute, 0, 2 * a_row)?, 2);
                let un = |x: f64| (std::f64::consts::TAU * x / 4.0).sin() / std::f64::consts::TAU * (1u64 << out_cf) as f64;
                let got = dec.decrypt_slots(&ctx, &ex.compute, &enc, R!(Y), Payload::Complex, Which::Dense)?;
                let odd: f64 = (0..slots).filter(|i| i % 2 == 1).map(|i| got[0][i].re).sum::<f64>() / (slots / 2) as f64;
                let even: f64 = (0..slots).filter(|i| i % 2 == 0).map(|i| got[0][i].re).sum::<f64>() / (slots / 2) as f64;
                println!("[argmax]   LUT outputs (LWE) A1 {:.5} A2 {:.5}; finished slots x gain: odd {:.5} even {:.5}", un(ph[0]), un(ph[1]), odd * a_gain, even * a_gain);
            }
            let t = Instant::now();
            dbl!(Y, $dbl);
            if debug {
                let got = dec.decrypt_slots(&ctx, &ex.compute, &enc, R!(Y), Payload::Complex, Which::Dense)?;
                println!("[argmax]   after {} doublings: slots 0..4 {:?} top {} deg {} nf 2^{:.2}", $dbl, (0..4).map(|i| (got[0][i].re * 1e4).round() / 1e4).collect::<Vec<_>>(), topof!(Y), R!(Y).meta.deg, R!(Y).meta.nf.log2());
            }
            rotl!(TA, Y, 1);
            mul!(CC, Y, TA);
            real!(CC);
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
            kdbg
        }};
    }
    // plaintexts of the pair read: ones (kind 0) and i (kind 1: the coefficient N/2) at scale nf2 for a register at
    // top 2 holding values at scale $nf, LUT input m = sum / $range
    let mut pt_cache2: HashMap<(u64, u64, usize), usize> = HashMap::new();
    macro_rules! ext_pt {
        ($nf:expr, $range:expr, $kind:expr) => {{
            let key = (($nf as f64).to_bits(), ($range as f64).to_bits(), $kind as usize);
            match pt_cache2.get(&key) {
                Some(&b) => b,
                None => {
                    let nf2 = q0q2 * slots as f64 / (4.0 * $nf as f64 * $range as f64);
                    let b = pt_next;
                    if b + 1 > PTG {
                        return Err("pt pool".into());
                    }
                    let vals: Vec<Complex> = (0..slots).map(|_| if $kind == 1 { Complex::new(0.0, 1.0) } else { Complex::new(1.0, 0.0) }).collect();
                    let plain = enc.encode_slots(&vals, slots, 2, Payload::Complex, nf2)?;
                    let w: Vec<W> = plain.iter().flatten().map(|&i| i as W).collect();
                    RM!(b).buf.upload_rows(&ex.compute, 0, 0, &[0, 1, 2], &w)?;
                    forward(&ctx, &ex.compute, &mut RM!(b).buf, Span::Q { top: 2 }, Parts::C0)?;
                    pt_next += 1;
                    pt_cache2.insert(key, b);
                    b
                }
            }
        }};
    }
    // the input half alone: register $x (top 4, degree 1) to the split (coefficient k = slot value x q0 / 2^cf)
    macro_rules! stc {
        ($x:expr) => {{
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
            let mut call = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!($x)), &r_val, opts)?;
            call.stc_first_input(&mut cx, one_r!($x))?.ok_or("input below the StC-first entry")?;
        }};
    }
    macro_rules! sub_r { ($o:expr, $a:expr, $b:expr) => { a_ops.sub(&ctx, &mut ex, &sh, one_r!($o), &[R!($a)], &[R!($b)])? } }
    // $d = t^2 (3 - 2 t) of $s (two levels; temporaries TB, TC, T1)
    macro_rules! polish {
        ($d:expr, $s:expr) => {{
            sqr!(TB, $s);
            real!(TB);
            a_ops.add_scalar(&ctx, &mut ex, &sh, one_r!(TC), &[R!($s)], &[-1.0])?;
            mul!(T1, TB, TC);
            real!(T1);
            dbl!(T1, 1);
            sub_r!($d, TB, T1);
        }};
    }
    // class-sum polynomials 8 sum_{o in O_l} X^-o on the split's three primes (NTT form)
    for l in 0..3usize {
        let mut offs: Vec<usize> = Vec::new();
        match l {
            0 => offs.extend(0..1024),
            1 => {
                for b in 0..32 {
                    offs.extend((0..32).map(|r| r + 1024 * b));
                }
            }
            _ => offs.extend((0..1024).map(|b| 32 * b)),
        }
        let mut w: Vec<W> = vec![0; 3 * n];
        for (pi, chunk) in w.chunks_mut(n).enumerate() {
            let p = chain.q[pi];
            for &o in &offs {
                if o == 0 {
                    chunk[0] = 48;
                } else {
                    chunk[n - o] = (p - 48) as W;
                }
            }
        }
        RM!(PTG + l).buf.upload_rows(&ex.compute, 0, 0, &[0, 1, 2], &w)?;
        forward(&ctx, &ex.compute, &mut RM!(PTG + l).buf, Span::Q { top: 2 }, Parts::C0)?;
    }
    sync!();
    let bits15 = (slots as u32).trailing_zeros();
    let coef_of = |i: usize| ((i + slots - 1) % slots).reverse_bits() >> (usize::BITS - bits15);
    let mut mask_top: Option<usize> = None;
    let stage_e = !args.iter().any(|a| a == "--no-e");
    let mut pad_key: Option<(usize, u64)> = None;
    {
        // the split's metadata (what a finish starts from): one input half on a scratch register
        RM!(Y).meta = a_entry;
        let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
        let mut scall = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!(Y)), &r_val, opts)?;
        scall.stc_first_input(&mut cx, one_r!(Y))?.ok_or("input below the StC-first entry")?;
        split_meta = Some(R!(Y).meta);
        cx.ex.compute.sync()?;
    }
    
    ex.compute.sync()?;
    println!("[ni] argmax tables {:.2} s",a_t0.elapsed().as_secs_f64());
    let mut sel_base=[(std::ptr::null_mut::<c_void>(),0usize);2];
    let mut ni_in:Vec<u32>=Vec::new();
    let mut ni_out:Vec<u32>=Vec::new();
    let mut ni_hdrs:Vec<[u64;5]>=Vec::new();
    let mut ni_arg_ms:Vec<f64>=Vec::new();
    let mut num=0usize;
    let listener=std::os::unix::net::UnixListener::bind("server.sock")?;
    for link in listener.incoming(){
        let mut wire=link?;
        let mut cfg=[0u64;2];wire.read_exact(buf(&mut cfg))?;
        if cfg==[0,0]{break;}
        // non-interactive session: cfg[0] = mode<<32 | trials; mode=2/3 standard NI, mode=4 M3 batched-prefill handoff
        let ni_mode=(cfg[0]>>32)as u32;
        let ni=ni_mode!=0;
        let trials=(cfg[0]&0xffff_ffff)as usize;let samples=cfg[1]as usize;
        assert!(trials>0&&trials<=64&&(ni||(samples>0&&samples<=511)));
        let mut done_steps=0usize;
        if ni_mode==4{
            // === MILESTONE 3: TRUE ZERO-SHORTCUT JOINT 128-IN (BATCHED) + 32-OUT (NON-INTERACTIVE DECODE) ===
            assert!(!use_gs,"M3 handoff requires T1_GS=0 (high-fidelity 8-stage GV+FO+HN+HS)");
            assert!(num>=2&&!edges[1].is_null()&&!edges[2].is_null()&&!edges[3].is_null(),
                    "M3 handoff requires warmup trial first to capture all CUDA graphs (jobs[0..31], edges[1..3])");
            let mut m3_l0k_slift:Option<u64>=None;
            let mut m3_gvk_slift:Option<u64>=None;
            let mut m3_gvv_nf:Option<u64>=None;
            let mut rec_c0=vec![0u32;24*n];
            let mut rec_c1=vec![0u32;24*n];
            for trial in 0..trials{
                wire.write_all(&32u64.to_le_bytes())?;
                let mut h3=[0u64;3];wire.read_exact(buf(&mut h3))?;
                let (plen,gen,path_len)=(h3[0]as usize,h3[1]as usize,h3[2]as usize);
                assert!(plen==128&&gen>=1&&plen+gen-1<=511&&path_len>0&&path_len<4096);
                let mut pbuf=vec![0u8;path_len];wire.read_exact(&mut pbuf)?;
                let hpath=String::from_utf8(pbuf)?;
                println!("[m3] trial {trial}: injecting strictly-encrypted PF32HND1 bundle {hpath} (plen={plen}, gen={gen})");

                // 1. Homomorphic KV-cache injection (504 K-page lifts + 1,000 V-page direct/no-lift conversions, ZERO decrypts!)
                let t_inj=Instant::now();
                let mut hf=std::io::BufReader::new(std::fs::File::open(&hpath)?);
                let mut magic=[0u8;8];hf.read_exact(&mut magic)?;
                assert_eq!(&magic,b"PF32HND1","invalid handoff bundle magic");
                let mut hdr_u32=[0u32;2];hf.read_exact(buf(&mut hdr_u32))?;
                assert_eq!((hdr_u32[0]as usize,hdr_u32[1]as usize),(n,plen));
                let mut hdr_f64=[0f64;5];hf.read_exact(buf(&mut hdr_f64))?;
                let (s_lift_k,v2_nf,l0_kg,l0_vg_eff,ft_vgain_base)=(hdr_f64[0],hdr_f64[1],hdr_f64[2],hdr_f64[3],hdr_f64[4]);
                assert!((v2_nf/replay_scale-1.0).abs()<1e-3,
                        "V2 logit scale mismatch: bundle {v2_nf:.6e} vs captured replay_scale {replay_scale:.6e}");
                println!("[m3] bundle header: s_lift_k={s_lift_k} v2_nf={v2_nf:.6e} (replay={replay_scale:.6e}) l0_kg={l0_kg:.6} l0_vg_eff={l0_vg_eff:.6} ft_vgain_base={ft_vgain_base:.6e}");

                // Prepare static rescale/scaling plaintexts for K lifts (cached across trials!)
                if m3_l0k_slift!=Some(s_lift_k.to_bits()){
                    let nf_pt=ctx.scale.sf(14)?*(chain.q[15]as f64)*(chain.q[16]as f64)/ctx.scale.sf(28)?;
                    let plain=enc.encode_slots(&vec![Complex::new(s_lift_k*0.5,0.0);slots],slots,16,Payload::Complex,nf_pt)?;
                    let w:Vec<W>=plain.iter().flatten().map(|&u|u as W).collect();
                    m3_pt_l0k.buf.upload_rows(&ex.compute,0,0,&(0..=16).collect::<Vec<_>>(),&w)?;
                    forward(&ctx,&ex.compute,&mut m3_pt_l0k.buf,Span::Q{top:16},Parts::C0)?;
                    m3_l0k_slift=Some(s_lift_k.to_bits());
                }
                let pt_l0k_meta=PtMeta{level:lvl(16)?,deg:1,nf:ctx.scale.sf(14)?*(chain.q[15]as f64)*(chain.q[16]as f64)/ctx.scale.sf(28)?,tag:Default::default()};
                let pt_l0k=unsafe{Pt::from_raw(pt_l0k_meta,m3_pt_l0k.buf.r().base)};

                if m3_gvk_slift!=Some(s_lift_k.to_bits()){
                    let nf_pt=ft_ctx.scale.sf(23)?.powi(2)/ctx.scale.sf(28)?;
                    let plain=ft_enc.encode_slots(&vec![Complex::new(s_lift_k*0.5,0.0);slots],slots,23,Payload::Complex,nf_pt)?;
                    let w:Vec<W>=plain.iter().flatten().map(|&u|u as W).collect();
                    m3_ft_ptk.buf.upload_rows(&ex.compute,0,0,&(0..=23).collect::<Vec<_>>(),&w)?;
                    forward(&ft_ctx,&ex.compute,&mut m3_ft_ptk.buf,Span::Q{top:23},Parts::C0)?;
                    m3_gvk_slift=Some(s_lift_k.to_bits());
                }
                let pt_gvk_meta=PtMeta{level:ft_level(23)?,deg:1,nf:ft_ctx.scale.sf(23)?.powi(2)/ctx.scale.sf(28)?,tag:Default::default()};
                let pt_gvk=unsafe{Pt::from_raw(pt_gvk_meta,m3_ft_ptk.buf.r().base)};

                macro_rules! read_rec{($expect_limbs:expr)=>{{
                    let mut rh=[0u32;2];hf.read_exact(buf(&mut rh))?;
                    let (nl_r,top_r)=(rh[0]as usize,rh[1]as usize);
                    assert_eq!(nl_r,$expect_limbs,"unexpected record n_limbs {nl_r} vs {}",$expect_limbs);
                    assert_eq!(top_r+1,nl_r);
                    let mut nf_r=0f64;hf.read_exact(buf(std::slice::from_mut(&mut nf_r)))?;
                    hf.read_exact(buf(&mut rec_c0[..nl_r*n]))?;
                    hf.read_exact(buf(&mut rec_c1[..nl_r*n]))?;
                    nf_r
                }}}

                // Helper macro: homomorphically lift a 5-limb complex K page (top=4, nf=sf(4)) -> m3_kout at top=28, nf=sf(28)
                // Performs EXACTLY 2 swaps on a_spare.buf (1 for Re, 1 for Im), leaving a_spare.buf pointer 100% invariant for edges[3]!
                let a_spare_base0=a_spare.buf.r().base;
                macro_rules! m3_lift_complex_k{()=>{{
                    m3_kin.buf.buf.upload_at(&ex.compute,0,&rec_c0[..5*n])?;
                    m3_kin.buf.buf.upload_at(&ex.compute,lay.poly_words(),&rec_c1[..5*n])?;
                    m3_kin.meta=a_entry;m3_kin.buf.k=1;
                    conjugate(&ctx,&mut ex,kc,&sh,&cj,&m3_kin,&mut m3_kconj)?;
                    // Re2 = k_in + k_conj -> lift top=4 -> top=28 (swap #1 on a_spare!)
                    a_ops.add(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_klift),&[&m3_kin],&[&m3_kconj])?;
                    {
                        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut a_ops,work:&mut a_work};
                        let mut call=BtsCall::begin(StagedRef::StcFirst(&a_route),&cx,std::slice::from_ref(&m3_klift),&r_val,opts)?;
                        call.stc_first_input(&mut cx,std::slice::from_mut(&mut m3_klift))?.ok_or("m3 Re lift below entry")?;
                    }
                    {
                        let mut rt_ec=r_val;rt_ec.cf=Some(rt_ec.cf.expect("cf")+6);
                        let mut state=route.begin_meta(&ctx,&request,1,&rt_ec,true)?;
                        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
                        let tg=std::slice::from_mut(&mut m3_klift);
                        route.mod_raise(&mut cx,&mut state,tg)?;
                        let inp=tg[0].buf.r();
                        ordered_bank!(inp,51,0,a_spare.buf.w().base);
                        std::mem::swap(&mut tg[0].buf,&mut a_spare.buf);
                        tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&ptmeta)?.out;
                        cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                        for l in 1..state.n_cts{route.cts_stage(&mut cx,&state,tg,l)?;if l==1{tg[0].meta.deg=1;}}
                        let ct=&mut tg[0];let k=ct.k();
                        er_lift!(even,0,zout,ct,cx,k);
                        ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,zout.top as u32)?,deg:zout.nl as u8,nf:zout.nf,..ct.meta.clone()};
                        route.stc_first_output(&mut cx,&state,tg)?;
                        cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                        assert_eq!(tg[0].top(ctx.shape)?,28);
                    }
                    // Copy lifted Re2 (29 limbs per part) into m3_kre (no pointer swap!)
                    for part in 0..2{m3_kre.buf.buf.copy_from_at(&ex.compute,part*lay.poly_words(),&m3_klift.buf.buf,part*lay.poly_words(),29*n)?;}
                    m3_kre.meta=m3_klift.meta;m3_kre.buf.k=1;
                    // Im2 = i * (k_conj - k_in) -> lift top=4 -> top=28 (swap #2 on a_spare -> restores original a_spare pointer!)
                    a_ops.sub(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_kout),&[&m3_kconj],&[&m3_kin])?;
                    a_ops.mult_i(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_klift),&[&m3_kout])?;
                    {
                        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut a_ops,work:&mut a_work};
                        let mut call=BtsCall::begin(StagedRef::StcFirst(&a_route),&cx,std::slice::from_ref(&m3_klift),&r_val,opts)?;
                        call.stc_first_input(&mut cx,std::slice::from_mut(&mut m3_klift))?.ok_or("m3 Im lift below entry")?;
                    }
                    {
                        let mut rt_ec=r_val;rt_ec.cf=Some(rt_ec.cf.expect("cf")+6);
                        let mut state=route.begin_meta(&ctx,&request,1,&rt_ec,true)?;
                        let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
                        let tg=std::slice::from_mut(&mut m3_klift);
                        route.mod_raise(&mut cx,&mut state,tg)?;
                        let inp=tg[0].buf.r();
                        ordered_bank!(inp,51,0,a_spare.buf.w().base);
                        std::mem::swap(&mut tg[0].buf,&mut a_spare.buf);
                        tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&ptmeta)?.out;
                        cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                        for l in 1..state.n_cts{route.cts_stage(&mut cx,&state,tg,l)?;if l==1{tg[0].meta.deg=1;}}
                        let ct=&mut tg[0];let k=ct.k();
                        er_lift!(even,0,zout,ct,cx,k);
                        ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,zout.top as u32)?,deg:zout.nl as u8,nf:zout.nf,..ct.meta.clone()};
                        route.stc_first_output(&mut cx,&state,tg)?;
                        cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                        assert_eq!(tg[0].top(ctx.shape)?,28);
                    }
                    assert_eq!(a_spare.buf.r().base,a_spare_base0,"a_spare pointer invariant violated!");
                    // Recombine Z_up = Re2 + i * Im2 at top=28, nf=sf(28)
                    a_ops.mult_i_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_klift))?;
                    a_ops.add(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_kout),&[&m3_kre],&[&m3_klift])?;
                }}}

                // Section 1: Encrypted tok#128 logits V2[0..2] -> giant & twin_giant (top=2, nf=replay_scale)
                for p in 0..2usize{
                    let nf_r=read_rec!(3);
                    assert!((nf_r/replay_scale-1.0).abs()<1e-3);
                    let g=if p==0{&mut giant}else{&mut twin_giant};
                    g.buf.buf.upload_at(&ex.compute,0,&rec_c0[..3*n])?;
                    g.buf.buf.upload_at(&ex.compute,lay.poly_words(),&rec_c1[..3*n])?;
                }

                // Section 2: L00 (ix=31) 8 K pages -> lift to top=28 -> rescale to top=14 -> caches[31][0..8]
                for k in 0..8usize{
                    let nf_r=read_rec!(5);
                    assert!((nf_r/ctx.scale.sf(4)?-1.0).abs()<1e-6,"L00 K nf mismatch");
                    m3_lift_complex_k!();
                    m3_kout.meta.level=lvl(16)?;
                    a_ops.mult_pt(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_kin),&[&m3_kout],&[pt_l0k])?;
                    a_ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut m3_kin))?;
                    assert_eq!(m3_kin.top(ctx.shape)?,14);
                    assert!((m3_kin.meta.nf/ctx.scale.sf(14)?-1.0).abs()<1e-6);
                    let active=15*n;
                    let dst=&mut caches[31][k];
                    assert_eq!(dst.buf.r().base as usize,addresses[31][k]);
                    for part in 0..2{dst.buf.buf.copy_from_at(&ex.compute,part*active,&m3_kin.buf.buf,part*lay.poly_words(),active)?;}
                    dst.meta=cold[31][k].meta;dst.buf.k=1;
                }

                // Section 3: L00 (ix=31) 8 V pages -> direct top=5 upload (0 lifts!) -> caches[31][8..16]
                for k in 0..8usize{
                    let nf_r=read_rec!(6);
                    assert!((nf_r/ctx.scale.sf(5)?-1.0).abs()<1e-6,"L00 V nf mismatch");
                    let dst=&mut caches[31][8+k];
                    assert_eq!(dst.buf.r().base as usize,addresses[31][8+k]);
                    dst.buf.buf.upload_at(&ex.compute,0,&rec_c0[..6*n])?;
                    dst.buf.buf.upload_at(&ex.compute,6*n,&rec_c1[..6*n])?;
                    dst.meta=cold[31][8+k].meta;dst.buf.k=1;
                }

                // Section 4: L01..L31 (ix=0..31) 16 K pages (lifted to top=23, deg=2) + 32 V pages (0 lifts, top=6, deg=2)
                for ix in 0..31usize{
                    for k in 0..16usize{
                        let nf_r=read_rec!(5);
                        assert!((nf_r/ctx.scale.sf(4)?-1.0).abs()<1e-6,"GV K nf mismatch ix={ix} k={k}");
                        m3_lift_complex_k!();
                        for part in 0..2{m3_ft_in.buf.buf.copy_from_at(&ex.compute,part*lay.poly_words(),&m3_kout.buf.buf,part*lay.poly_words(),24*n)?;}
                        m3_ft_in.meta=CtMeta::new(ft_level(23)?,1).with_nf(ctx.scale.sf(28)?);
                        m3_ft_in.meta.slots=slots as u32;m3_ft_in.buf.k=1;
                        ft_ops.mult_pt(&ft_ctx,&mut ex,&ft_sh,std::slice::from_mut(&mut m3_ft_out),&[&m3_ft_in],&[pt_gvk])?;
                        assert_eq!((m3_ft_out.top(ft_ctx.shape)?,m3_ft_out.meta.deg),(23,2));
                        assert!((m3_ft_out.meta.nf/ft_ctx.scale.sf(23)?.powi(2)-1.0).abs()<1e-6);
                        let active=24*n;
                        let dst=&mut caches[ix][k];
                        assert_eq!(dst.buf.r().base as usize,addresses[ix][k]);
                        for part in 0..2{dst.buf.buf.copy_from_at(&ex.compute,part*active,&m3_ft_out.buf.buf,part*lay.poly_words(),active)?;}
                        dst.meta=cold[ix][k].meta;dst.buf.k=1;
                    }
                    for k in 0..32usize{
                        let nf_r=read_rec!(7);
                        let active=7*n;
                        let dst=&mut caches[ix][16+k];
                        assert_eq!(dst.buf.r().base as usize,addresses[ix][16+k]);
                        if nf_r>1e20{
                            // Already deg=2 @ top=6, nf=ft_sf6^2 with hn_ratio baked in (u=1 V pages): direct zero-compute upload!
                            assert!((nf_r/ft_ctx.scale.sf(6)?.powi(2)-1.0).abs()<1e-6,"pre-scaled GV V nf mismatch ix={ix} k={k}");
                            dst.buf.buf.upload_at(&ex.compute,0,&rec_c0[..7*n])?;
                            dst.buf.buf.upload_at(&ex.compute,active,&rec_c1[..7*n])?;
                            dst.meta=cold[ix][16+k].meta;dst.buf.k=1;
                        }else{
                            if m3_gvv_nf!=Some(nf_r.to_bits()){
                                let nf_pt=ft_ctx.scale.sf(6)?.powi(2)/nf_r;
                                let plain=ft_enc.encode_slots(&vec![Complex::new(hn_ratio,0.0);slots],slots,6,Payload::Complex,nf_pt)?;
                                let w:Vec<W>=plain.iter().flatten().map(|&u|u as W).collect();
                                m3_ft_ptv.buf.upload_rows(&ex.compute,0,0,&(0..=6).collect::<Vec<_>>(),&w)?;
                                forward(&ft_ctx,&ex.compute,&mut m3_ft_ptv.buf,Span::Q{top:6},Parts::C0)?;
                                m3_gvv_nf=Some(nf_r.to_bits());
                            }
                            let pt_gvv_meta=PtMeta{level:ft_level(6)?,deg:1,nf:ft_ctx.scale.sf(6)?.powi(2)/nf_r,tag:Default::default()};
                            let pt_gvv=unsafe{Pt::from_raw(pt_gvv_meta,m3_ft_ptv.buf.r().base)};
                            m3_ft_in.buf.buf.upload_at(&ex.compute,0,&rec_c0[..7*n])?;
                            m3_ft_in.buf.buf.upload_at(&ex.compute,lay.poly_words(),&rec_c1[..7*n])?;
                            m3_ft_in.meta=CtMeta::new(ft_level(6)?,1).with_nf(nf_r);
                            m3_ft_in.meta.slots=slots as u32;m3_ft_in.buf.k=1;
                            ft_ops.mult_pt(&ft_ctx,&mut ex,&ft_sh,std::slice::from_mut(&mut m3_ft_out),&[&m3_ft_in],&[pt_gvv])?;
                            assert_eq!((m3_ft_out.top(ft_ctx.shape)?,m3_ft_out.meta.deg),(6,2));
                            assert!((m3_ft_out.meta.nf/ft_ctx.scale.sf(6)?.powi(2)-1.0).abs()<1e-6);
                            for part in 0..2{dst.buf.buf.copy_from_at(&ex.compute,part*active,&m3_ft_out.buf.buf,part*lay.poly_words(),active)?;}
                            dst.meta=cold[ix][16+k].meta;dst.buf.k=1;
                        }
                    }
                }
                ex.compute.sync()?;
                let inject_ms=t_inj.elapsed().as_secs_f64()*1e3;
                println!("[m3] trial {trial}: injected ALL 32 layers (504 K lifts + 1000 V direct + V2 logits) in {:.2} s (ZERO decrypts!)",inject_ms/1e3);

                ni_out.clear();ni_hdrs.clear();ni_arg_ms.clear();
                let trial_t=Instant::now();

                // Step 0: Run HY1 encrypted argmax CUDA graph edges[3] on batched prefill's encrypted tok#128 logits!
                {
                    let cpu=Instant::now();
                    wall.record(&ex.compute)?;
                    arg_ev0.record(&ex.compute)?;
                    edge_play!(3);
                    arg_ev1.record(&ex.compute)?;
                    let cbits=ts.download_lwe(&ex.compute,17)?;
                    ni_out.extend(cbits);
                    done.record(&ex.compute)?;
                    unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}
                    done.sync()?;
                    let gpu_ms=wall.elapsed_ms(&done)? as f64;
                    let server_ms=cpu.elapsed().as_secs_f64()*1e3;
                    ni_arg_ms.push(arg_ev0.elapsed_ms(&arg_ev1)? as f64);
                    ni_arg_total+=1;
                    ni_hdrs.push([replay_scale.to_bits(),gpu_ms.to_bits(),(room[1]-room[0])as u64,2u64,server_ms.to_bits()]);
                    println!("[m3] trial {trial} gen 1/{gen} (tok#{plen} batched-prefill logits -> edges[3] argmax): gpu {gpu_ms:.2} ms wall {server_ms:.2} ms");
                }

                // Steps 1..gen: Autonomous non-interactive decode steps length = (plen+1)..=(plen+gen-1) (129..=159 for 128+32!)
                for length in (plen+1)..=(plen+gen-1){
                    let cpu=Instant::now();
                    wall.record(&ex.compute)?;
                    for pg in 0..2usize{
                        let src=a_regs[V2+pg].buf.r();
                        for part in 0..2usize{
                            unsafe{assert_eq!(cudaMemcpyAsync(sel_base[pg].0.cast::<u32>().add(part*sel_base[pg].1).cast(),
                                src.base.cast::<u32>().add(part*src.part_stride as usize).cast(),5*n*4,3,stream),0);}
                        }
                    }
                    edge_play!(2);
                    unsafe{assert_eq!(em_pos(ek,stream,length as u32),0);}
                    unsafe{assert_eq!(ft_pos(ft_handle,stream,length as u32,ft_min),0);}
                    position_updates+=1;
                    for ix in [31usize].into_iter().chain(0..31){
                        unsafe{if ix==31{assert_eq!(em_row(ek,stream,ix as u32),0);}else{assert_eq!(ft_row(ft_handle,stream,length as u32,ix as u32),0);}}
                        row_updates+=1;
                        assert!(!jobs[ix].is_null());
                        unsafe{assert_eq!(cudaGraphLaunch(jobs[ix],stream),0);}
                        launches+=1;
                    }
                    edge_play!(1);
                    arg_ev0.record(&ex.compute)?;
                    edge_play!(3);
                    arg_ev1.record(&ex.compute)?;
                    let cbits=ts.download_lwe(&ex.compute,17)?;
                    ni_out.extend(cbits);
                    done.record(&ex.compute)?;
                    unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}
                    done.sync()?;
                    let gpu_ms=wall.elapsed_ms(&done)? as f64;
                    let server_ms=cpu.elapsed().as_secs_f64()*1e3;
                    ni_arg_ms.push(arg_ev0.elapsed_ms(&arg_ev1)? as f64);
                    ni_arg_total+=1;
                    done_steps+=1;
                    num+=1;
                    assert_eq!(row_updates,32*num);assert_eq!(position_updates,num);
                    ni_hdrs.push([replay_scale.to_bits(),gpu_ms.to_bits(),(room[1]-room[0])as u64,2u64,server_ms.to_bits()]);
                    let g_idx=length-plen+1;
                    if g_idx<=4||g_idx%8==0||g_idx==gen{
                        println!("[m3] trial {trial} gen {g_idx:2}/{gen} len={length}: gpu {gpu_ms:.2} ms wall {server_ms:.2} ms (argmax {:.1} ms) vram {:.2} GB",
                                 ni_arg_ms.last().unwrap(),(room[1]-room[0])as f64/1e9);
                    }
                }
                println!("[m3] trial {trial}: {gen} autonomous tokens in {:.3} s (inject {:.2} s + decode {:.3} s), compact down {} B (0 client rounds!)",
                         trial_t.elapsed().as_secs_f64()+inject_ms/1e3,inject_ms/1e3,trial_t.elapsed().as_secs_f64(),16+ni_hdrs.len()*40+ni_out.len()*4);
                wire.write_all(&inject_ms.to_bits().to_le_bytes())?;
                wire.write_all(&(ni_hdrs.len()as u64).to_le_bytes())?;
                wire.write_all(bytes(&ni_hdrs[..]))?;
                wire.write_all(bytes(&ni_out[..]))?;
            }
            wire.write_all(&(done_steps as u64).to_le_bytes())?;
            continue;
        }
        for trial in 0..trials{
            let reset=Instant::now();
            for (live,orig)in caches.iter_mut().flatten().zip(cold.iter().flatten()){
                live.meta=orig.meta;live.buf.k=1;
                live.buf.buf.copy_from(&ex.compute,&orig.buf.buf,orig.buf.buf.len())?;
            }
            ex.compute.sync()?;
            println!("reset {trial} {} ms",reset.elapsed().as_secs_f64()*1e3);
            wire.write_all(&32u64.to_le_bytes())?;
            let (plen,gen)=if ni{let mut h=[0u64;2];wire.read_exact(buf(&mut h))?;(h[0]as usize,h[1]as usize)}else{(usize::MAX,0)};
            let samples=if ni{assert!(plen>=1&&gen>=1&&plen+gen-1<=511);plen+gen-1}else{samples};
            if ni{
                ni_in.clear();ni_in.resize(plen*(80+10*n),0);wire.read_exact(buf(&mut ni_in[..]))?;
                ni_out.clear();ni_hdrs.clear();ni_arg_ms.clear();
                println!("[ni] trial {trial}: prompt {plen} tokens ({} B up), {gen} autonomous tokens",ni_in.len()*4+16);
            }
            let trial_t=Instant::now();
            for length in 2..=samples+1{
                let j=length-2;
                let creating=num==1;
                let replaying=num>=2;
                let server_made=ni&&j>=plen;   // this step's input token is the server's own encrypted selector
                let a_run=ni&&j+1>=plen;       // this step's logits go through the encrypted argmax
                done_steps+=1;
                {
                    use rayon::prelude::*;
                    let ni_o=j.min(plen.saturating_sub(1)).wrapping_mul(80+10*n);
                    if ni{if !server_made{frame.copy_from_slice(&ni_in[ni_o..ni_o+80]);}}else{wire.read_exact(buf(frame))?;}
                    let start=Instant::now();
                    let (body,rows)=query.split_at_mut(10*n);
                    if ni{if !server_made{body.copy_from_slice(&ni_in[ni_o+80..ni_o+80+10*n]);}}else{wire.read_exact(buf(body))?;}
                    let body_ns=start.elapsed().as_nanos();
                    if num==0{
                        rows.par_chunks_mut(n).enumerate().for_each(|(r,out)|{
                            pc_core::keys::Prng::from_seed(frame[8*r..8*r+8].try_into().unwrap(),0).fill_below(seed_moduli[r%5],out);
                        });
                    }
                    println!("t1 public_ns {num} {length} {body_ns} {}",start.elapsed().as_nanos());
                }
                let cpu=Instant::now();
                wall.record(&ex.compute)?;
                if replaying {
                    if server_made{
                        // the encrypted selector pages of the server's own argmax (device to device, both parts)
                        for pg in 0..2usize{
                            let src=a_regs[V2+pg].buf.r();
                            for part in 0..2usize{
                                unsafe{assert_eq!(cudaMemcpyAsync(sel_base[pg].0.cast::<u32>().add(part*sel_base[pg].1).cast(),
                                    src.base.cast::<u32>().add(part*src.part_stride as usize).cast(),5*n*4,3,stream),0);}
                            }
                        }
                    }else{edge_play!(0);}
                    edge_play!(2);
                }else{
                    if server_made{return Err("a generated token before the graphs exist: the first two steps of the process must be prompt steps".into());}
                    edge_begin!(creating);
                    if twins==2&&num==0{
                        select!();
                        for j in 0..2{twins_save!(&lookup[j],j);}
                    }
                    {
                        let (a,b)=(lane.buf.w(),twin_lane.buf.w());
                        sel_base=[(a.base as *mut c_void,a.part_stride as usize),(b.base as *mut c_void,b.part_stride as usize)];
                    }
                    twins_select_ingest!(num);
                    edge_end!(creating,0);
                    edge_begin!(creating);
                    twins_select_rotate!();
                    twins_giants!(ar,4,true);
                    if twins==2&&num==0{twins_compare!("embedding",&lookup[0],&lookup[1]);}
                    edge_end!(creating,2);
                }
                unsafe{assert_eq!(em_pos(ek,stream,length as u32),0);}
                unsafe{assert_eq!(ft_pos(ft_handle,stream,length as u32,ft_min),0);}
                position_updates+=1;
                for ix in [31usize].into_iter().chain(0..31){
                let pos=ix*511+j;let layer=&(ix as i32);
                unsafe{if ix==31{assert_eq!(em_row(ek,stream,ix as u32),0);}else{assert_eq!(ft_row(ft_handle,stream,length as u32,ix as u32),0);}}
                row_updates+=1;
                if replaying {
                    assert!(!jobs[ix].is_null());
                    unsafe{assert_eq!(cudaGraphLaunch(jobs[ix],stream),0);}
                    launches+=1;
                    continue;
                }

                let (gu,qkv,retag0,amp)=&matrix[ix.min(30)];
                let retag=if ix==31{2}else{*retag0};
                let hot=&mut caches[ix];let pt=&masks[0];let mode=0usize;
                unsafe{
                    assert_eq!(cv_layer(bridge,stream,*layer),0);
                    assert_eq!(dw_load(projection,*layer+1,ix as i32,*amp,32,stream),0);
                }

                if creating{
                    ex.compute.sync()?;
                    unsafe{assert_eq!(cudaStreamBeginCapture(stream,0),0);}
                }
                    let capture=profile&&rep==1;

                if ix==31{
                    y.meta=actual;y.buf.k=1;
                    let dest=y.buf.w();
                    unsafe{assert_eq!(front_run(bridge,stream,lookup[0].buf.r().base,lookup[1].buf.r().base,dest.part_stride,dest.base),0);}
                }else{
                    let x=regs[0].as_mut().unwrap();x.meta=actual;x.buf.k=1;
                    ec_phase!("gu");if events_on{events[0].record(&ex.compute)?;}
                    let view=x.buf.w();
                    unsafe{assert_eq!(cv_run(bridge,stream,std::ptr::null(),view.part_stride,view.base),0);}
                    if events_on{events[1].record(&ex.compute)?;}

                    ec_phase!("mboot");
                    gm_lift!(&mut *x,gm_check&&num==0);
                    if rep==0&&taps{sample!(&*x,"first",marks);}
                    if events_on{events[2].record(&ex.compute)?;}
                    ec_phase!("mlp");
                    assert!(ix<31);
                    assert_eq!(x.top(ctx.shape)?,18);
                    if fold_ops{ops.t1_double(&ctx,&mut ex,&sh,x,None,6)?;}else{for _ in 0..6{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,x,false)?);}}
                    let check_gm=mlanes==2&&num==0;
                    if check_gm{
                        let (low,high)=regs.split_at_mut(18);
                        let z=high[0].as_mut().unwrap();
                        let x=low[0].as_ref().unwrap();
                        z.meta=x.meta;z.buf.k=1;
                        for part in 0..2{
                            z.buf.buf.copy_from_at(&ex.compute,part*64*n,&x.buf.buf,part*64*n,19*n)?;
                        }
                    }
                    let mut mprogram=gu.to_vec();
                    assert_eq!(mprogram.len(),mshape.len());
                    for (op,(name,top,from,to,newfrom,newto))in mprogram.iter_mut().zip(mshape){
                        assert_eq!((op.name.as_str(),op.top,op.read.as_slice(),op.write),(name,top,from,to));
                        op.read.copy_from_slice(newfrom);
                        op.write=newto;
                    }
                    assert!(fold_ops&&fold_pair&&fold_square&&rr_on);
                    let hidx=mparallel!(&mprogram,usize::MAX,gj_masks[ix],fold_ops,fold_pair,fold_square);
                    assert_eq!(hidx,2);
                    if check_gm{
                        regs.swap(2,17);regs.swap(0,18);
                        let reference=polynomial!(gu,usize::MAX,gj_masks[ix],fold_ops,fold_pair,fold_square);
                        assert_eq!(reference,2);
                        let a=regs[2].as_ref().unwrap();
                        let b=regs[17].as_ref().unwrap();
                        assert_eq!((a.top(ctx.shape)?,a.meta.nf,a.meta.deg),(4,b.meta.nf,b.meta.deg));
                        assert_eq!(b.top(ctx.shape)?,4);
                        unsafe{assert_eq!(t1_verify_cache_pages(a.buf.r().base,b.buf.r().base,5,1,stream),0);}
                        println!("mlanes verify layer {ix} words {}",10*n);
                        regs.swap(0,18);regs.swap(2,17);
                    }
                    let h=regs[hidx].as_ref().unwrap();
                    assert_eq!(h.top(ctx.shape)?,4);
                    if rep==0&&taps{sample!(h,"h",marks);}
                    if events_on{events[3].record(&ex.compute)?;}
                    ec_phase!("dq");
                    let source=h.buf.r();
                    y.meta=actual;y.buf.k=1;let view=y.buf.w();
                    assert_eq!(view.part_stride,source.part_stride);
                    unsafe{assert_eq!(cv_run(bridge,stream,source.base,view.part_stride,view.base),0);}
                    if events_on{events[4].record(&ex.compute)?;}
                    ec_phase!("qboot");

                }
                    let shifted=use_gs&&(4..31).contains(&ix);
                    if shifted{
                        gs_lift!(&mut y,gs_check&&num==0);
                        let (ku,kw)=gs_factors[ix];
                        let (pair,tail)=ft_scratch[1..].split_at_mut(2);
                        let second=&mut tail[0];
                        rotate(&ctx,&mut ex,kc,&sh,&rot[&16384],&y,16384,second)?;
                        let splitting=gs_check&&num==0;
                        unsafe{assert_eq!(gs_split(stream,y.buf.r().part_stride,y.buf.r().base,second.buf.r().base,
                            pair[0].buf.w().base,pair[1].buf.w().base,ku,kw,i32::from(splitting)),0);}
                        for ct in pair{
                            ct.meta=y.meta;
                            ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(ct))?;
                            assert_eq!(ct.top(ctx.shape)?,26);
                            assert!((ct.meta.nf/ctx.scale.sf(26)?-1.).abs()<1.0e-7);
                        }
                        if splitting{println!("gs verify layer {} words {}",ix,4*29*n);}
                    }else{
                    ec_lift!(&mut y,ix!=31);
                    if ix!=31{
                        let (ku,kw)=share_factors[ix];
                        let (pair,tail)=ft_scratch[1..].split_at_mut(2);
                        let second=&mut tail[0];
                        rotate(&ctx,&mut ex,kc,&sh,&rot[&16384],&y,16384,second)?;
                        let splitting=share_mode=="2"&&num==0;
                        unsafe{assert_eq!(t1_split(stream,y.buf.r().part_stride,y.buf.r().base,second.buf.r().base,
                            pair[0].buf.w().base,pair[1].buf.w().base,ku,kw,i32::from(splitting)),0);}
                        for ct in pair{
                            ct.meta=y.meta;
                            ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(ct))?;
                            assert_eq!(ct.top(ctx.shape)?,28);
                            assert!((ct.meta.nf/ctx.scale.sf(28)?-1.).abs()<1.0e-7);
                        }
                        if splitting{println!("share verify layer {} words {}",ix,4*31*n);}
                    }
                    }
                    if rep==0&&taps{sample!(&y,"second",marks);}
                    if events_on{events[5].record(&ex.compute)?;}
            if ix!=31{
            assert!(rr_on&&use_sum&&use_hoist&&high_mode&&shift_mode==2);
            let live=hot;
            let hot=&mut ft_local;
            let head=&mut ft_head;
            let scratch=&mut ft_tmp;
            let work=&mut ft_work;
            let tables=&ctx.scale;
            assert_eq!(y.top(ctx.shape)?,if shifted{28}else{30});
            let ctx=&ft_ctx;
            let ops=&mut ft_ops;
            let sh=&ft_sh;
            let kc=KsCfg{plans:&ft_plans,source:KskSource::Regen};
            let pt=if shifted{&late_pt}else{&ft_pt};
            let plain_masks=if shifted{&late_masks}else{&ft_masks};
            let prog=if shifted{&late_prog}else{&ft_prog};
            let fx_terms=if shifted{&late_fx_terms}else{&fx_terms};
            let fx_pt=if shifted{&late_fx_pt}else{&fx_pt};
            let fx_bias=if shifted{&late_fx_bias}else{&fx_bias};
            let ft_co=if shifted{&late_co}else{&ft_co};
            let code=&ft_programs[ix];
            let depth=if shifted{7usize}else{8};
            let middle=depth+7;let bound=5usize;
            let entry=if shifted{26usize}else{28};
            let key_top=if shifted{22usize}else{23};
            {
                let bank_list=if shifted&&ix==4{&late_full}else if shifted{&late_tail}else if ix==0{&bank_full}else{&bank_tail};
                let ft_ranges=if shifted{&late_ranges}else{&ft_ranges};
                let bank_test=num==0&&((bank_mode==2&&ix==0)||(gs_check&&ix==4));
                // The reference touches public masks only. Copy all C0 limbs to
                // existing scratch for the check, restoring them before replay.
                let mut expected=Vec::new();
                if bank_test{
                    for i in (0..32).filter(|&i|i<=24||i>=29){
                        let count=(1+ft_ranges[i])*n;
                        pages_tmp.buf.copy_from_at(&ex.compute,128*i*n,&ft_bank[i].buf.buf,0,count)?;
                        forward(ctx,&ex.compute,&mut ft_bank[i].buf,Span::Q{top:ft_ranges[i]},Parts::C0)?;
                        expected.push(ft_bank[i].buf.buf.download_range(&ex.compute,0,count)?);
                        ft_bank[i].buf.buf.copy_from_at(&ex.compute,0,&pages_tmp.buf,128*i*n,count)?;
                    }
                }
                // The contiguous 32-register range has the same length and
                // layout as pages_tmp. No pointers survive a graph teardown.
                assert_eq!(ft_bank[0].buf.r().base as usize,base0);
                let mut packet=pc_gpu::ntt::forward_args(ctx,&mut pages_tmp.buf,&bank_list,bank_list.len(),None)?;
                packet.base=ft_bank[0].buf.w().base;
                pc_cuda::launch_result("t1_bank",unsafe{(ctx.table.ntt_fwd)(&packet,ex.compute.raw())})?;
                if bank_test{
                    for (ordinal,v) in expected.iter().enumerate(){
                        let i=if ordinal>=25{ordinal+4}else{ordinal};
                        let got=ft_bank[i].buf.buf.download_range(&ex.compute,0,v.len())?;
                        assert!(got==*v,"bank mismatch at {i}");
                    }
                    println!("bank verify rows {} words {}",bank_list.len(),bank_list.len()*n);
                }
            }
            let [mut q,mut a,mut b,mut r,mut t0x,mut d,mut e,mut f,mut tmp,mut initial,mut aux,mut next_d,mut next_v,mut copy,mut v,mut x]:[_;16]=ft_scratch.try_into().ok().unwrap();
            a.meta.level=ft_level(entry)?;b.meta.level=ft_level(entry)?;
    macro_rules! hoist_ft{($g:expr,$source:expr,$steps:expr,$out:expr)=>{{
        let mut v=($out).iter_mut().collect::<Vec<_>>();
        pc_gpu::rotate::rotate_hoisted(&ctx,&mut ex,kc,&sh,$g,$source,$steps,&mut v)?;
    }}}
    macro_rules! tensor_ft{($out:expr,$pairs:expr)=>{{
        let lhs=$pairs.iter().map(|p|p.0).collect::<Vec<_>>();
        let rhs=$pairs.iter().map(|p|p.1).collect::<Vec<_>>();
        ops.mult_sum_ab(&ctx,&mut ex,kc,&sh,&rk,$out,&lhs,&rhs)?;
    }}}
    macro_rules! sum_ft{($z:expr,$g:expr,$steps:expr)=>{{
        pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,$g,$z,$steps)?;
    }}}
    macro_rules! end_ft{($z:expr,$g:expr,$steps:expr)=>{{
        let rr=ops.rr.as_ref().unwrap();
        if rr.serves(($z).top(ctx.shape)?,1){
            pc_gpu::rotate::t1_reduce_rescale(&ctx,&mut ex,kc,&sh,rr,$g,$z,$steps)?;
        }else{sum_ft!($z,$g,$steps);settle!($z);}
    }}}
    macro_rules! settle{($a:expr)=>{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut($a))?}}
    macro_rules! twice{($a:expr)=>{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,$a,false)?)}}
    macro_rules! norm_parallel{($code:expr,$retag:expr,$mask:expr)=>{{
        let mut last_reg=0;
        for (index,op) in $code.iter().enumerate(){
            let early=$code.len()==19;
            if index==0{
                ex.join_aux()?;
                vready[0].record(&ex.compute)?;
                vex.compute.wait(&vready[0])?;
            }
            if index==1{ex.join_aux()?;vready[1].record(&ex.compute)?;}
            if early && index==4{ex.join_aux()?;vready[2].record(&ex.compute)?;}
            if index==if early{7}else{10}{vex.compute.wait(&vready[1])?;}
            if early && index==13{vex.compute.wait(&vready[2])?;}
            if index==if early{17}else{11}{
                vex.join_aux()?;
                vdone.record(&vex.compute)?;
                ex.compute.wait(&vdone)?;
            }
            let (side_ex,side_ops)=if index>=6 && index<if early{14}else{11}{
                (&mut vex,&mut vops)
            }else{(&mut ex,&mut *ops)};
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "plus"=>side_ops.add_scalar(&ctx,side_ex,&sh,out,&[a],&[op.offset])?,
                        "add"=>side_ops.add(&ctx,side_ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>side_ops.sub(&ctx,side_ex,&sh,out,&[a],&[src(1)])?,
                        "ws"=>{
                            let inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            side_ops.eval_linear_wsum(&ctx,side_ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq"=>side_ops.mult_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,Some(a),None,true)?,
                        "mul"=>side_ops.mult_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "pair"=>side_ops.t1_pair_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{side_ops.rescale(&ctx,side_ex,&sh,std::slice::from_mut(&mut ct))?;}
                    
                    if op.offset!=0.&&op.name!="plus"{side_ops.add_scalar_inplace(&ctx,side_ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}
    macro_rules! polynomial{($code:expr,$retag:expr,$mask:expr)=>{{
        let mut last_reg=0;
        for (index,op) in $code.iter().enumerate(){
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "plus"=>ops.add_scalar(&ctx,&mut ex,&sh,out,&[a],&[op.offset])?,
                        "add"=>ops.add(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>ops.sub(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "ws"=>{
                            let inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            ops.eval_linear_wsum(&ctx,&mut ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq"=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),None,true)?,
                        "mul"=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "pair"=>ops.t1_pair_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct))?;}
                    
                    if op.offset!=0.&&op.name!="plus"{ops.add_scalar_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}

    macro_rules! fx_parallel{($code:expr,$retag:expr,$mask:expr)=>{{
        let mut last_reg=0;
        for (index,op) in $code.iter().enumerate(){
            if index==7{
                ex.join_aux()?;
                vready[0].record(&ex.compute)?;
                vex.compute.wait(&vready[0])?;
            }
            if index==30{
                vex.join_aux()?;
                vdone.record(&vex.compute)?;
                ex.compute.wait(&vdone)?;
            }
            let (side_ex,side_ops)=if (19..30).contains(&index){
                (&mut vex,&mut vops)
            }else{(&mut ex,&mut *ops)};
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "plus"=>side_ops.add_scalar(&ctx,side_ex,&sh,out,&[a],&[op.offset])?,
                        "add"=>side_ops.add(&ctx,side_ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>side_ops.sub(&ctx,side_ex,&sh,out,&[a],&[src(1)])?,
                        "ws"=>{
                            let mut inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            for &k in &fx_terms[index]{inputs.push(&fx_imag[k]);}
                            side_ops.eval_linear_wsum(&ctx,side_ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq"=>side_ops.mult_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,Some(a),None,true)?,
                        "mul"=>side_ops.mult_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "pair"=>side_ops.t1_pair_rescale(&ctx,side_ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{side_ops.rescale(&ctx,side_ex,&sh,std::slice::from_mut(&mut ct))?;}
                    
                    if let Some(k)=fx_bias[index]{
                        side_ops.add_pt_inplace(&ctx,side_ex,&sh,std::slice::from_mut(&mut ct),&[fx_pt[k]])?;
                    }else if op.offset!=0.&&op.name!="plus"{side_ops.add_scalar_inplace(&ctx,side_ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            
            if let Some(k)=fx_basis.iter().position(|&j|j==index+1){
                side_ops.mult_i(&ctx,side_ex,&sh,std::slice::from_mut(&mut fx_imag[k]),&[&ct])?;
                assert_eq!(fx_imag[k].meta.nf,ct.meta.nf);
            }
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}

    macro_rules! one{($x:expr)=>{std::slice::from_mut($x)}}
    macro_rules! fx_program{($code:expr,$retag:expr,$mask:expr)=>{{
        let mut last_reg=0;
        for (index,op) in $code.iter().enumerate(){
                                let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    match op.name.as_str(){
                        "plus"=>ops.add_scalar(&ctx,&mut ex,&sh,out,&[a],&[op.offset])?,
                        "add"=>ops.add(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>ops.sub(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "ws"=>{
                            let mut inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            for &k in &fx_terms[index]{inputs.push(&fx_imag[k]);}
                            ops.eval_linear_wsum(&ctx,&mut ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq"=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),None,true)?,
                        "mul"=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "pair"=>ops.t1_pair_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    if ct.meta.deg==2{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct))?;}
                    
                    if let Some(k)=fx_bias[index]{
                        ops.add_pt_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct),&[fx_pt[k]])?;
                    }else if op.offset!=0.&&op.name!="plus"{ops.add_scalar_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);

            
            if let Some(k)=fx_basis.iter().position(|&j|j==index+1){
                ops.mult_i(&ctx,&mut ex,&sh,std::slice::from_mut(&mut fx_imag[k]),&[&ct])?;
                assert_eq!(fx_imag[k].meta.nf,ct.meta.nf);
            }
            regs[dst]=Some(ct);last_reg=dst;
        }
        last_reg
    }}}

    macro_rules! one{($x:expr)=>{std::slice::from_mut($x)}}
    macro_rules! roll{($src:expr,$n:expr,$dst:expr)=>{{let step=$n as i64;rotate(&ctx,&mut ex,kc,&sh,&rot[&step],$src,step,$dst)?;}}}
    macro_rules! add{($out:expr,$x:expr,$y:expr)=>{ops.add(&ctx,&mut ex,&sh,one!($out),&[$x],&[$y])?}}
    macro_rules! sub{($out:expr,$x:expr,$y:expr)=>{ops.sub(&ctx,&mut ex,&sh,one!($out),&[$x],&[$y])?}}
    macro_rules! unit{($out:expr,$x:expr,$i:expr)=>{{
        let out=$out;
        ops.mult_pt(&ctx,&mut ex,&sh,one!(out),&[$x],&[pt[$i]])?;
        assert_eq!(out.meta.nf,($x).meta.nf);out.meta.deg=1;
    }}}
    macro_rules! convert{($dst:expr,$x:expr,$i:expr)=>{{
        let out=regs[$dst].as_mut().unwrap();
        ops.mult_pt(&ctx,&mut ex,&sh,one!(out),&[$x],&[pt[if shifted{4}else{$i}]])?;
        assert_eq!(out.meta.deg,2);settle!(out);assert_eq!(out.top(ctx.shape)?,entry-1);
        if shifted{assert!((out.meta.nf/ctx.scale.sf(25)?-gs_theta).abs()<1.0e-7);}
        out.meta.nf=ctx.scale.sf((entry-1)as i32)?;
    }}}

    macro_rules! chainadd{($dst:expr,$src:expr)=>{ops.add_inplace(&ctx,&mut ex,&sh,one!($dst),&[$src])?}}

            convert!(0,&a,5+ix);convert!(1,&b,4);


            let spec=if code.len()==19{nfull.as_slice()}else{nsmall.as_slice()};
            let mut ncode=code.to_vec();
            assert_eq!(ncode.len(),spec.len());
            for (op,&(prev,dst,src,out))in ncode.iter_mut().zip(spec){
                assert_eq!((op.read.as_slice(),op.write),(prev,dst));
                op.read.copy_from_slice(src);
                op.write=out;
            }
            let idx=norm_parallel!(&ncode,0,0);
            assert_eq!(idx,code.len()+1);
            if nlanes==2&&num==0{
                let dst=polynomial!(code,0,0);
                let x=regs[dst].as_ref().unwrap();
                let y=regs[idx].as_ref().unwrap();
                let limbs=x.top(ctx.shape)?+1;
                assert_eq!((limbs,x.meta.nf,x.meta.deg),(y.top(ctx.shape)?+1,y.meta.nf,y.meta.deg));
                unsafe{assert_eq!(t1_verify_cache_pages(x.buf.r().base,y.buf.r().base,limbs as i32,1,stream),0);}
                println!("nlanes verify layer {ix} words {}",2*limbs*n);
            }
            let norm=regs[idx].as_ref().unwrap();assert_eq!(norm.top(ctx.shape)?,key_top);


            roll!(norm,8192,&mut r);
            ops.mult_i_inplace(&ctx,&mut ex,&sh,one!(&mut r))?;
            sub!(&mut a,norm,&r);unit!(&mut b,&a,0);
            roll!(&b,4096,&mut r);add!(&mut e,&b,&r);
            roll!(&e,2048,&mut r);add!(&mut q,&e,&r);sub!(&mut a,&e,&r);unit!(&mut d,&a,1);
            macro_rules! decode_field {
                ($m:expr,$src:expr,$tmp:expr,$diff:expr,$exec:ident,$arith:ident,$group:expr,$steps:expr)=>{{
                    let m=$m;
                    let rotated=$tmp;
                    let delta=$diff;
                    rotate(&ctx,&mut $exec,kc,&sh,&rot[&1024],$src,1024,rotated)?;
                    $arith.add(&ctx,&mut $exec,&sh,one!(&mut fields[m]),&[$src],&[rotated])?;
                    $arith.sub(&ctx,&mut $exec,&sh,one!(delta),&[$src],&[rotated])?;
                    $arith.mult_pt(&ctx,&mut $exec,&sh,one!(&mut fields[2+m]),&[delta],&[pt[2]])?;
                    assert_eq!(fields[2+m].meta.nf,delta.meta.nf);
                    fields[2+m].meta.deg=1;
                    $arith.mult_pt(&ctx,&mut $exec,&sh,one!(&mut head[m]),&[&fields[m]],&[plain_masks[24]])?;
                    $arith.rescale(&ctx,&mut $exec,&sh,one!(&mut head[m]))?;
                    if m==1{
                        fields[3].meta.level=pc_shadow::meta::level_from_top_limb(ctx.shape,6)?;
                        fields[3].meta.nf=ctx.scale.sf(6)?;
                    }
                    let mut out=scratch[3*m..3*m+3].iter_mut().collect::<Vec<_>>();
                    pc_gpu::rotate::rotate_hoisted(&ctx,&mut $exec,kc,&sh,$group,&fields[2+m],$steps,&mut out)?;
                }}
            }
            ex.join_aux()?;
            vready[0].record(&ex.compute)?;
            vex.compute.wait(&vready[0])?;
            decode_field!(1usize,&d,&mut dual_work[3],&mut dual_probe,vex,vops,&vgroup,&vsteps);
            vex.join_aux()?;
            vdone.record(&vex.compute)?;
            decode_field!(0usize,&q,&mut r,&mut a,ex,ops,&qgroup,&qsteps);
            ex.compute.wait(&vdone)?;
            if split==2&&num==0{
                let (probe_fields,probe_head)=work.split_at_mut(4);
                            for (m,z) in [(0,&q),(1,&d)]{
                roll!(z,1024,&mut r);add!(&mut probe_fields[m],z,&r);sub!(&mut a,z,&r);unit!(&mut probe_fields[2+m],&a,2);
            }
            for j in 0..2{
                ops.mult_pt(&ctx,&mut ex,&sh,one!(&mut probe_head[j]),&[&probe_fields[j]],&[plain_masks[24]])?;
                settle!(&mut probe_head[j]);
            }
            probe_fields[3].meta.level=pc_shadow::meta::level_from_top_limb(ctx.shape,6)?;
            probe_fields[3].meta.nf=ctx.scale.sf(6)?;
            hoist_ft!(&qgroup,&probe_fields[2],&qsteps,&mut dual_work[..3]);
            hoist_ft!(&vgroup,&probe_fields[3],&vsteps,&mut dual_av[..3]);

                let mut words=0;
                for (x,y) in head[..2].iter().zip(&probe_head[..2])
                    .chain(fields[2..4].iter().zip(&probe_fields[2..4]))
                    .chain(scratch[..3].iter().zip(&dual_work[..3]))
                    .chain(scratch[3..6].iter().zip(&dual_av[..3])){
                    let limbs=x.top(ctx.shape)?+1;
                    assert_eq!((limbs,x.meta.nf,x.meta.deg),(y.top(ctx.shape)?+1,y.meta.nf,y.meta.deg));
                    unsafe{assert_eq!(t1_verify_cache_pages(x.buf.r().base,y.buf.r().base,limbs as i32,1,stream),0);}
                    words+=2*n*limbs;
                }
                println!("split verify layer {ix} words {words}");
            }

            let mut pages=[[0usize;4];48];
            let checking=num==0&&(write_test||(gs_check&&ix==4));
            for j in 0..48{
                let m=usize::from(j>=16);
                let a=if m==0{j%4}else{(j-16)/8};
                let src=if a==0{&fields[2+m]}else{&scratch[3*m+a-1]};
                let z=&mut hot[j];
                let w=if m==0{j}else{16+j%8};
                let prev=&mut live[j];
                let mul=sh.mult_pt(&src.meta,&plain_masks[w].meta)?;
                let mac=sh.add(&mul.out,&prev.meta)?;
                assert!(mul.pre.is_empty()&&mac.pre.is_empty());
                if checking{
                    ops.mult_pt(&ctx,&mut ex,&sh,one!(z),&[src],&[plain_masks[w]])?;
                    chainadd!(z,prev);
                    assert_eq!(mac.out.level,z.meta.level);
                    assert_eq!(mac.out.nf,z.meta.nf);
                }else{z.meta=mac.out;z.buf.k=1;}
                let top=z.top(ctx.shape)?;
                assert_eq!(top,if m==0{key_top}else{6});
                assert_eq!((prev.meta.deg,z.meta.deg),(2,2));
                assert_eq!(z.buf.r().part_stride as usize,64*n);
                assert_eq!(src.buf.r().part_stride as usize,64*n);
                assert_eq!(prev.buf.r().part_stride as usize,(top+1)*n);
                assert_eq!(prev.buf.r().base as usize,addresses[ix][j]);
                assert!((z.meta.nf/prev.meta.nf-1.).abs()<1.0e-9);
                prev.meta=z.meta;prev.buf.k=z.buf.k;
                pages[j]=[src.buf.r().base as usize,plain_masks[w].rows as usize,
                        prev.buf.r().base as usize,z.buf.r().base as usize];
            }
            let writer=if shifted{gs_gg_write}else{t1_gg_write};
            unsafe{assert_eq!(writer(pages.as_ptr(),kv_primes.as_ptr(),stream,i32::from(checking)),0);}
            if checking{println!("write verify layer {ix} words {}",2*n*(16*(key_top+1)+32*7));}
            stores[1]+=48;
            for (group,lo,hi,top) in [(0usize,0usize,16usize,key_top),(1,16,48,6)]{
                let v=&mut hot[lo..hi];
                if group==1{
                    assert_eq!((lo,hi,top),(16,48,6));
                    for z in v.iter_mut(){
                        assert_eq!((z.top(ctx.shape)?,z.meta.deg),(6,2));
                        assert!((z.meta.nf/ctx.scale.sf(5)?/chain.q[6]as f64-1.).abs()<1.0e-9);
                        z.meta.level=pc_shadow::meta::level_from_top_limb(ctx.shape,5)?;
                        z.meta.deg=1;
                        z.meta.nf=ctx.scale.sf(5)?;
                    }
                    if num==0{println!("hn read layer {ix} stages {depth} rows 6 pages {}",v.len());}
                    continue;
                }
                let checking=num==0&&(pages_mode==2||(gs_check&&ix==4));
                if checking{
                    let pages_guard_base=pages_guard[0].buf.r().base as usize;
                    for (j,ct) in v.iter().enumerate(){
                        let check=&mut pages_guard[j];
                        assert_eq!(check.buf.r().base as usize,pages_guard_base+j*128*n*4);
                        check.meta=ct.meta;check.buf.k=1;
                        for part in 0..2{
                            check.buf.buf.copy_from_at(&ex.compute,part*64*n,&ct.buf.buf,part*64*n,(top+1)*n)?;
                        }
                        settle!(check);
                    }
                }
                ops.rescaler.t1_cache_pages(&ctx,&ex.compute,&mut pages_tmp,v,if shifted&&group==0{&late_map}else{&page_maps[group]})?;
                for z in v.iter_mut(){
                    z.meta=sh.rescale(&z.meta)?.out;
                    assert_eq!(z.top(ctx.shape)?,top-1);
                }
                if checking{
                    unsafe{assert_eq!(t1_verify_cache_pages(v[0].buf.r().base,pages_guard[0].buf.r().base,
                            top as i32,v.len()as i32,stream),0);}
                    println!("pages verify layer {ix} top {top} words {}",2*n*top*v.len());
                }
            }
            macro_rules! qscore{
                ($index:expr,$worker:ident,$arith:ident,$tmp:ident,$av:ident,$out:expr)=>{{
                    let b=$index;
                    let agg=$out;
                    let mut hoisted=$tmp[1..4].iter_mut().collect::<Vec<_>>();
                    pc_gpu::rotate::rotate_hoisted(&ctx,&mut $worker,kc,&sh,&qgroup,&head[b],&qsteps,&mut hoisted)?;
                    let lhs=[&head[b],&$tmp[1],&$tmp[2],&$tmp[3]];
                    for c in 0..4{
                        let rhs=[&hot[4*c],&hot[4*c+1],&hot[4*c+2],&hot[4*c+3]];
                        let out=if c==0{&mut *agg}else{&mut $av[c-1]};
                        $arith.mult_sum_ab(&ctx,&mut $worker,kc,&sh,&rk,out,&lhs,&rhs)?;
                    }
                    pc_gpu::rotate::rotate_acc(&ctx,&mut $worker,kc,&sh,&qk_keys,None,&[&$av[0],&$av[1],&$av[2]],
                        &qk_aut,&qk_steps,agg)?;
                    let (group,steps):(&KeyGroup<'_>,&[i64])=if gv_group&1!=0{
                        (&extended[10+b],&shift_table[10+b])
                    }else{
                        let step=16-32*b as i64;
                        pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut $worker,kc,&sh,&rot[&step],agg,&[step])?;
                        (&rot[&32],&[32])
                    };
                    let rr=$arith.rr.as_ref().unwrap();
                    if rr.serves(agg.top(ctx.shape)?,1){
                        pc_gpu::rotate::t1_reduce_rescale(&ctx,&mut $worker,kc,&sh,rr,group,agg,steps)?;
                    }else{
                        pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut $worker,kc,&sh,group,agg,steps)?;
                        $arith.rescale(&ctx,&mut $worker,&sh,one!(agg))?;
                    }
                    assert_eq!(agg.top(ctx.shape)?,key_top-2);
                }}
            }
            ex.join_aux()?;
            vready[0].record(&ex.compute)?;
            vex.compute.wait(&vready[0])?;
            qscore!(1usize,vex,vops,dual_work,dual_av,&mut rows[1]);
            vex.join_aux()?;
            vdone.record(&vex.compute)?;
            qscore!(0usize,ex,ops,work,ft_av,&mut rows[0]);
            ex.compute.wait(&vdone)?;
            if dual==2&&num==0{
                for lane in 0..2{
                    qscore!(lane,ex,ops,work,ft_av,&mut dual_probe);
                    assert_eq!(dual_probe.meta.nf,rows[lane].meta.nf);
                    unsafe{assert_eq!(t1_verify_cache_pages(rows[lane].buf.r().base,dual_probe.buf.r().base,
                        (key_top-1)as i32,1,stream),0);}
                    println!("dual verify layer {ix} field {lane} words {}",2*n*(key_top-1));
                }
            }

            let target=regs[0].as_mut().unwrap();
            ops.mult_pt_add_chain(&ctx,&mut ex,&sh,target,Some((&rows[0],&plain_masks[33])),None,&[(&rows[1],&plain_masks[34],false)])?;
            ops.mult_pt_add_chain(&ctx,&mut ex,&sh,&mut x,Some((&rows[0],&plain_masks[29])),None,&[(&rows[1],&plain_masks[30],false)])?;
            sum_ft!(&mut x,&qgroup,&qsteps);
            if gv_group&2!=0{sum_ft!(&mut x,&extended[12],&shift_table[12]);}else{for j in 8..10{let k=1i64<<j;sum_ft!(&mut x,&rot[&k],&[k]);}}
            for j in 8..10{sum_ft!(&mut x,&extended[j],&shift_table[j]);}
            sum_ft!(&mut x,&rot[&16384],&[16384]);
            ops.sub_inplace(&ctx,&mut ex,&sh,one!(target),&[&x])?;
            conjugate(&ctx,&mut ex,kc,&sh,&cj,target,&mut x)?;
            chainadd!(target,&x);
            sum_ft!(target,&rot[&-32],&[-32]);
            assert_eq!(target.meta.deg,2);
            settle!(target);
            ops.add_pt_inplace(&ctx,&mut ex,&sh,one!(target),&[plain_masks[31]])?;

            assert_eq!(target.top(ctx.shape)?,key_top-3);

            ops.mult_i(&ctx,&mut ex,&sh,one!(&mut fx_imag[0]),&[target])?;
            assert_eq!(fx_imag[0].meta.nf,target.meta.nf);
            let check_fx=fxlanes==2&&num==0;
            if check_fx{
                let (low,high)=regs.split_at_mut(20);
                let x=low[0].as_ref().unwrap();
                let z=high[0].as_mut().unwrap();
                z.buf.k=1;z.meta=x.meta;
                for part in 0..2{
                    z.buf.buf.copy_from_at(&ex.compute,part*64*n,&x.buf.buf,part*64*n,(x.top(ctx.shape)?+1)*n)?;
                }
            }
            let mut fx_branches=prog.to_vec();
            assert_eq!(fx_branches.len(),fxmap.len());
            for (op,(prev,dst,src,out))in fx_branches.iter_mut().zip(fxmap){
                assert_eq!((op.read.as_slice(),op.write),(prev,dst));
                op.read.copy_from_slice(src);
                op.write=out;
            }
            let fx_end=fx_parallel!(&fx_branches,0,0);
            assert_eq!(fx_end,1);
            if check_fx{
                regs.swap(0,20);regs.swap(1,21);
                let expected=fx_program!(&prog,0,0);
                assert_eq!(expected,1);
                let x=regs[1].as_ref().unwrap();
                let y=regs[21].as_ref().unwrap();
                assert_eq!((x.top(ctx.shape)?,x.meta.nf,x.meta.deg),(middle,y.meta.nf,y.meta.deg));
                assert_eq!(y.top(ctx.shape)?,middle);
                unsafe{assert_eq!(t1_verify_cache_pages(x.buf.r().base,y.buf.r().base,(middle+1)as i32,1,stream),0);}
                println!("fxlanes verify layer {ix} words {}",2*(middle+1)*n);
                regs.swap(1,21);regs.swap(0,20);
            }
            {
                let x=regs[fx_end].as_ref().unwrap();
                assert_eq!(x.top(ctx.shape)?,middle);
                ops.square(&ctx,&mut ex,kc,&sh,&rk,&mut v,x)?;
                conjugate(&ctx,&mut ex,kc,&sh,&cj,&v,&mut tmp)?;
                chainadd!(&mut v,&tmp);
                pc_gpu::rotate::rotate_sum(&ctx,&mut ex,kc,&sh,&qgroup,&v,&qsteps,&mut d)?;
                if gv_group&2!=0{sum_ft!(&mut d,&extended[12],&shift_table[12]);}else{for j in 8..10{let k=1i64<<j;sum_ft!(&mut d,&rot[&k],&[k]);}}
                for j in 8..10{sum_ft!(&mut d,&extended[j],&shift_table[j]);}
                end_ft!(&mut d,&rot[&16384],&[16384]);
                settle!(&mut v);
                // The square plus its conjugate is the desired 2^16-amplified numerator, including on the row path.

                ops.mult_pt(&ctx,&mut ex,&sh,one!(&mut initial),&[&d],&[ft_co[0]])?;
                settle!(&mut initial);
                ops.mult_pt_inplace(&ctx,&mut ex,&sh,one!(&mut d),&[ft_co[1]])?;
                settle!(&mut d);
                ops.mult_pt_inplace(&ctx,&mut ex,&sh,one!(&mut v),&[ft_co[2]])?;
                settle!(&mut v);
                assert_eq!((d.top(ctx.shape)?,v.top(ctx.shape)?),(middle-2,middle-2));
                if hs==2&&num==0{eprintln!("hs verify layer {ix} depth {depth} gains 4");}
                let flow_check=flow==2&&num==0;
                if flow_check{
                    vsrc.meta=v.meta;vsrc.buf.k=1;
                    for part in 0..2{
                        vsrc.buf.buf.copy_from_at(&ex.compute,part*64*n,&v.buf.buf,part*64*n,(v.top(ctx.shape)?+1)*n)?;
                    }
                }
                for j in 0..depth{
                    ops.add_pt(&ctx,&mut ex,&sh,one!(&mut vfactor[j]),&[&d],&[ft_co[3+j]])?;
                    vready[j].record(&ex.compute)?;
                    vex.compute.wait(&vready[j])?;
                    vops.mult_rescale(&ctx,&mut vex,kc,&sh,&rk,&mut next_v,Some(&v),Some(&vfactor[j]),false)?;
                    std::mem::swap(&mut v,&mut next_v);
                    if j<bound{
                        ops.square(&ctx,&mut ex,kc,&sh,&rk,&mut next_d,&d)?;
                        if !hn_omit(depth,j){twice!(&mut next_d);}
                        ops.mult_pt(&ctx,&mut ex,&sh,one!(&mut tmp),&[&initial],&[ft_co[11+j]])?;
                        if j+1<bound{
                            ops.sub(&ctx,&mut ex,&sh,std::slice::from_mut(&mut d),&[&tmp],&[&next_d])?;
                            // The gain uses the unreduced difference, before either rescale.
                            ops.mult_pt_exact(&ctx,&mut ex,&mut initial,&d,&ft_co[17+j])?;
                            settle!(&mut initial);
                        }else{
                            // Now d will be T instead of beta-T, so reverse the subtraction.
                            ops.sub(&ctx,&mut ex,&sh,std::slice::from_mut(&mut d),&[&next_d],&[&tmp])?;
                        }
                        settle!(&mut d);
                        if j+1==bound{
                            ops.add_pt_inplace(&ctx,&mut ex,&sh,one!(&mut d),&[ft_co[16]])?;
                        }
                    }else if j+1<depth{
                        ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut next_d,Some(&d),None,!hn_omit(depth,j))?;
                        ops.add_pt_inplace(&ctx,&mut ex,&sh,one!(&mut next_d),&[ft_co[21+j-5]])?;
                        std::mem::swap(&mut d,&mut next_d);
                    }
                }
                vex.join_aux()?;
                vdone.record(&vex.compute)?;
                ex.compute.wait(&vdone)?;
                if flow_check{
                    for j in 0..depth{
                        ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut vdst,Some(&vsrc),Some(&vfactor[j]),false)?;
                        std::mem::swap(&mut vsrc,&mut vdst);
                    }
                    assert_eq!((vsrc.top(ctx.shape)?,vsrc.meta.deg,vsrc.meta.nf),(5,v.meta.deg,v.meta.nf));
                    unsafe{assert_eq!(t1_verify_cache_pages(v.buf.r().base,vsrc.buf.r().base,6,1,stream),0);}
                    println!("flow verify layer {ix} depth {depth} words {}",12*n);
                }
                assert_eq!(v.top(ctx.shape)?,5);
                assert!((v.meta.nf/tables.sf(5)?-1.).abs()<1.0e-7);

            }

            let att=&v;
            hoist_ft!(&attgroup,att,&attsteps,&mut work[1..8]);
            for p in 0..4{
                let agg=&mut rows[p];
                let pairs=(0..8).map(|c|(if c==0{att}else{&work[c]},&hot[16+8*p+c])).collect::<Vec<_>>();
                tensor_ft!(agg,pairs);
            }
            for (m,step) in [(0usize,-512i64),(1,-496)]{
                let (z,other)=rows[2*m..].split_first_mut().unwrap();
                if m==1{
                    roll!(z,16,&mut partrot);
                    std::mem::swap(z,&mut partrot);
                }
                roll!(&other[0],step,&mut partrot);
                chainadd!(z,&partrot);
                if gv_group&4!=0{
                    end_ft!(z,&extended[8],&shift_table[8]);
                }else{
                    sum_ft!(z,&rot[&1024],&[1024]);
                    end_ft!(z,&rot[&2048],&[2048]);
                }
                assert_eq!(z.top(ctx.shape)?,4);
                assert!((z.meta.nf/tables.sf(4)?-1.).abs()<1.0e-7);
            }

            ft_scratch=vec![q,a,b,r,t0x,d,e,f,tmp,initial,aux,next_d,next_v,copy,v,x];
            }else{
                    ec_phase!("norm");
                    std::mem::swap(regs[0].as_mut().unwrap(),&mut y);

                    let code=if ix==31{&frontcode}else{qkv};
                    let uidx=polynomial!(code,retag,pt[0],fold_ops,fold_pair,fold_square);
                    let source=regs[uidx].as_ref().unwrap();
                    assert_eq!(source.top(ctx.shape)?,18);
                    if rep==0&&taps{sample!(source,"mixed",marks);}
                    if events_on{events[6].record(&ex.compute)?;}
                    ec_phase!("split");
                                        macro_rules! unit{($from:expr,$index:expr,$dest:expr)=>{{
                        ops.mult_pt(&ctx,&mut ex,&sh,one!($dest),&[$from],&[pt[$index]])?;
                        assert_eq!(($dest).meta.nf,($from).meta.nf);
                        ($dest).meta.deg=1;
                    }}}
                    macro_rules! scale{($from:expr,$index:expr,$dest:expr)=>{{
                        ops.mult_pt(&ctx,&mut ex,&sh,one!($dest),&[$from],&[pt[$index]])?;
                        settle!($dest);
                    }}}
                    roll!(source,4096,&mut r);
                    sub!(&mut a,source,&r);add!(&mut b,source,&r);
                    unit!(&a,3,&mut c);unit!(&b,4,&mut d);
                    roll!(&c,2048,&mut r);accum!(&mut c,&r);
                    if mode==1{roll!(&d,2048,&mut r);accum!(&mut d,&r);}
                    roll!(&d,1024,&mut r);accum!(&mut d,&r);
                    roll!(&c,1024,&mut r);
                    add!(&mut a,&c,&r);sub!(&mut b,&c,&r);unit!(&b,5,&mut e);
                    for (i,w) in [&a,&e,&d].into_iter().enumerate(){
                        roll!(w,512,&mut r);
                        add!(&mut sum,w,&r);sub!(&mut diff,w,&r);unit!(&diff,6,&mut odd);
                        if i==2{
                            std::mem::swap(&mut fields[4],&mut sum);
                            scale!(&odd,2,&mut fields[5]);
                            relabel(&mut fields[5],7)?;
                        }else{
                            scale!(&sum,1,&mut fields[i]);
                            scale!(&odd,1,&mut fields[i+2]);
                        }
                    }

                    for a in &mut fields[..4]{relabel(a,qtop)?;}
                    relabel(&mut fields[4],ktop)?;
                    if events_on{events[7].record(&ex.compute)?;}
                    if rep==0&&taps{
                        for (i,p)in fields.iter().enumerate(){
                            assert_eq!(p.top(ctx.shape)?,if i<4{qtop}else if i==4{ktop}else{7});
                            sample!(p,i,marks);
                        }
                    }
                    let mut x=xt.take().unwrap();
                    let pt=&pt[7..];
                    let probe=capture;
                    let events_all=&events;
                    let events=&events_all[7..];
                    let mut state=route.begin_meta(&ctx,&request,1,&call,false)?;
            let phase=|k:&str|{if probe{
                let p=format!("em/{}",k);
                unsafe{pc_gpu::hw_scope(0,p.as_ptr(),p.len());}
            }};
            macro_rules! one{($c:expr)=>{std::slice::from_mut($c)}}
            macro_rules! roll{($src:expr,$d:expr,$dst:expr)=>{{
                let d=($d)as i64;rotate(&ctx,&mut ex,kc,&sh,&rot[&d],$src,d,$dst)?;
            }}}
            macro_rules! chainadd{($dst:expr,$src:expr)=>{ops.add_inplace(&ctx,&mut ex,&sh,one!($dst),&[$src])?}}
            macro_rules! settle{($ct:expr)=>{ops.rescale(&ctx,&mut ex,&sh,one!($ct))?}}
            macro_rules! emit{($ct:expr,$key:expr,$checks:expr)=>{{
                let ct=$ct;
                $checks.push(($key).to_string());
            }}}
    macro_rules! hoist{($g:expr,$x:expr,$steps:expr,$dest:expr)=>{{
        let mut o=($dest).iter_mut().collect::<Vec<_>>();
        pc_gpu::rotate::rotate_hoisted(&ctx,&mut ex,kc,&sh,$g,$x,$steps,&mut o)?;
    }}}
            phase("push");
            if use_hoist{
                hoist!(&qgroup,&fields[4],&qsteps,&mut tmp[..3]);
                hoist!(&qgroup,&fields[5],&qsteps,&mut tmp[3..6]);
            }
            let mut checkpoints=Vec::<String>::new();
            for a in 0..4{
                if !use_hoist&&a>0{roll!(&fields[4],64*a,&mut aux[0]);roll!(&fields[5],64*a,&mut aux[1]);}
                for c in 0..2{
                    for m in 0..2{
                       let j=8*m+4*c+a;
                       let src=if a==0{&fields[4+m]}else if use_hoist{&tmp[m*3+a-1]}else{&aux[m]};
                       let z=&mut insertion;
                       ops.mult_pt(&ctx,&mut ex,&sh,one!(z),&[src],&[pt[2*m+c]])?;
                       settle!(z);
                       let previous=&mut hot[j];
                       let forward=sh.add(&z.meta,&previous.meta)?;
                       let reverse=sh.add(&previous.meta,&z.meta)?;
                       if forward.pre.is_empty()&&reverse.pre.is_empty(){
                           // Ordinary pointwise sum. Preserve the reference's
                           // left operand metadata after reversing the buffers.
                           chainadd!(previous,z);
                           previous.meta=forward.out;
                           stores[0]+=1;
                       }else{
                           // Preserve any required ordered alignment.
                           chainadd!(z,previous);
                           previous.meta=z.meta;
                           let live=previous.buf.r().part_stride as usize;
                           let stride=z.buf.r().part_stride as usize;
                           assert_eq!((z.top(ctx.shape)?+1)*n,live);
                           for part in 0..2{
                               previous.buf.buf.copy_from_at(&ex.compute,part*live,&z.buf.buf,part*stride,live)?;
                           }
                           stores[1]+=1;
                       }
                       assert_eq!(previous.buf.r().base as usize,addresses[ix][j]);
                       assert_eq!(previous.top(ctx.shape)?,if m==0{qtop}else{5});
                    }
                }
            }
            emit!(&hot[0],"key",checkpoints);
            emit!(&hot[15],"value",checkpoints);
            macro_rules! reduction{($z:expr,$step:expr)=>{{
                let step=$step;
                if reduction_mode&1!=0{
                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&rot[&step],$z,&[step])?;
                }else{
                    roll!($z,step,&mut partrot);chainadd!($z,&partrot);
                }
            }}}
            let fused_single=reduction_mode&1!=0;
            let fused_av=reduction_mode&2!=0;
            let siblings=reduction_mode&4!=0;
            phase("qk");
            macro_rules! tensor_sum{($o:expr,$pairs:expr)=>{{
                if use_sum{
                    let u=$pairs.iter().map(|p|p.0).collect::<Vec<_>>();
                    let v=$pairs.iter().map(|p|p.1).collect::<Vec<_>>();
                    ops.mult_sum_ab(&ctx,&mut ex,kc,&sh,&rk,$o,&u,&v)?;
                }else{
                    ops.mult_sum(&ctx,&mut ex,kc,&sh,&rk,$o,&mut y,&$pairs)?;
                }
            }}}
            for p in 0..4{
                
                if use_hoist{hoist!(&qgroup,&fields[p],&qsteps,&mut tmp[1..4]);}
                else{for a in 1..4{roll!(&fields[p],64*a,&mut tmp[a]);}}
                let agg=&mut rows[p];
                for c in 0..2{
                    let pairs=(0..4).map(|a|(if a==0{&fields[p]}else{&tmp[a]},&hot[c*4+a])).collect::<Vec<_>>();
                    if c==0{tensor_sum!(agg,pairs);}
                    else{
                        tensor_sum!(&mut pad,pairs);
                        assert_eq!(c,1);
                        if fused_single{
                            pc_gpu::rotate::rotate_acc(&ctx,&mut ex,kc,&sh,&[&rot[&256]],None,&[&pad],
                                &[pc_core::galois::rotation_galois(256,n)?],&[Some(256)],agg)?;
                        }else{
                            roll!(&pad,256*c,&mut partrot);
                            chainadd!(agg,&partrot);
                        }
                    }
                }
                if t1_turn&1!=0{
                    assert_eq!(shift_mode,2);
                    let idx=4+p;
                    pc_gpu::rotate::t1_reduce_rescale(&ctx,&mut ex,kc,&sh,ops.rr.as_ref().unwrap(),&extended[idx],agg,&shift_table[idx])?;
                }else if shift_mode>0 {
                    let idx=p+if shift_mode==1{0}else{4};
                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&extended[idx],agg,&shift_table[idx])?;
                    if shift_mode==1{reduction!(agg,32i64);}
                }else{
                if siblings{
                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&g8group,agg,&g8steps)?;
                }else{
                    for k in [8i64,16]{reduction!(agg,k);}
                }
                reduction!(agg,32i64);
                if p>0{
                    roll!(agg,-8*(p as i64),&mut partrot);
                    std::mem::swap(agg,&mut partrot);
                }
                }
                if t1_turn&1==0{settle!(agg);}assert_eq!(agg.top(ctx.shape)?,prod);
            }
            emit!(&rows[0],"partial",checkpoints);
            phase("center");
            let target=regs[0].as_mut().unwrap();
            let terms=(1..4).map(|p|(&rows[p],&pt[4+p],false)).collect::<Vec<_>>();
            ops.mult_pt_add_chain(&ctx,&mut ex,&sh,target,Some((&rows[0],&pt[4])),None,&terms)?;
            settle!(target);
            let coeff=(1..4).map(|p|(&rows[p],&pt[18+p],false)).collect::<Vec<_>>();
            ops.mult_pt_add_chain(&ctx,&mut ex,&sh,&mut x,Some((&rows[0],&pt[18])),None,&coeff)?;
            settle!(&mut x);
            if siblings{
                pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&qgroup,&mut x,&qsteps)?;
            }
            for i in (if siblings{8}else{6})..15{
                if high_mode && (10..14).contains(&i) {
                    if i%2==0 {
                        let idx=8+(i-10)/2;
                        pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&extended[idx],&mut x,&shift_table[idx])?;
                    }
                }else{reduction!(&mut x,1i64<<i);}
            }
            ops.sub_inplace(&ctx,&mut ex,&sh,one!(target),&[&x])?;
            conjugate(&ctx,&mut ex,kc,&sh,&cj,target,&mut x)?;
            chainadd!(target,&x);
            reduction!(target,-32i64);
            ops.add_pt_inplace(&ctx,&mut ex,&sh,one!(target),&[pt[8]])?;
            emit!(&*target,"center",checkpoints);
            phase("poly");
            let mut last_reg=0;
            for (part,(code,invmarks)) in parts.iter().enumerate(){
                if part==1{
                    let mut boot=regs[last_reg].take().unwrap();
                    assert_eq!(boot.top(ctx.shape)?,4);
                    let mut cx=BtsCx{ctx:&ctx,ex:&mut ex,sh:&sh,ks:&kplans,ops:&mut ops,work:&mut work};
                    let tg=std::slice::from_mut(&mut boot);
                    phase("stc");route.stc_first_input(&mut cx,&state,tg)?;
                    phase("raise");route.mod_raise(&mut cx,&mut state,tg)?;
                    phase("cts0");
                    let inp=tg[0].buf.r();
                    ordered_bank!(inp,51,0,spare.buf.w().base);
                    std::mem::swap(&mut tg[0].buf,&mut spare.buf);
                    tg[0].meta=cx.sh.mult_pt(&tg[0].meta,&ptmeta)?.out;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                    for l in 1..state.n_cts{phase(&format!("cts{l}"));route.cts_stage(&mut cx,&state,tg,l)?;
                        if l==1{
                            assert_eq!(tg[0].meta.deg,2);
                            assert_eq!(tg[0].top(ctx.shape)?,48);
                            tg[0].meta.deg=1;
                        }
                    }
                    phase("eval");
                    let ct=&mut tg[0];let k=ct.k();
                    assert_eq!((ct.top(ctx.shape)?,ct.meta.deg as i32,ct.meta.nf),(v.em_in.top as usize,v.em_in.nl,v.em_in.nf));
                    er_lift!(even,0,zout,ct,cx,k);
                    ct.meta=CtMeta{level:pc_shadow::meta::level_from_top_limb(ctx.shape,zout.top as u32)?,deg:zout.nl as u8,nf:zout.nf,..ct.meta.clone()};
                    phase("finish");
                    route.stc_first_output(&mut cx,&state,tg)?;
                    cx.ops.rescale(cx.ctx,cx.ex,cx.sh,tg)?;
                    assert_eq!(boot.top(ctx.shape)?,28);
                    regs[last_reg]=Some(boot);regs.swap(last_reg,0);
                }
                macro_rules! checkpoint {
                    ($id:expr,$reg:expr) => {
                        if let Some(key)=invmarks.get(&$id){
                            let num=checkpoints.len();
                            if events_on{events[num+1].record(&ex.compute)?;}
                            checkpoints.push(key.clone());
                            phase(match key.as_str(){
                                "center"=>"poly","f"=>"square","sine"=>"square2","x"=>"cond","condition"=>"second",
                                "u"=>"moment","y"|"half"=>"inv",_=>"out"
                            });
                        }
                    };
                }
                checkpoint!(0,0);
                last_reg=0;
                for (index,op) in code.iter().enumerate(){
                    let id=index+1;
                    if part==1&&(4..21).contains(&id){continue;}
                    let dst=op.write;
                    let mut ct=regs[dst].take().unwrap();
                    ct.buf.k=1;
                    let src=|i:usize|regs[op.read[i]].as_ref().unwrap();
                    let a=src(0);
                    let out=std::slice::from_mut(&mut ct);
                    if part==1&&id==21{
                        assert_eq!(op.name,"add");
                        std::mem::swap(&mut ct,&mut moment);
                    }else{match op.name.as_str(){
                        "add"=>ops.add(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "sub"=>ops.sub(&ctx,&mut ex,&sh,out,&[a],&[src(1)])?,
                        "i"=>ops.mult_i(&ctx,&mut ex,&sh,out,&[a])?,
                        "rot"=>rotate(&ctx,&mut ex,kc,&sh,&rot[&op.shift],a,op.shift,&mut ct)?,
                        "conj"=>conjugate(&ctx,&mut ex,kc,&sh,&cj,a,&mut ct)?,
                        "plus"=>ops.add_scalar(&ctx,&mut ex,&sh,out,&[a],&[op.offset])?,
                        "ws"=>{
                            let inputs=(0..op.read.len()).map(src).collect::<Vec<_>>();
                            ops.eval_linear_wsum(&ctx,&mut ex,&mut ct,&inputs,&op.w)?;
                        },
                        "twosq" if rr_on && !(part==1 && id==3)=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),None,fold_square)?,
                        "mul" if rr_on && !(part==1 && id==3)=>ops.mult_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,Some(a),Some(src(1)),false)?,
                        "twosq"=>ops.square(&ctx,&mut ex,kc,&sh,&rk,&mut ct,a)?,
                        "mul"=>ops.mult(&ctx,&mut ex,kc,&sh,&rk,&mut ct,a,src(1))?,
                        "pair" if fold_pair=>ops.t1_pair_rescale(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&[a,src(2)],&[src(1),src(3)])?,
                        "pair"=>ops.mult_sum(&ctx,&mut ex,kc,&sh,&rk,&mut ct,&mut y,&[(a,src(1)),(src(2),src(3))])?,
                        _=>panic!("instruction {}",op.name)
                    }
                    }
                    if part==1&&id==3{
                        assert_eq!(op.name,"mul");
                        assert_eq!(ct.meta.deg,2);
                        assert_eq!(ct.top(ctx.shape)?,26);
                        // Rotate the pending product. Its sum gets one rescale.
                        phase("moment");
                        if siblings{
                            pc_gpu::rotate::rotate_sum(&ctx,&mut ex,kc,&sh,&qgroup,&ct,&qsteps,&mut moment)?;
                            assert_eq!(moment.meta.deg,2);
                        }
                        for j in (if siblings{8}else{6})..15{
                            if t1_turn&4!=0 && j==14{
                                pc_gpu::rotate::t1_reduce_rescale(&ctx,&mut ex,kc,&sh,ops.rr.as_ref().unwrap(),&rot[&16384],&mut moment,&[16384])?;
                                continue;
                            }
                            if high_mode && (10..14).contains(&j) {
                                if j%2==0 {
                                    let idx=8+(j-10)/2;
                                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&extended[idx],&mut moment,&shift_table[idx])?;
                                    assert_eq!(moment.meta.deg,2);
                                }
                                continue;
                            }
                            if fused_single{
                                let k=1i64<<j;
                                if j==6{
                                    pc_gpu::rotate::rotate_sum(&ctx,&mut ex,kc,&sh,&rot[&k],&ct,&[k],&mut moment)?;
                                }else{
                                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&rot[&k],&mut moment,&[k])?;
                                }
                                assert_eq!(moment.meta.deg,2);
                                continue;
                            }
                            let step=1i64<<j;
                            let term=if j==6{&ct}else{&moment};
                            rotate(&ctx,&mut ex,kc,&sh,&rot[&step],term,step,&mut spare)?;
                            if j==6{
                                ops.add(&ctx,&mut ex,&sh,std::slice::from_mut(&mut moment),&[&ct],&[&spare])?;
                            }else{
                                ops.add_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut moment),&[&spare])?;
                            }
                            assert_eq!(moment.meta.deg,2);
                        }
                        if t1_turn&4==0{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut moment))?;}
                        assert_eq!(moment.meta.deg,1);
                        phase("numerator");
                        if fold_ops{ops.t1_double(&ctx,&mut ex,&sh,&mut ct,None,boost)?;}else{for _ in 0..boost{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,&mut ct,false)?);}}
                    }
                    if ct.meta.deg==2{ops.rescale(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct))?;}
                    if op.name=="twosq"&&!fold_square{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,&mut ct,false)?);}
                    if op.offset!=0.&&op.name!="plus"{ops.add_scalar_inplace(&ctx,&mut ex,&sh,std::slice::from_mut(&mut ct),&[op.offset])?;}
                    assert_eq!(ct.meta.deg,1,"instr {}",index+1);
                    assert_eq!(ct.top(ctx.shape)?,op.top,"instr {} {}",index+1,op.name);
                    let rel=ct.meta.nf/ctx.scale.sf(op.top as i32)?-1.;
                    assert!(rel.abs()<1.0e-6,"instruction {} top {} nf relief {}",index+1,op.top,rel);
                    regs[dst]=Some(ct);
                    checkpoint!(index+1,dst);
                    last_reg=dst;
                }

            }
            let scores_end=checkpoints.len();
            let att=regs[last_reg].as_ref().unwrap();
            assert_eq!(att.top(ctx.shape)?,5);
            phase("av");
            if use_hoist{hoist!(&agroup,att,&asteps,&mut tmp[2..8]);}
            for p in 0..4{
                if p==0{
                    ops.mult_pt(&ctx,&mut ex,&sh,one!(&mut tmp[0]),&[att],&[pt[10]])?;
                }else if use_hoist{
                    let (t,v)=tmp.split_at_mut(2);
                    ops.mult_pt_add_chain(&ctx,&mut ex,&sh,&mut t[0],Some((&v[2*p-2],&pt[9+2*p])),None,&[(&v[2*p-1],&pt[10+2*p],false)])?;
                }else{
                    roll!(att,8*(p as i64),&mut aux[0]);
                    roll!(att,8*(p as i64)-64,&mut aux[1]);
                    ops.mult_pt_add_chain(&ctx,&mut ex,&sh,&mut tmp[0],Some((&aux[0],&pt[9+2*p])),None,&[(&aux[1],&pt[10+2*p],false)])?;
                }
                // Coefficients are integers at unit scale. The numerical gain 2^16 is absorbed in the input and output units.
                assert_eq!(tmp[0].meta.nf,att.meta.nf);
                tmp[0].meta.deg=1;
                let (r,t0)=tmp.split_at_mut(1);
                roll!(&r[0],-256,&mut t0[0]);
                let agg=&mut rows[p];
                for a in 0..4{
                    let pairs=(0..2).map(|c|(&tmp[c],&hot[8+c*4+a])).collect::<Vec<_>>();
                    if a==0{tensor_sum!(agg,pairs);}
                    else if fused_av{tensor_sum!(&mut aux[a-1],pairs);}
                    else{
                        tensor_sum!(&mut pad,pairs);
                        roll!(&pad,-64*(a as i64),&mut partrot);
                        chainadd!(agg,&partrot);
                    }
                }
                if fused_av{
                    pc_gpu::rotate::rotate_acc(&ctx,&mut ex,kc,&sh,&av_keys,None,&[&aux[0],&aux[1],&aux[2]],
                        &av_aut,&av_steps,agg)?;
                }
                if t1_turn&2!=0{
                    pc_gpu::rotate::t1_reduce_rescale(&ctx,&mut ex,kc,&sh,ops.rr.as_ref().unwrap(),&rot[&512],agg,&[512])?;
                }else{
                    reduction!(agg,512i64);
                    settle!(agg);
                }
            }
            for m in 0..2{
                ops.mult_pt(&ctx,&mut ex,&sh,one!(&mut x),&[&rows[2*m+1]],&[pt[17]])?;
                assert_eq!(x.meta.nf,rows[2*m].meta.nf);
                x.meta.deg=1;
                let z=&mut rows[2*m];chainadd!(z,&x);
                // X^32 is fixed by both permutations. The 8:1 trace is taken at the O boundary.
                if high_mode{
                    pc_gpu::rotate::rotate_sum_inplace(&ctx,&mut ex,kc,&sh,&extended[8],z,&shift_table[8])?;
                }else{for step in [1024i64,2048]{reduction!(z,step);}}
                assert_eq!(z.top(ctx.shape)?,4);
                emit!(&*z,if m==0{"av0"}else{"av1"},checkpoints);
            }
            phase("o");
            xt=Some(x);
            }

            unsafe{assert_eq!(ed_pass(projection,stream,if ix==31{front_skip(bridge)}else{ed_skip(bridge)}),0);}
            let first=rows[0].buf.r();let last=rows[2].buf.r();
            assert_eq!(first.part_stride,last.part_stride);
            unsafe{assert_eq!(dw_apply(projection,stream,first.base,last.base,first.part_stride as usize,0),0);}
            unsafe{assert_eq!(ee_handoff(bridge,stream,ee_result(projection)),0);}

            if creating{
                assert!(jobs[ix].is_null());
                let mut captured=std::ptr::null_mut::<c_void>();
                unsafe{
                    assert_eq!(cudaStreamEndCapture(stream,&mut captured),0);
                    assert!(!captured.is_null());
                    assert_eq!(cudaGraphGetNodes(captured,std::ptr::null_mut(),&mut nodes[ix]),0);
                    assert!(nodes[ix]>0);
                    assert_eq!(cudaGraphInstantiate(&mut jobs[ix],captured,0),0);
                    assert_eq!(cudaGraphDestroy(captured),0);
                    assert_eq!(cudaGraphLaunch(jobs[ix],stream),0);
                }
            }



                }
                let nf=if replaying{
                    edge_play!(1);
                    replay_scale
                }else{
                    unsafe{assert_eq!(cv_layer(bridge,stream,31),0);}
                    edge_begin!(creating);
                {
                    let gu=&lastgu;
                    let x=regs[0].as_mut().unwrap();x.meta=actual;x.buf.k=1;
                    ec_phase!("gu");if events_on{events[0].record(&ex.compute)?;}
                    let view=x.buf.w();
                    unsafe{assert_eq!(cv_run(bridge,stream,std::ptr::null(),view.part_stride,view.base),0);}
                    if events_on{events[1].record(&ex.compute)?;}

                    ec_phase!("mboot");
                    ec_lift!(&mut *x);
                    if rep==0&&taps{sample!(&*x,"first",marks);}
                    if events_on{events[2].record(&ex.compute)?;}
                    ec_phase!("mlp");
                    relabel(x,24)?;
                    if fold_ops{ops.t1_double(&ctx,&mut ex,&sh,x,None,6)?;}else{for _ in 0..6{assert!(ops.add_self_inplace(&ctx,&mut ex,&sh,x,false)?);}}
                    let hidx=polynomial!(gu,usize::MAX,gumask,fold_ops,fold_pair,fold_square);
                    let h=regs[hidx].as_ref().unwrap();
                    assert_eq!(h.top(ctx.shape)?,4);
                    if rep==0&&taps{sample!(h,"h",marks);}
                    if events_on{events[3].record(&ex.compute)?;}
                    ec_phase!("dq");
                    let source=h.buf.r();
                    y.meta=actual;y.buf.k=1;let view=y.buf.w();
                    assert_eq!(view.part_stride,source.part_stride);
                    unsafe{assert_eq!(cv_run(bridge,stream,source.base,view.part_stride,view.base),0);}
                    if events_on{events[4].record(&ex.compute)?;}
                    ec_phase!("qboot");
                    ec_lift!(&mut y);
                    if rep==0&&taps{sample!(&y,"second",marks);}
                    if events_on{events[5].record(&ex.compute)?;}
                    ec_phase!("norm");
                    std::mem::swap(regs[0].as_mut().unwrap(),&mut y);

                }
                let end=polynomial!(&compact,usize::MAX,finmask,fold_ops,fold_pair,fold_square);
                let checking=twins==2&&num==0;
                let ref_nf=if checking{Some(classify!(end))}else{None};
                let scale=twin_head!(end,checking);
                if let Some(v)=ref_nf{assert_eq!(v,scale);}
                edge_end!(creating,1);
                if creating{
                    assert_eq!(replay_scale,scale);
                    println!("edge nodes {edge_nodes:?}");
                }
                replay_scale=scale;scale
                };
                assert!(nf.is_finite()&&nf>1e12);
                if a_run{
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
                        {

        let t_row = Instant::now();
        (t_lift, t_fin, t_tfhe, t_ckks) = (0.0, 0.0, 0.0, 0.0);
        (n_lift, n_fin, n_pbs) = (0, 0, 0);
        let xs: f64 = if srv_mode { 2.0 } else { 1.0 }; // the vector registers hold xs u through stage B
        let xsl: u32 = if srv_mode { 1 } else { 0 };
        if srv_mode {
            // A (decoder): the head's complex pages (V2, V2 + 1: top 2, scale nfp, value = logit) declared as
            // u = logit / 64 through the shipped-order complex bootstrap; then X_2p = 2 Re, X_2p+1 = 2 Im
            for p in 0..2 {
                sync!();
                let t = Instant::now();
                let mut pm = CtMeta::new(lvl(2)?, 1).with_nf(nfp * USCALE);
                pm.slots = slots as u32;
                RM!(V2 + p).meta = pm;
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut a_ops, work: &mut a_work };
                let mut pcall = BtsCall::begin(StagedRef::StcFirst(&a_route), &cx, std::slice::from_ref(R!(V2 + p)), &r_page, CallOpts { prescaled: false, own_cf: false })?;
                pcall.run_to(&mut cx, one_r!(V2 + p), Phase::Done)?;
                cx.ops.realize(&ctx, cx.ex, &sh, one_r!(V2 + p))?;
                if a_prof { cx.ex.compute.sync()?; }
                t_lift += t.elapsed().as_secs_f64() * 1e3;
                n_lift += 1;
            }
            let t = Instant::now();
            for p in 0..2 {
                conjugate(&ctx, &mut ex, kc, &sh, &cj, R!(V2 + p), RM!(TA))?;
                a_ops.add(&ctx, &mut ex, &sh, one_r!(XV + 2 * p), &[R!(V2 + p)], &[R!(TA)])?;
                sub_r!(TB, TA, V2 + p);
                a_ops.mult_i(&ctx, &mut ex, &sh, one_r!(XV + 2 * p + 1), &[R!(TB)])?;
            }
            // the pad slots of the last quarter to xs PAD_U
            let (tp, nfx) = (topof!(XV + 3), R!(XV + 3).meta.nf);
            if pad_key != Some((tp, nfx.to_bits())) {
                let vals: Vec<Complex> = (0..slots).map(|i| Complex::new(if i >= V - 3 * slots { 2.0 * PAD_U } else { 0.0 }, 0.0)).collect();
                let plain = enc.encode_slots(&vals, slots, tp, Payload::Complex, nfx)?;
                let w: Vec<W> = plain.iter().flatten().map(|&i| i as W).collect();
                let rows_p: Vec<usize> = (0..=tp).collect();
                RM!(PTP).buf.upload_rows(&ex.compute, 0, 0, &rows_p, &w)?;
                forward(&ctx, &ex.compute, &mut RM!(PTP).buf, Span::Q { top: tp }, Parts::C0)?;
                pad_key = Some((tp, nfx.to_bits()));
            }
            let pm = PtMeta { level: lvl(tp)?, deg: 1, nf: nfx, tag: Default::default() };
            let pt = unsafe { Pt::from_raw(pm, R!(PTP).buf.r().base) };
            a_ops.add_pt_inplace(&ctx, &mut ex, &sh, one_r!(XV + 3), &[pt])?;
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
        } else {
            // A: entry lifts
            for q in 0..NQ {
                lift!(XV + q, &r_val);
            }
        }
        if debug {
            let got = decrypt_vec!(XV);
            let e = got.iter().zip(&u).map(|(a, b)| (a / xs - b).abs()).fold(0f64, f64::max);
            println!("[argmax]   entry lift: top {} err max {e:.3e} ({:.4} logits)", topof!(XV), e * USCALE);
        }
        // B: standardise
        extract!(XV, false, 16384.0 * xs);
        scalar_lut!(4);
        if debug {
            let (m, d) = decrypt_const!(Y);
            println!("[argmax]   mean: device {:.6} (dev {d:.2e}) vs {:.6} (err {:.4} logits)", m * a_gain / 2.0, mu, (m * a_gain / 2.0 - mu) * USCALE);
        }
        let t = Instant::now();
        dbl!(Y, (out_cf - bcf - 1 + xsl));
        for q in 0..NQ {
            subi!(XV + q, Y);
        }
        for q in 0..NQ {
            sqr!(V2 + q, XV + q);
            real!(V2 + q);
        }
        sync!();
        t_ckks += t.elapsed().as_secs_f64() * 1e3;
        extract!(V2, true, 512.0 * xs * xs);
        scalar_lut!(5);
        if debug {
            let (m, d) = decrypt_const!(Y);
            println!("[argmax]   inv std: device {:.5} (dev {d:.2e}) vs {:.5}", m * a_gain, f_g(var * V as f64 / 512.0));
        }
        // tau = 4 (d G) - c_tau  (G = f_g / 2 at gain 2: 0.25 / (hw sigma)); T1 = tau
        let t = Instant::now();
        for q in 0..NQ {
            mul!(T1, XV + q, Y);
            dbl!(T1, 2 + (out_cf - bcf - 1) - xsl);
            addc!(T1, -c_tau);
            // babies and giants
            sqr!(T2, T1);
            dbl!(T2, 1);
            addc!(T2, -1.0);
            mul!(T3, T1, T2);
            dbl!(T3, 1);
            subi!(T3, T1);
            sqr!(T4, T2);
            dbl!(T4, 1);
            addc!(T4, -1.0);
            sqr!(T8, T4);
            dbl!(T8, 1);
            addc!(T8, -1.0);
            sqr!(T16, T8);
            dbl!(T16, 1);
            addc!(T16, -1.0);
            let (q16, r16) = cheb_div(&spc, 16);
            let (q8, r8) = cheb_div(&r16, 8);
            let (q8a, q8b) = cheb_div(&q8, 4);
            let (r8a, r8b) = cheb_div(&r8, 4);
            macro_rules! lin {
                ($o:expr, $c:expr) => {{
                    let c: &Vec<f64> = &$c;
                    let g = |i: usize| c.get(i).copied().unwrap_or(0.0);
                    a_ops.mult_scalar(&ctx, &mut ex, &sh, one_r!($o), &[R!(T1)], &[Complex::new(g(1), 0.0)])?;
                    for (i, t) in [(2usize, T2), (3, T3)] {
                        if g(i) != 0.0 {
                            a_ops.mult_scalar(&ctx, &mut ex, &sh, one_r!(TS), &[R!(t)], &[Complex::new(g(i), 0.0)])?;
                            addi!($o, TS);
                        }
                    }
                    addc!($o, g(0));
                }};
            }
            lin!(TA, q8a);
            mul!(TB, TA, T4);
            lin!(TA, q8b);
            addi!(TB, TA);
            mul!(TC, TB, T8);
            lin!(TA, r8a);
            mul!(TB, TA, T4);
            lin!(TA, r8b);
            addi!(TB, TA);
            addi!(TC, TB);
            lin!(TA, q16);
            mul!(TB, TA, T16);
            addi!(TC, TB);
            sqr!(XV + q, TC);
            real!(XV + q);
        }
        sync!();
        t_ckks += t.elapsed().as_secs_f64() * 1e3;
        let mut model: Vec<f64> = Vec::new();
        if debug {
            let got = decrypt_vec!(XV);
            let sd = var.sqrt();
            model = u.iter().map(|&v| {
                let tau = (v - mu) / sd / hw - c_tau;
                let r = cheb_eval(&spc, tau);
                r * r
            }).collect();
            let e = got.iter().zip(&model).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
            let s1: f64 = got.iter().sum();
            let s2: f64 = got.iter().map(|v| v * v).sum();
            let mx = got.iter().cloned().fold(0f64, f64::max);
            println!("[argmax]   softplus^2: top {} deg {}; max |dev - plain model (exact mean/std)| {e:.3e}; sum {s1:.4} (model {:.4}) sum sq {s2:.5} max {mx:.4} p[top1] {:.5} p[top2] {:.5}", topof!(XV), R!(XV).meta.deg, model.iter().sum::<f64>(), got[i1], got[i2]);
        }
        // D: normalised squarings
        for r in 0..nrounds {
            if levels_left(topof!(XV)) < 2 {
                let t = Instant::now();
                for q in 0..NQ {
                    a_ops.drop_to_level(&sh, one_r!(XV + q), lvl(4)?);
                }
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                for q in 0..NQ {
                    lift!(XV + q, &r_p);
                }
                if debug {
                    println!("[argmax]   re-lift before round {r}: top {} nf 2^{:.2}", topof!(XV), R!(XV).meta.nf.log2());
                }
            }
            let t = Instant::now();
            for q in 0..NQ {
                sqr!(V2 + q, XV + q);
                real!(V2 + q);
            }
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
            // theta = S2 / R_v, m = 4 theta: range R_v / 4; R_v = 32 in round 0 (5 doublings), 2 afterwards (6)
            let (rv, nd) = (8.0, 6);
            let s2_true = if debug {
                let g = decrypt_vec!(V2);
                g.iter().sum::<f64>()
            } else {
                0.0
            };
            let k = if r < a_rdirect {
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
            };
            if debug {
                let (cm, cd) = decrypt_const!(CC);
                let got = decrypt_vec!(XV);
                let s1: f64 = got.iter().sum();
                let mx = got.iter().cloned().fold(f64::MIN, f64::max);
                let mn = got.iter().cloned().fold(f64::MAX, f64::min);
                let am = got.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                println!("[argmax]   round {r}: S2 {s2_true:.4e} (theta {:.4e}) k {k} scale {cm:.4} (dev {cd:.2e}; ideal 2^(k/2) x {} = {:.4}); sum {s1:.4} max {mx:.4} min {mn:.2e} argmax {am} p[top1] {:.5} p[top2] {:.5}; top {}", s2_true / rv, 0.474, 2f64.powf(k / 2.0) * 0.4743, got[i1], got[i2], topof!(XV));
            }
        }
        sync!();
        let t_ad = t_row.elapsed().as_secs_f64() * 1e3;
        let mut sel_nf_dev = 0f64;
        let (lift_ad, fin_ad, tfhe_ad, ckks_ad) = (t_lift, t_fin, t_tfhe, t_ckks);
        if stage_e {
            // E: tie-safe discrete descent. Levels 1-3: 32 classes each on v = sum_q X_q (coefficient-index bits
            // 14..10, 9..5, 4..0); then the quarter by a 4-way tournament; one-hot = U_q x D1 D2 D3.
            if levels_left(topof!(XV)) < 5 {
                for q in 0..NQ {
                    a_ops.drop_to_level(&sh, one_r!(XV + q), lvl(4)?);
                }
                for q in 0..NQ {
                    lift!(XV + q, &r_p);
                }
            }
            let dbg_x: Vec<f64> = if debug { decrypt_vec!(XV) } else { Vec::new() };
            let t = Instant::now();
            a_ops.add(&ctx, &mut ex, &sh, one_r!(T2), &[R!(XV)], &[R!(XV + 1)])?;
            addi!(T2, XV + 2);
            addi!(T2, XV + 3);
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
            let lw = nl + 1;
            let mut sel_true = [0usize; 3];
            for l in 0..3usize {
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
                }
                // class sums: the split of v times the class polynomial, 32 coefficients to bootstrap-input rows
                let t = Instant::now();
                a_ops.realize_to(&ctx, &mut ex, &sh, RM!(T3), R!(T2))?;
                a_ops.drop_to_level(&sh, one_r!(T3), lvl(4)?);
                stc!(T3);
                let pm = PtMeta { level: R!(T3).meta.level, deg: 1, nf: 1.0, tag: Default::default() };
                let pt = unsafe { Pt::from_raw(pm, R!(PTG + l).buf.r().base) };
                a_ops.mult_pt_exact(&ctx, &mut ex, RM!(T4), R!(T3), &pt)?;
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                ts.native_extract(&ctx, &ex.compute, &blt.inner, RM!(T4), pp(o_e[l]), 32, d_x.vptr_mut(), false)?;
                // T = sum of the classes; f: 8 m_c - T >= 0 (share >= 1/8), g: 8 m_c - 5 T >= 0 (share >= 5/8)
                // v is renormalised to total ~0.8 (native 1.2): f: m_c >= 0.06 (share >= 1/20), g: m_c >= 0.85 (share >= 0.7)
                let _ = (&d_xa, &d_xb, &o_f32);
                if a_mlut {
                    let w1 = (d_w.vptr_mut() as *mut u32).wrapping_add(32 * a_row) as *mut c_void;
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.50))?;
                    ts.lwe_pbs(&ctx, &ex.compute, 32, tvp(7), &[off_uf, off_uf], &[d_w.vptr_mut(), w1])?;
                } else {
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 0, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.06))?;
                    ts.lwe_lin_c(&ctx, &ex.compute, std::ptr::null_mut(), 32, d_x.vptr(), d_x.vptr(), ip(o_ct), 32, 1, 0, p0 - natv(0.85))?;
                    ts.lwe_pbs(&ctx, &ex.compute, 64, tvp(8), &[off_uf], &[d_w.vptr_mut()])?;
                }
                // prefix-any of f inside groups of 8 (exclusive), any-f of each group
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_w.vptr(), d_w.vptr(), ip(o_pp[0]), 32, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_p.vptr(), ip(o_pp[1]), 32, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_q.vptr(), d_q.vptr(), ip(o_pp[2]), 32, 1, 1)?;
                ts.native_lin_c(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_p.vptr(), ip(o_r2), 36, 1, 0, p0 - natv(UF / 2.0))?;
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 36, tvp(8), &[off_uf], &[d_e.vptr_mut()])?;
                // G = sum g
                let (mut src, mut dst) = (d_f.vptr_mut(), d_g.vptr_mut());
                ts.native_lin(&ctx, &ex.compute, src, d_w.vptr(), d_w.vptr(), ip(o_g32), 16, 1, 1)?;
                for &(o, c) in &o_f32[1..] {
                    ts.native_lin(&ctx, &ex.compute, dst, src as *const c_void, src as *const c_void, ip(o), c, 1, 1)?;
                    std::mem::swap(&mut src, &mut dst);
                }
                let gsum = src as *const c_void;
                // E_g = any-f groups before g (rows E_1..E_3 in d_k)
                ts.native_lin(&ctx, &ex.compute, d_h.vptr_mut(), d_e.vptr(), d_e.vptr(), ip(o_ea), 3, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_k.vptr_mut(), d_h.vptr(), d_e.vptr(), ip(o_eb), 3, 1, 1)?;
                // score_c = 12 g_c + f_c - w_c - E_c - 6 G - 1/2 ; row 32: 1/2 - sum A (no f anywhere -> class 0)
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_w.vptr(), d_w.vptr(), ip(o_s1), 32, 12, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_e.vptr(), ip(o_s2), 32, 1, p0 - 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_q.vptr(), d_k.vptr(), ip(o_s3), 32, 1, p0 - 1)?;
                ts.native_lin_c(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), gsum, ip(o_s4), 32, 1, p0 - 6, p0 - natv(UF / 2.0))?;
                let zrow = (d_q.vptr_mut() as *mut u32).wrapping_add(32 * a_row) as *mut c_void;
                ts.native_lin_c(&ctx, &ex.compute, zrow, d_k.vptr(), d_e.vptr(), ip(o_z), 1, p0 - 1, p0 - 1, natv(UF / 2.0))?;
                ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 33, tvp(9), &[0], &[d_o.vptr_mut()])?;
                ts.native_lin(&ctx, &ex.compute, d_h.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_dz), 32, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_h.vptr(), d_h.vptr(), ip(o_b0), 40, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_p.vptr(), ip(o_b1), 20, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_q.vptr(), d_q.vptr(), ip(o_b2), 10, 1, 1)?;
                let bdst = (d_bits.vptr_mut() as *mut u32).wrapping_add(5 * l * a_row) as *mut c_void;
                ts.native_lin(&ctx, &ex.compute, bdst, d_p.vptr(), d_p.vptr(), ip(o_b3), 5, 1, 1)?;
                ts.native_lin(&ctx, &ex.compute, d_s.vptr_mut(), d_h.vptr(), d_h.vptr(), ip(o_c32), 1024, 1, 0)?;
                ts.native_store(&ctx, &ex.compute, &blt.inner, d_s.vptr(), pp(o_st[l]), 1024, 32, RM!(Y))?;
                sync!();
                t_tfhe += t.elapsed().as_secs_f64() * 1e3;
                n_pbs += 3;
                if debug {
                    // plain class masses of the current v against the device's flags
                    let v: Vec<f64> = dec.decrypt_slots(&ctx, &ex.compute, &enc, R!(T2), Payload::Complex, Which::Dense)?[0].iter().map(|c| c.re).collect();
                    let mut mass = [0f64; 32];
                    for (i, &x) in v.iter().enumerate() {
                        let k = coef_of(i);
                        let c = match l { 0 => k >> 10, 1 => (k >> 5) & 31, _ => k & 31 };
                        mass[c] += x;
                    }
                    let tt: f64 = mass.iter().sum();
                    let fl = decrypt_nat(&d_w.download_range(&ex.compute, 0, 64 * a_row)?, 64);
                    let f: String = fl[..32].iter().map(|&v| if v > UF / 2.0 { '1' } else { '0' }).collect();
                    let g: String = fl[32..].iter().map(|&v| if v > UF / 2.0 { '1' } else { '0' }).collect();
                    let wf = decrypt_nat(&d_e.download_range(&ex.compute, 0, 36 * a_row)?, 36);
                    let w: String = wf.iter().map(|&v| if v > UF / 2.0 { '1' } else { '0' }).collect();
                    let best = (0..32).max_by(|&a, &b| mass[a].total_cmp(&mass[b])).unwrap();
                    {
                        let lw = nl + 1;
                        let xs = d_x.download_range(&ex.compute, 0, 32 * lw)?;
                        let ph = |w: &[u32]| -> f64 {
                            let l = Lwe { a: w[..nl].iter().map(|&x| x as u64).collect(), b: w[nl] as u64 };
                            centered(l.phase(&s_lwe, p0), p0) as f64 * 4.0 / p0 as f64
                        };
                        let m: Vec<f64> = (0..32).map(|r| ph(&xs[r * lw..(r + 1) * lw])).collect();
                        let tn: f64 = m.iter().sum();
                        let top: Vec<String> = (0..32).filter(|&c| m[c].abs() > 0.02 * tn.abs()).map(|c| format!("{c}:{:.4}", m[c])).collect();
                        println!("[argmax]   E level {l}: native class sums total {tn:.4} (v total {tt:.4}); nonzero {top:?}");
                    }
                    let fdev = fl.iter().map(|&v| (v - if v > UF / 2.0 { UF } else { 0.0 }).abs()).fold(0f64, f64::max);
                    println!("[argmax]   E level {l}: T {tt:.4} max class {best} share {:.4}; f {f} g {g} w|A {w} (flag dev {fdev:.1e})", mass[best] / tt);
                    sel_true[l] = best;
                }
                finish_opt!(l == 2);
                let t = Instant::now();
                dbl!(Y, (out_cf - bcf));
                if debug {
                    let d: Vec<f64> = dec.decrypt_slots(&ctx, &ex.compute, &enc, R!(Y), Payload::Complex, Which::Dense)?[0].iter().map(|c| c.re).collect();
                    let on = d.iter().filter(|&&x| x > 0.5).count();
                    let dev = d.iter().map(|&x| (x - if x > 0.5 { 1.0 } else { 0.0 }).abs()).fold(0f64, f64::max);
                    let cls: BTreeSet<usize> = d.iter().enumerate().filter(|(_, &x)| x > 0.5).map(|(i, _)| { let k = coef_of(i); match l { 0 => k >> 10, 1 => (k >> 5) & 31, _ => k & 31 } }).collect();
                    println!("[argmax]   E level {l}: mask on {on} slots, classes {cls:?} (plain max class {}), raw dev {dev:.2e}, top {}", sel_true[l], topof!(Y));
                }
                // v <- v D (raw mask), W <- W polish(polish(D))
                if l < 2 {
                    mul!(TA, T2, Y);
                    real!(TA);
                    std::mem::swap(RM!(T2), RM!(TA));
                }
                polish!(CC, Y);
                polish!(Y, CC);
                if l == 0 {
                    std::mem::swap(RM!(T8), RM!(Y));
                } else {
                    mul!(TA, T8, Y);
                    real!(TA);
                    std::mem::swap(RM!(T8), RM!(TA));
                }
                sync!();
                t_ckks += t.elapsed().as_secs_f64() * 1e3;
            }
            // quarter: Q_q = X_q W; tournament on the six differences (three pair reads), two LUT rounds
            let t = Instant::now();
            for q in 0..NQ {
                mul!(V2 + q, XV + q, T8);
                real!(V2 + q);
            }
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
            let qm: Vec<f64> = if debug { { let mut o = Vec::new(); for q in 0..NQ { let g = dec.decrypt_slots(&ctx, &ex.compute, &enc, R!(V2 + q), Payload::Complex, Which::Dense)?; o.push(g[0].iter().map(|c| c.re).sum::<f64>()); } o } } else { Vec::new() };
            for (pi, (a, b, c, d)) in [(0usize, 1usize, 2usize, 3usize), (0, 2, 0, 3), (1, 2, 1, 3)].into_iter().enumerate() {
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
            }
            let t = Instant::now();
            ts.native_lin(&ctx, &ex.compute, d_p.vptr_mut(), d_w.vptr(), d_w.vptr(), ip(o_m1), 4, 4, 2)?;
            ts.native_lin_c(&ctx, &ex.compute, d_q.vptr_mut(), d_p.vptr(), d_w.vptr(), ip(o_m2), 4, 1, 1, p0 - natv(3.5 * UQ))?;
            ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 4, tvp(11), &[0], &[d_e.vptr_mut()])?;
            // u_0 = D01 and t_a; u_1 = not D01 and t_b; u_2 = D23 and not t_c; u_3 = not D23 and not t_d
            for (q, (ca, cb, c)) in [(1u64, 1u64, p0 - natv(1.5 * UQ)), (p0 - 1, 1, p0 - natv(0.5 * UQ)), (1, p0 - 1, p0 - natv(0.5 * UQ)), (p0 - 1, p0 - 1, natv(0.5 * UQ))].into_iter().enumerate() {
                let dst = (d_q.vptr_mut() as *mut u32).wrapping_add(q * a_row) as *mut c_void;
                let tb = (ip(o_uq) as *const u32).wrapping_add(2 * q) as *const c_void;
                ts.native_lin_c(&ctx, &ex.compute, dst, d_w.vptr(), d_e.vptr(), tb, 1, ca, cb, c)?;
            }
            ts.native_pbs(&ctx, &ex.compute, &blt.inner, d_q.vptr(), 4, tvp(9), &[0], &[d_o.vptr_mut()])?;
            let qdst = (d_bits.vptr_mut() as *mut u32).wrapping_add(15 * a_row) as *mut c_void;
            ts.native_lin(&ctx, &ex.compute, qdst, d_o.vptr(), d_o.vptr(), ip(o_qb), 2, 1, 1)?;
            ts.native_lin(&ctx, &ex.compute, d_r.vptr_mut(), d_o.vptr(), d_o.vptr(), ip(o_c16), 64, 1, 0)?;
            ts.native_store(&ctx, &ex.compute, &blt.inner, d_r.vptr(), pp(o_u), 64, 512, RM!(Y))?;
            sync!();
            t_tfhe += t.elapsed().as_secs_f64() * 1e3;
            n_pbs += 2;
            if debug {
                let fl = decrypt_nat(&d_w.download_range(&ex.compute, 0, 6 * a_row)?, 6);
                let mx = decrypt_nat(&d_e.download_range(&ex.compute, 0, 4 * a_row)?, 4);
                println!("[argmax]   E quarter: masses {:?}; D01 D23 D02 D03 D12 D13 = {:?}; mux {:?}", qm.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>(), fl.iter().map(|v| (v / UQ * 100.0).round() / 100.0).collect::<Vec<_>>(), mx.iter().map(|v| (v / UQ * 100.0).round() / 100.0).collect::<Vec<_>>());
            }
            finish_opt!(true);
            let t = Instant::now();
            dbl!(Y, (out_cf - bcf));
            polish!(CC, Y);
            polish!(Y, CC);
            let tu = topof!(Y);
            if mask_top != Some(tu) {
                let nfm = ctx.scale.sf(tu as i32)?;
                let rows_m: Vec<usize> = (0..=tu).collect();
                for q in 0..NQ {
                    let vals: Vec<Complex> = (0..slots).map(|i| Complex::new(if coef_of(i) >> 13 == q { 1.0 } else { 0.0 }, 0.0)).collect();
                    let plain = enc.encode_slots(&vals, slots, tu, Payload::Complex, nfm)?;
                    let w: Vec<W> = plain.iter().flatten().map(|&i| i as W).collect();
                    RM!(PTM + q).buf.upload_rows(&ex.compute, 0, 0, &rows_m, &w)?;
                    forward(&ctx, &ex.compute, &mut RM!(PTM + q).buf, Span::Q { top: tu }, Parts::C0)?;
                }
                mask_top = Some(tu);
                sync!();
            }
            let t = Instant::now();
            let nfm = ctx.scale.sf(tu as i32)?;
            for q in 0..NQ {
                let pm = PtMeta { level: lvl(tu)?, deg: 1, nf: nfm, tag: Default::default() };
                let pt = unsafe { Pt::from_raw(pm, R!(PTM + q).buf.r().base) };
                a_ops.mult_pt(&ctx, &mut ex, &sh, one_r!(TB), &[R!(Y)], &[pt])?;
                real!(TB);
                rotl!(TC, TB, 1);
                addi!(TB, TC);
                rotl!(TC, TB, 2);
                addi!(TB, TC);
                mul!(E0 + q, TB, T8);
                real!(E0 + q);
            }
            // the next step's selector pages P_p = e_2p + i e_2p+1 at top 4 with the client's selector scale 2^43
            // (registers V2, V2 + 1): the scalar is encoded at sf(5) and the rescale drops q5, sf(5)^2 / q5 = sf(4)
            for p in 0..2 {
                a_ops.mult_i(&ctx, &mut ex, &sh, one_r!(TA), &[R!(E0 + 2 * p + 1)])?;
                a_ops.add(&ctx, &mut ex, &sh, one_r!(V2 + p), &[R!(E0 + 2 * p)], &[R!(TA)])?;
                a_ops.drop_to_level(&sh, one_r!(V2 + p), lvl(5)?);
                let c = ctx.scale.sf(5)? / R!(V2 + p).meta.nf * (2f64.powi(43) / ctx.scale.sf(4)?);
                a_ops.mult_scalar_inplace(&ctx, &mut ex, &sh, one_r!(V2 + p), &[Complex::new(c, 0.0)])?;
                real!(V2 + p);
                if topof!(V2 + p) != 4 {
                    return Err("selector page off top 4".into());
                }
                sel_nf_dev = sel_nf_dev.max((R!(V2 + p).meta.nf / ctx.scale.sf(4)? * (ctx.scale.sf(4)? / 2f64.powi(43)) - 1.0).abs());
            }
            sync!();
            t_ckks += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_all = t_row.elapsed().as_secs_f64() * 1e3;
        
                    }
                        ts.native_ks_out(&ctx,&ex.compute,&blt.inner,d_bits.vptr(),17)?;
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
                    if ni_arg_ms.len()<=3||ni_arg_ms.len()%16==0{println!("[ni] argmax {} at length {length}: {:.1} ms (mode={} lifts {t_lift:.1} ({n_lift}) + finishes {t_fin:.1} ({n_fin}) + tfhe {t_tfhe:.1} + ckks {t_ckks:.1})",ni_arg_ms.len(),ni_arg_ms.last().unwrap(),if arg_replay{"graph"}else if arg_cap{"capture"}else{"eager"});}
                }
                done.record(&ex.compute)?;
                let info_timer=Instant::now();
                unsafe{assert_eq!(ee_info(room.as_mut_ptr()),0);}
                let info_ns=info_timer.elapsed().as_nanos();
                done.sync()?;
                let gpu_ms=wall.elapsed_ms(&done)? as f64;
                let server_ms=cpu.elapsed().as_secs_f64()*1000.;
                let flag=if creating{1u64}else if replaying{2}else{0};
                let hdr=[nf.to_bits(),gpu_ms.to_bits(),(room[1]-room[0])as u64,flag,server_ms.to_bits()];
                let reply_timer=Instant::now();
                if ni{
                    ni_hdrs.push(hdr);
                    if a_run && ni_mode!=2{ni_out.extend_from_slice(answer);}
                }else{wire.write_all(bytes(&hdr))?;wire.write_all(bytes(answer))?;}
                let reply_ns=reply_timer.elapsed().as_nanos();
                println!("t1 reply_ns {num} {length} {info_ns} {reply_ns}");
                num+=1;
                assert_eq!(row_updates,32*num);assert_eq!(position_updates,num);
                if j<4||length%16==0{println!("n {length} graph {flag} gpu {gpu_ms:.3} wall {server_ms:.3} bytes {}",room[1]-room[0]);}
            }
            if ni{
                println!("[ni] trial {trial}: {} decoder steps, {} encrypted argmaxes in {:.3} s (mean argmax {:.1} ms); transcript {} B down",ni_hdrs.len(),ni_arg_ms.len(),trial_t.elapsed().as_secs_f64(),ni_arg_ms.iter().sum::<f64>()/ni_arg_ms.len().max(1) as f64,ni_hdrs.len()*40+ni_out.len()*4+8);
                wire.write_all(&(ni_hdrs.len() as u64).to_le_bytes())?;
                wire.write_all(bytes(&ni_hdrs[..]))?;
                wire.write_all(bytes(&ni_out[..]))?;
            }
        }
        let count=if ni{done_steps as u64}else{(trials*samples)as u64};
        wire.write_all(&count.to_le_bytes())?;
        unsafe extern "C"{fn t1em_resident_count(k:i32)->u64;}
        let resident=(0..9).map(|k|unsafe{t1em_resident_count(k)}).collect::<Vec<_>>();
        println!("resident {resident:?}");
        let state=json!({"basis_calls_words":pc_gpu::bconv::t1_basis_counts(),"edge_nodes":edge_nodes,"edge_replays":edge_replays,"resident":resident,"steps":num,"requests":count,"graph_nodes":nodes,"position_updates":position_updates,"row_updates":row_updates,"graph_launches":launches,"used_B":room[1]-room[0]});
        std::fs::write("end.json",state.to_string())?;
    }
    unsafe{assert_eq!(ft_end(ft_handle),0);}
    Ok(())
}

// Only consume an instruction when its value has one use in this region.
// A read precedes the same instruction's write in the register file.
fn t1_dead(code:&[Op],reg:usize)->bool {
    for op in code {
        if op.read.contains(&reg) {return false;}
        if op.write==reg {return true;}
    }
    true
}
fn t1_run(code:&[Op],retag:usize,first:usize)->usize {
    let op=&code[first];
    if op.name!="add" || op.offset!=0. || op.read.len()!=2 || op.read[0]!=op.read[1] {return 0;}
    let mut stop=first+1;
    while stop<code.len() && stop!=retag && stop-first<12 {
        let b=&code[stop];
        let r=code[stop-1].write;
        if b.name!="add" || b.offset!=0. || b.top!=op.top || b.read!=[r,r] || !t1_dead(&code[stop+1..],r) {break;}
        stop+=1;
    }
    stop-first
}
fn t1_rotadd(code:&[Op],retag:usize,first:usize)->bool {
    let op=&code[first];
    if op.name!="rot" || op.offset!=0. || first+1>=code.len() || first+1==retag {return false;}
    let b=&code[first+1];
    b.name=="add" && b.offset==0. && b.top==op.top && b.read==[op.read[0],op.write]
        && b.write!=op.read[0] && t1_dead(&code[first+2..],op.write)
}

/// c = q T_g + r in the Chebyshev basis (deg c < 2g).
fn cheb_div(c: &[f64], g: usize) -> (Vec<f64>, Vec<f64>) {
    let d = c.len() - 1;
    let mut r = c[..g.min(c.len())].to_vec();
    r.resize(g, 0.0);
    if d < g {
        return (vec![0.0], r);
    }
    let mut q = vec![0.0; d - g + 1];
    for k in (g + 1..=d).rev() {
        q[k - g] += 2.0 * c[k];
        r[2 * g - k] -= c[k];
    }
    q[0] += c[g];
    (q, r)
}

fn cheb_eval(c: &[f64], x: f64) -> f64 {
    let (mut b1, mut b2) = (0.0, 0.0);
    for &ck in c.iter().skip(1).rev() {
        let t = 2.0 * x * b1 - b2 + ck;
        b2 = b1;
        b1 = t;
    }
    x * b1 - b2 + c[0]
}

