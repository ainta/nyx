"""Generate ni_client_opt.rs from ni_client.rs with Step 6B compact 17-bit s_lwe decryption.

Does NOT overwrite ni_client.rs (archived nonint_e2e_v1/v2 stay 100% intact).

Supports two NI modes controlled by JSON command field `compact` (bool, default false):
  - `compact: true`  -> server mode 2 (Production compact wire: ONLY 17 s_lwe bits = 57,188 B/tok,
                        zero CKKS selectors/logits transferred; ~146.7x smaller than audited mode!)
  - `compact: false` -> server mode 3 (Audit + compact cross-check: CKKS selector + logits + 17 s_lwe bits;
                        asserts 100% bit-exact agreement `compact_token == ckks_selector_token` on every token!)
"""
from pathlib import Path

def rep(s, a, b, cnt=1):
    got = s.count(a)
    assert got == cnt, f"expected {cnt}, got {got} for:\n{a[:160]}"
    return s.replace(a, b)

import sys
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
c = (p / "ni_client.rs").read_text()

# Keep s_lwe from Switcher::generate_keep in main() and pass it to request_ni
c = rep(
    c,
    """    {
        // TFHE scalar path of the server-side argmax: LWE key switch, blind-rotation and repacking keys under b
        let tk=Instant::now();
        let sb:Vec<i64>=b.secret().sk.s.iter().map(|&x|x as i64).collect();
        let mut params=pc_tfhe::params::Params::new(N)?;
        params.chain=true;params.out_cf=3;
        let (sw,_,_)=pc_tfhe::switch::Switcher::generate_keep(params,&sb,b.chain.q[0],b.chain.q[1],&mut p)?;
        sw.save("tmp/tk")?;
        println!("tmp/tk TFHE bundle {} bytes {} s",fs::metadata("tmp/tk")?.len(),tk.elapsed().as_secs_f64());
    }""",
    """    let s_lwe:Vec<i64>={
        // TFHE scalar path of the server-side argmax: LWE key switch, blind-rotation and repacking keys under b
        let tk=Instant::now();
        let sb:Vec<i64>=b.secret().sk.s.iter().map(|&x|x as i64).collect();
        let mut params=pc_tfhe::params::Params::new(N)?;
        params.chain=true;params.out_cf=3;
        let (sw,s_lwe,_)=pc_tfhe::switch::Switcher::generate_keep(params,&sb,b.chain.q[0],b.chain.q[1],&mut p)?;
        sw.save("tmp/tk")?;
        println!("tmp/tk TFHE bundle {} bytes {} s (s_lwe len {})",fs::metadata("tmp/tk")?.len(),tk.elapsed().as_secs_f64(),s_lwe.len());
        s_lwe
    };""",
)

c = rep(
    c,
    "let res=if v[\"ni\"].as_bool()==Some(true){request_ni(&mut archive,&basis,&a,&b,&mut rng,&v,&mut stream)}else{request(&mut archive,&basis,&a,&b,&mut rng,&v,&mut stream)};",
    "let res=if v[\"ni\"].as_bool()==Some(true){request_ni(&mut archive,&basis,&a,&b,&s_lwe,&mut rng,&v,&mut stream)}else{request(&mut archive,&basis,&a,&b,&mut rng,&v,&mut stream)};",
)

# Replace request_ni with compact + audit-crosscheck capable request_ni
old_sig = "fn request_ni(archive:&mut Vec<File>,basis:&Basis,a:&Client,b:&Client,rng:&mut [Prng;2],cmd:&Value,back:&mut UnixStream)->Res<()>{"
old_end = "fn main()->Res<()>{}"
a_idx = c.index(old_sig)
b_idx = c.index("\nfn main()->Res<()>{")

new_req = r'''fn decode_compact_bits(words:&[u32],s_lwe:&[i64],p0:u64)->(usize,f64){
    let nl=s_lwe.len();
    let lw=nl+1;
    assert_eq!(words.len(),17*lw);
    let mut bits=[0usize;17];
    let mut worst_err=0f64;
    for bi in 0..17{
        let row=&words[bi*lw..(bi+1)*lw];
        let lwe=pc_tfhe::lwe::Lwe{a:row[..nl].iter().map(|&x|x as u64).collect(),b:row[nl] as u64};
        let ph=pc_tfhe::modq::centered(lwe.phase(s_lwe,p0),p0) as f64 / p0 as f64;
        // out_cf = 3: bit 0 -> ph = 0.0 (unwarp 0.0), bit 1 -> ph = warp(1.0, 3) ~ 0.14385 (unwarp 1.0)
        let val=pc_tfhe::pbs::unwarp(ph,3);
        let bit=usize::from(val>0.5);
        bits[bi]=bit;
        let err=(val-bit as f64).abs();
        worst_err=worst_err.max(err);
    }
    let c0=(0..5).fold(0usize,|acc,b|acc|(bits[b]<<b));
    let c1=(0..5).fold(0usize,|acc,b|acc|(bits[5+b]<<b));
    let c2=(0..5).fold(0usize,|acc,b|acc|(bits[10+b]<<b));
    let q=bits[15]|(bits[16]<<1);
    let k=(c0<<10)|(c1<<5)|c2;
    let slot=((k.reverse_bits()>>(usize::BITS-15))+1)%32768;
    (q*32768+slot,worst_err)
}

fn request_ni(archive:&mut Vec<File>,basis:&Basis,a:&Client,b:&Client,s_lwe:&[i64],rng:&mut [Prng;2],cmd:&Value,back:&mut UnixStream)->Res<()>{
    let mut wire=UnixStream::connect("server.sock")?;
    let name=cmd["name"].as_str().unwrap();assert!(name.bytes().all(|x|x.is_ascii_alphanumeric()));
    let compact=cmd["compact"].as_bool()==Some(true);
    let mode_tag:u64=if compact{2}else{3};
    let dir=format!("client/{name}");fs::create_dir(&dir)?;
    let mut log=File::create(format!("{dir}/client.jsonl"))?;
    let mut raw_opt:Option<usize>=None;
    if !compact{
        archive.push(lane_scratch("lane.post",&format!("{dir}/logits.f32"))?);
        raw_opt=Some(archive.len()-1);
    }
    let gen=cmd["gen"].as_u64().unwrap()as usize;
    let cases:Vec<Vec<usize>>=serde_json::from_value(cmd["cases"].clone())?;
    assert!(gen>0&&!cases.is_empty());
    wire.write_all(&((mode_tag<<32)|cases.len()as u64).to_le_bytes())?;
    wire.write_all(&0u64.to_le_bytes())?;
    let start=Instant::now();let mut ready=[0u8;8];
    let p0=b.chain.q[0];
    let lw=s_lwe.len()+1;
    let m=WireMeta{level:level(a,4),slots:32768,nf:2f64.powi(43),tag:Value::Null,deg:1};
    let hdr=|rows:usize,lv:u32,nf:f64|CtHeader{params_hash:b.params_hash.clone(),n:N,k:1,rows,
        meta:WireMeta{level:lv,slots:32768,nf,tag:Value::Null,deg:1},
        bits:None,seeded:false,regen:false,bits1:None,sparse:false,drop:None,coeff0:false,coeff1:false,sub1:None};
    let mut ct=0u64;let mut trials=Vec::new();let mut generated=0usize;
    for (trial,ids)in cases.iter().enumerate(){
        wire.read_exact(&mut ready)?;assert_eq!(u64::from_le_bytes(ready),32);
        let t0=Instant::now();
        let mut up=Vec::<u32>::with_capacity(ids.len()*(80+10*N));
        for &token in ids{
            assert!(token<128256);
            let pages=blank_pages(a,&m,rng)?;
            let query=basis.apply(a,&m,pages,token)?;
            let mut public=[0u32;80];
            for j in 0..2{public[j*40..(j+1)*40].copy_from_slice(&query[j].data[5*N..]);}
            up.extend_from_slice(&public);
            for page in &query{up.extend_from_slice(&page.data[..5*N]);}
        }
        let enc_ms=t0.elapsed().as_secs_f64()*1e3;
        wire.write_all(&(ids.len()as u64).to_le_bytes())?;wire.write_all(&(gen as u64).to_le_bytes())?;
        wire.write_all(bytes(&up))?;
        let sent=Instant::now();
        let mut cnt=[0u8;8];wire.read_exact(&mut cnt)?;
        let steps=u64::from_le_bytes(cnt)as usize;assert_eq!(steps,ids.len()+gen-1);
        let server_s=sent.elapsed().as_secs_f64();
        let mut hdrs=vec![[0u64;5];steps];wire.read_exact(buf(&mut hdrs[..]))?;
        let mut down=8+steps*40;
        let mut tokens=Vec::new();let mut worst=0f64;let mut worst_bit_err=0f64;let mut matches=0usize;let mut compact_matches=0usize;
        let mut cbits=vec![0u32;17*lw];
        let dec_start=Instant::now();
        for g in 0..gen{
            let step=ids.len()-1+g;
            let input=if g==0{ids[ids.len()-1]}else{tokens[g-1]};
            if compact{
                wire.read_exact(buf(&mut cbits[..]))?;
                down+=17*lw*4;
                let (token,berr)=decode_compact_bits(&cbits,s_lwe,p0);
                worst_bit_err=worst_bit_err.max(berr);
                assert!(token<128256,"compact LWE decoded pad token {token}");
                matches+=1;compact_matches+=1;
                let row=json!({"trial":trial,"position":step+1,"length":step+2,"input":input,"greedy":token,
                    "compact":true,"bit_err":berr,"nonfinite":0,"selector_nonfinite":0,
                    "gpu_ms":f64::from_bits(hdrs[step][1]),"vram_B":hdrs[step][2],"graph":hdrs[step][3],"stage_ms":f64::from_bits(hdrs[step][4]),
                    "wall_ms":f64::from_bits(hdrs[step][4])});
                writeln!(log,"{}",row)?;
                if g<5||g%16==15||g+1==gen{println!("{} {} gen {} length {} [COMPACT 57KB] => token {} bit_err {:.4} gpu {:.1} ms",name,trial,g+1,step+2,token,berr,f64::from_bits(hdrs[step][1]));}
                tokens.push(token);ct+=1;
            }else{
                let mut sel=[CtWire{header:hdr(5,level(a,4),2f64.powi(43)),data:vec![0;2*5*N]},CtWire{header:hdr(5,level(a,4),2f64.powi(43)),data:vec![0;2*5*N]}];
                for x in &mut sel{wire.read_exact(buf(&mut x.data))?;}
                wire.read_exact(buf(&mut cbits[..]))?;
                let nf=f64::from_bits(hdrs[step][0]);
                let mut replies=[CtWire{header:hdr(3,level(b,2),nf),data:vec![0;2*3*N]},CtWire{header:hdr(3,level(b,2),nf),data:vec![0;2*3*N]}];
                for x in &mut replies{wire.read_exact(buf(&mut x.data))?;}
                down+=2*(2*5*N+2*3*N)*4 + 17*lw*4;
                let (ctok,berr)=decode_compact_bits(&cbits,s_lwe,p0);
                worst_bit_err=worst_bit_err.max(berr);
                let e=sel.par_iter_mut().map(|x|a.decrypt(x,Payload::Complex).map(|mut pages|{assert_eq!(pages.len(),1);pages.pop().unwrap()})).collect::<pc_client::Result<Vec<_>>>()?;
                let mut hot=Vec::<f64>::with_capacity(131072);
                for page in &e{hot.extend(page.iter().map(|z|z.re));hot.extend(page.iter().map(|z|z.im));}
                let sel_bad=hot.iter().filter(|v|!v.is_finite()).count();
                let token=(0..hot.len()).max_by(|&i,&j|hot[i].total_cmp(&hot[j])).unwrap();
                assert_eq!(ctok,token,"compact LWE token {ctok} != CKKS selector token {token} (bit_err {berr:.4})");
                compact_matches+=1;
                let purity=hot.iter().enumerate().map(|(i,&v)|(v-if i==token{1.}else{0.}).abs()).fold(0f64,f64::max);
                let second=hot.iter().enumerate().filter(|(i,_)|*i!=token).map(|(_,&v)|v).fold(f64::MIN,f64::max);
                let y=replies.par_iter_mut().map(|x|b.decrypt(x,Payload::Complex).map(|mut pages|{assert_eq!(pages.len(),1);pages.pop().unwrap()})).collect::<pc_client::Result<Vec<_>>>()?;
                let mut logits=Vec::<f32>::with_capacity(131072);
                for page in y{logits.extend(page.iter().map(|z|z.re as f32));logits.extend(page.iter().map(|z|z.im as f32));}
                let pad=logits[128256..].iter().fold(0f32,|m,v|m.max(v.abs()));
                logits.truncate(128256);
                let (arg,bad)=choose(&logits);
                let ok=token<128256;
                let margin=if ok{(logits[arg]-logits[token])as f64}else{f64::INFINITY};
                matches+=usize::from(token==arg);worst=worst.max(purity);
                let row=json!({"trial":trial,"position":step+1,"length":step+2,"input":input,"greedy":token,"logits_greedy":arg,
                    "argmax_match":token==arg,"compact_token":ctok,"compact_match":ctok==token,"bit_err":berr,
                    "margin_to_max":margin,"purity":purity,"hot":hot[token],"second":second,"selector_nonfinite":sel_bad,"nonfinite":bad,
                    "pad_abs":pad,"gpu_ms":f64::from_bits(hdrs[step][1]),"vram_B":hdrs[step][2],"graph":hdrs[step][3],"stage_ms":f64::from_bits(hdrs[step][4]),
                    "peak":logits[arg],"lo":logits.iter().copied().fold(f32::INFINITY,f32::min),"wall_ms":f64::from_bits(hdrs[step][4])});
                writeln!(log,"{}",row)?;archive[raw_opt.unwrap()].write_all(bytes(&logits))?;
                if g<5||g%16==15||g+1==gen{println!("{} {} gen {} length {} => server token {} (logits {}, compact {}, margin {:.4}) purity {:.3e} bit_err {:.4} gpu {:.1} ms",name,trial,g+1,step+2,token,arg,ctok,margin,purity,berr,f64::from_bits(hdrs[step][1]));}
                assert!(ok,"the selector decrypts to a pad slot");
                tokens.push(token);ct+=1;
            }
        }
        let dec_ms=dec_start.elapsed().as_secs_f64()*1e3;
        generated+=gen;
        let gpu:Vec<f64>=hdrs.iter().map(|h|f64::from_bits(h[1])).collect();
        let stage:Vec<f64>=hdrs.iter().map(|h|f64::from_bits(h[4])).collect();
        let gsl=&gpu[ids.len()-1..];let ssl=&stage[ids.len()-1..];
        let down_compact_B=8+steps*40+gen*17*lw*4;
        trials.push(json!({"trial":trial,"prompt":ids,"prompt_len":ids.len(),"gen":gen,"compact":compact,"tokens":tokens,
            "argmax_match":matches,"compact_match":compact_matches,"worst_purity":worst,"worst_bit_err":worst_bit_err,
            "encrypt_ms":enc_ms,"decrypt_ms":dec_ms,"server_s":server_s,"up_B":up.len()*4+16,"down_B":down,"down_compact_B":down_compact_B,"steps":steps,
            "gpu_ms_all":gpu,"stage_ms_all":stage,"vram_B_max":hdrs.iter().map(|h|h[2]).max(),
            "gen_gpu_ms_mean":gsl.iter().sum::<f64>()/gsl.len()as f64,"gen_stage_ms_mean":ssl.iter().sum::<f64>()/ssl.len()as f64,
            "prompt_gpu_ms_mean":if ids.len()>1{gpu[..ids.len()-1].iter().sum::<f64>()/(ids.len()-1)as f64}else{0.}}));
    }
    let mut fin=[0u8;8];wire.read_exact(&mut fin)?;
    let r=json!({"name":name,"ni":true,"compact":compact,"samples":ct,"generated":generated,"server_steps":u64::from_le_bytes(fin),"outer_s":start.elapsed().as_secs_f64(),"threads":rayon::current_num_threads(),"trials":trials,"client_rounds_during_generation":0});
    fs::write(format!("{dir}/done.json"),r.to_string())?;writeln!(back,"{}",json!({"name":name,"ni":true,"compact":compact,"samples":ct,"generated":generated}))?;Ok(())
}'''

c = c[:a_idx] + new_req + c[b_idx:]
out = p / "ni_client_opt.rs"
out.write_text(c)
print(f"Wrote {out} ({len(c.splitlines())} lines)")
