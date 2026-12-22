use pc_client::{ClientSecret, Client, KeyReq, KeyShape, KeySpec,Role,WireMeta,CtWire,CtHeader};
use pc_core::{encode::{Complex,Payload},keys::Prng,galois};
use std::{io::{Read,Write,BufReader,BufRead},fs::{self,File},process::{Command,Stdio},os::unix::net::{UnixListener,UnixStream},time::Instant};
use serde_json::{json,Value};
use rayon::prelude::*;
type Res<T>=Result<T,Box<dyn std::error::Error>>;
const N:usize=65536;
fn bytes<T>(v:&[T])->&[u8]{unsafe{std::slice::from_raw_parts(v.as_ptr().cast(),std::mem::size_of_val(v))}}
fn buf<T>(v:&mut[T])->&mut[u8]{unsafe{std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(),std::mem::size_of_val(v))}}
fn level(c:&Client,top:usize)->u32{(0..101u32).find(|&u|c.chain.top_at(u)==Some(top)).unwrap()}
fn generate(c:&mut Client,first:bool,rots:&[i64],p:&mut Prng)->Res<()>{
    let mut keys=vec![];
    let shape=KeyShape::full(&c.chain);
    if !first{keys.push(KeyReq{role:Role::Relin,shape});}
    keys.push(KeyReq{role:Role::Conj,shape});
    for &r in rots{keys.push(KeyReq{role:Role::rot(r,N)?,shape});}
    if !first{
        keys.push(KeyReq{role:Role::EncDenseToSparse,shape:KeyShape::bottom(&c.chain)?});
        keys.push(KeyReq{role:Role::EncSparseToDense,shape});
    }
    let req=KeySpec{chain:"n32sph".into(),contract:"t1full".into(),params_hash:c.params_hash.clone(),keys,spru:None,pcmm_t:vec![],ccmm:false,public_key:false};
    let f=if first{"tmp/ak"}else{"tmp/bk"};
    let t=Instant::now();
    c.keygen(&req,File::create(f)?,p,12)?;
    println!("{} {} keys {} bytes {} s",f,req.keys.len(),fs::metadata(f)?.len(),t.elapsed().as_secs_f64());Ok(())
}
fn direct(c:&Client,plan:&Value,edges_dir:&str,p:&mut Prng)->Res<()>{
    let mut source=File::open(format!("{edges_dir}/first.i128"))?;
    let mut dest=File::create("tmp/dj")?;
    let q=&c.chain.q;
    assert_eq!(q.len(),51);
    let m=WireMeta{level:level(c,50),slots:32768,nf:plan["scale"].as_f64().unwrap(),tag:Value::Null,deg:1};
    let zeros=vec![vec![Complex::default();N/2]];
    let a=c.secret().sk.s_sparse.iter().map(|&x|x as i64).collect::<Vec<_>>();
    let sparse=(0..q.len()).map(|i|c.ring.eval_row(&a,i)).collect::<Vec<_>>();
    let mut cf=vec![0i128;N];let mut d=vec![0u32;N*q.len()];
    let stride=plan["stride"].as_i64().unwrap();
    for j in 0..64 {
        source.read_exact(buf(&mut cf))?;
        let mut z=c.encrypt(&zeros,&m,Payload::Complex,p)?;
        let perm=galois::eval_gather_table(galois::rotation_galois(stride*j,N)?,N)?;
        d.par_chunks_mut(N).zip(z.data[..q.len()*N].par_chunks_mut(N)).enumerate().for_each(|(h,(r,b))|{
            let prime=q[h];
            for(i,o)in r.iter_mut().enumerate(){*o=cf[i].rem_euclid(prime as i128)as u32;}
            c.ring.ntt[h].fwd(r);
            for i in 0..N{b[i]=((b[i]as u64+r[i]as u64*sparse[h][perm[i]as usize]as u64)%prime)as u32;}
        });
        dest.write_all(bytes(&d))?;dest.write_all(bytes(&z.data))?;
    }
    assert_eq!(source.read(&mut [0u8])?,0);Ok(())
}
// A pair is produced with fresh encryption randomness, moved once and never written to disk.
struct BlankPages(Vec<CtWire>);
fn blank_pages(a:&Client,m:&WireMeta,rng:&mut [Prng;2])->pc_client::Result<BlankPages>{
    let z=vec![Complex::default();N/2];
    let pages=rng.par_iter_mut().map(|g|
        a.encrypt_as(std::slice::from_ref(&z),m,Payload::Complex,g,true,false)).collect::<pc_client::Result<Vec<_>>>()?;
    Ok(BlankPages(pages))
}
// Only two public selector basis elements, independent of model and session.
// An automorphism maps the unit at slot zero to another slot. The encryption
// randomness and the secret key are never permuted.
struct Basis {
    unit:Vec<Vec<Vec<u32>>>,
}
impl Basis{
    fn new(a:&Client)->Res<Self>{
        let encoder=pc_core::encode::Encoder::new(&a.chain);
        let mut unit=Vec::new();
        for u in [Complex::new(1.,0.),Complex::new(0.,1.)]{
            let mut z=Vec::new();
            let rows=encoder.encode_slots(&[u],N/2,4,Payload::Complex,2f64.powi(43))?;
            assert_eq!(rows.len(),5);
            for (r,row) in rows.into_iter().enumerate(){
                assert_eq!(row.len(),N);
                let p=a.ring.primes[r];
                assert!(p>1&&p<(1<<31));
                let mut v=row.into_iter().map(|x|(x%p)as u32).collect::<Vec<_>>();
                a.ring.ntt[r].fwd(&mut v);
                assert!(v.iter().all(|&x|(x as u64)<p));
                z.push(v);
            }
            unit.push(z);
        }
        Ok(Self{unit})
    }
    fn apply(&self,a:&Client,m:&WireMeta,mut pages:BlankPages,id:usize)->Res<Vec<CtWire>>{
        assert!(id<128256);
        assert_eq!(m.nf,2f64.powi(43));
        assert_eq!(m.slots,32768);
        assert_eq!(pages.0.len(),2);
        let g=pc_core::galois::rotation_galois(-((id%32768)as i64),N)?;
        let t=lane_map(g);
        assert_eq!(t.len(),N);
        let src=&self.unit[(id/32768)%2];
        pages.0.par_iter_mut().enumerate().for_each(|(j,frame)|{
            assert_eq!(frame.header.meta.level,m.level);
            assert_eq!(frame.header.rows,5);
            assert!(frame.header.seeded&&!frame.header.regen);assert_eq!(frame.data.len(),5*(N+8));
            let mask=0u32.wrapping_sub((id/65536==j)as u32);
            frame.data[..5*N].par_chunks_mut(N).enumerate().for_each(|(r,row)|{
                let p=a.ring.primes[r]as u32;
                let v=&src[r];
                for (y,&slot)in row.iter_mut().zip(&t){
                    let sum=*y+(v[slot as usize]&mask);
                    *y=sum.min(sum.wrapping_sub(p));
                }
            });
        });
        Ok(pages.0)
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn equals_fresh_two_page_encryption()->Res<()>{
        // Identical draws on both sides of this in-memory equivalence test only.
        let mut r=Prng::from_os()?;
        let a=Client::new("n32sph",ClientSecret::generate(&mut r,N)?)?;
        let m=WireMeta{level:level(&a,4),slots:32768,nf:2f64.powi(43),tag:Value::Null,deg:1};
        let basis=Basis::new(&a)?;
        for token in [0usize,1,2,791,7778,32767,32768,65535,65536,98303,98304,128255]
            .into_iter().chain((0..84).map(|j|(4217+j*15013)%128256)){
            let keys=[r.ksk_seed().0,r.ksk_seed().0];
            let mut refg=keys.map(|k|Prng::from_seed(k,0));
            let mut testg=keys.map(|k|Prng::from_seed(k,0));
            let pages=blank_pages(&a,&m,&mut testg)?;
            let mut vals=vec![vec![Complex::default();32768];2];
            vals[token/65536][token%32768]=if token%65536<32768{Complex::new(1.,0.)}else{Complex::new(0.,1.)};
            let query=basis.apply(&a,&m,pages,token)?;
            for j in 0..2{
                let expected=a.encrypt(&vals[j..=j],&m,Payload::Complex,&mut refg[j])?;
                let page=&query[j].data;
                assert_eq!(&page[..5*N],&expected.data[..5*N]);
                let mut expanded=vec![0u32;N];
                for (r,words) in page[5*N..].chunks_exact(8).enumerate(){
                    Prng::from_seed(words.try_into().unwrap(),0).fill_below(a.ring.primes[r],&mut expanded);
                    assert_eq!(&expected.data[(5+r)*N..(6+r)*N],expanded.as_slice(),"page {j} row {r} token {token}");
                }
            }
        }
        Ok(())
    }
}

// Unsigned rank is monotone in f32::total_cmp. Low bits retain the
// original maximum's last-index tie rule, including equal signed zeros.
fn choose(x:&[f32])->(usize,usize){
    assert!(x.len()==128256);
    let mut best=[0u64;8];
    let mut bad=[0u32;8];
    for (block,values) in x.chunks_exact(8).enumerate(){
        for lane in 0..8{
            let v=values[lane];
            let bits=v.to_bits();
            let mask=((bits as i32>>31)as u32)|0x8000_0000;
            let rank=((bits^mask)as u64)<<32;
            best[lane]=best[lane].max(rank|((8*block+lane)as u64));
            bad[lane]+=u32::from(!v.is_finite());
        }
    }
    (best.into_iter().max().unwrap()as u32 as usize,bad.iter().sum::<u32>()as usize)
}
#[test]
fn greedy_order(){
    let mut values=vec![-7.0f32;128256];
    let check=|x:&[f32]|{
        let top=(0..x.len()).max_by(|&i,&j|x[i].total_cmp(&x[j])).unwrap();
        assert_eq!(choose(x),(top,x.iter().filter(|v|!v.is_finite()).count()));
    };
    check(&values);
    for &i in &[0,16,3179,128255]{values[i]=-0.;}
    values[5]=0.;
    check(&values);
    for &i in &[0,5,6,20481,128222]{values[i]=7.5;}
    check(&values);
    for (i,v) in values.iter_mut().enumerate(){*v=f32::from_bits((i as u32).wrapping_mul(0x9e3779b9));}
    check(&values);
}

// The evaluation files and offline per-step logit array live in anonymous
// RAM for this run. The server paths lead only to the evaluation bundles.
// The offline auditor reads the logit stream from the client directory.
fn lane_scratch(label:&str,path:&str)->Res<File>{
    use std::{ffi::CString,os::fd::{FromRawFd,AsRawFd}};
    unsafe extern "C"{fn memfd_create(name:*const std::ffi::c_char,flags:u32)->i32;}
    let name=CString::new(label)?;
    let id=unsafe{memfd_create(name.as_ptr(),1)};
    if id<0{return Err(std::io::Error::last_os_error().into())}
    let f=unsafe{File::from_raw_fd(id)};
    let link=format!("/proc/{}/fd/{}",std::process::id(),f.as_raw_fd());
    std::os::unix::fs::symlink(link,path)?;
    Ok(f)
}
fn lane_map(g:u64)->Vec<u32>{
    let h=g as u32;
    (0..N as u32).into_par_iter().with_min_len(4096).map(|i|{
        let j=i.reverse_bits()>>16;
        ((2*j+1).wrapping_mul(h)>>1).reverse_bits()>>16
    }).collect()
}
#[test]
fn lane_permutations(){
    for step in [-32767,-14933,-175,-1,0,1,37,1079,14000,32767]{
        let g=pc_core::galois::rotation_galois(step,N).unwrap();
        assert_eq!(lane_map(g),pc_core::galois::eval_gather_table(g,N).unwrap());
    }
}

fn request(archive:&mut Vec<File>,basis:&Basis,a:&Client,b:&Client,rng:&mut [Prng;2],cmd:&Value,back:&mut UnixStream)->Res<()>{
    let mut wire=UnixStream::connect("server.sock")?;
    let name=cmd["name"].as_str().unwrap();assert!(name.bytes().all(|x|x.is_ascii_alphanumeric()));
    let dir=format!("client/{name}");fs::create_dir(&dir)?;
    let mut log=File::create(format!("{dir}/client.jsonl"))?;
    archive.push(lane_scratch("lane.post",&format!("{dir}/logits.f32"))?);
    let raw=archive.last_mut().unwrap();
    let steps=cmd["steps"].as_u64().unwrap()as usize;
    let cases:Vec<Vec<usize>>=serde_json::from_value(cmd["cases"].clone())?;
    let feedback=cmd["feedback"].as_bool().unwrap();
    assert!(steps>0&&steps<=511&&!cases.is_empty());
    wire.write_all(&(cases.len()as u64).to_le_bytes())?;
    wire.write_all(&(steps as u64).to_le_bytes())?;
    let start=Instant::now();let mut ready=[0u8;8];wire.read_exact(&mut ready)?;
    assert_eq!(u64::from_le_bytes(ready),32);
    let m=WireMeta{level:level(a,4),slots:32768,nf:2f64.powi(43),tag:Value::Null,deg:1};
    let out=CtWire{header:CtHeader{params_hash:b.params_hash.clone(),n:N,k:1,rows:3,
        meta:WireMeta{level:level(b,2),slots:32768,nf:1.,tag:Value::Null,deg:1},
        bits:None,seeded:false,regen:false,bits1:None,sparse:false,drop:None,coeff0:false,coeff1:false,sub1:None},
        data:vec![0;2*3*N]};
    let mut replies=[CtWire{header:out.header.clone(),data:vec![0;2*3*N]},out];
    let mut header=[0u64;5];
    let mut total=0.;let mut ct=0;
    let mut previous=None;
    let mut ready_pages:Option<BlankPages>=None;
    for (trial,ids)in cases.iter().enumerate(){
        assert!(ids.len()<=steps&&(!ids.is_empty())&&(feedback||ids.len()==steps));
        if trial!=0{wire.read_exact(&mut ready)?;assert_eq!(u64::from_le_bytes(ready),32);}
        let mut next=0usize;
        for pos in 0..steps{
            let now=Instant::now();
            let token=if pos<ids.len(){ids[pos]}else{next};assert!(token<128256);
            let select_ms=now.elapsed().as_secs_f64()*1e3;
            let prepared=ready_pages.take();
            let used_prepared=prepared.is_some();
            let pages=if let Some(pre)=prepared{pre}else{
                assert_eq!(pos+trial,0);
                blank_pages(a,&m,rng)?
            };
            let query=basis.apply(a,&m,pages,token)?;
            assert_eq!(query.len(),2);
            for page in &query{assert_eq!(page.data.len(),5*(N+8));}
            let enc=Instant::now();
            let mut public=[0u32;80];
            for j in 0..2{public[j*40..(j+1)*40].copy_from_slice(&query[j].data[5*N..]);}
            wire.write_all(bytes(&public))?;
            for page in &query{wire.write_all(bytes(&page.data[..5*N]))?;}
            let sent=Instant::now();
            let prepare_ms=if pos+1<steps||trial+1<cases.len(){
                ready_pages=Some(blank_pages(a,&m,rng)?);
                sent.elapsed().as_secs_f64()*1e3
            }else{0.};
            wire.read_exact(buf(&mut header))?;
            for x in &mut replies{wire.read_exact(buf(&mut x.data))?;}
            let recv=Instant::now();
            let nf=f64::from_bits(header[0]);
            assert!(nf.is_finite()&&nf>1e12);
            let y=replies.par_iter_mut().map(|x|{
                x.header.meta.nf=nf;
                b.decrypt(x,Payload::Complex).map(|mut pages|{assert_eq!(pages.len(),1);pages.pop().unwrap()})
            }).collect::<pc_client::Result<Vec<_>>>()?;
            let dec=Instant::now();
            let mut logits=Vec::<f32>::with_capacity(131072);
            for page in y{logits.extend(page.iter().map(|z|z.re as f32));logits.extend(page.iter().map(|z|z.im as f32));}
            logits.truncate(128256);
            let (arg,bad)=choose(&logits);
            next=arg;
            let sampled=Instant::now();
            let ms=|t:Instant,u:Instant|u.duration_since(t).as_secs_f64()*1e3;
            let elapsed=ms(now,sampled);total+=elapsed;ct+=1;
            let row=json!({"trial":trial,"position":pos+1,"length":pos+2,"input":token,"greedy":next,"nonfinite":bad,
                "wall_ms":elapsed,"up_B":query.iter().map(|x|bytes(&x.data).len()).sum::<usize>(),"down_B":replies.iter().map(|x|bytes(&x.data).len()).sum::<usize>()+40,
                "selector_ms":select_ms,"used_prepared":used_prepared,"prepare_ms":prepare_ms,"enc_ms":ms(now,enc),"send_ms":ms(enc,sent),"reply_ms":ms(sent,recv),
                "dec_ms":ms(recv,dec),"sample_ms":ms(dec,sampled),"gpu_ms":f64::from_bits(header[1]),"vram_B":header[2],
                "graph":header[3],"stage_ms":f64::from_bits(header[4]),"peak":logits[next],"lo":logits.iter().copied().fold(f32::INFINITY,f32::min),
                "since_prev_ms":previous.map(|v|ms(v,sampled))});
            previous=Some(sampled);
            writeln!(log,"{}",row)?;raw.write_all(bytes(&logits))?;
            if pos<5||pos%16==15||pos+1==steps{println!("{} {} {} => {} {:.3} {:.3} peak {} min {}",name,trial,pos+2,next,elapsed,f64::from_bits(header[1]),row["peak"],row["lo"]);}
            assert_eq!(bad,0);
        }
    }
    assert!(ready_pages.is_none());
    let mut fin=[0u8;8];wire.read_exact(&mut fin)?;assert_eq!(u64::from_le_bytes(fin),ct);
    let r=json!({"name":name,"samples":ct,"mean_ms":total/ct as f64,"setup_B":16+8+cases.len()*8,"outer_s":start.elapsed().as_secs_f64(),"threads":rayon::current_num_threads(),"steps":steps});
    fs::write(format!("{dir}/done.json"),r.to_string())?;writeln!(back,"{r}")?;Ok(())
}
// Fully non-interactive generation: the whole encrypted prompt goes up in one message; the server generates
// `gen` tokens on its own (encrypted argmax -> encrypted selector -> encrypted lookup) and returns, after the last
// one, the encrypted selector pages of every generated token plus (evaluation transcript) the encrypted logits.
fn decode_compact_bits(words:&[u32],s_lwe:&[i64],p0:u64)->(usize,f64){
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
}

// Milestone 3: True joint 128-in (batched prefill) + 32-out (non-interactive nisrvv3 decode).
// Sends ONLY the path to the strictly-encrypted PF32HND1 handoff bundle (100% IND-CPA CKKS ciphertexts
// under this client's sk, zero secrets), then receives all `gen` compact 17-bit LWE tokens in ONE message
// (0 client rounds during generation, 57.2 KB/tok) and decrypts strictly client-side with s_lwe.
fn request_m3_handoff(b:&Client,s_lwe:&[i64],cmd:&Value,back:&mut UnixStream)->Res<()>{
    let mut wire=UnixStream::connect("server.sock")?;
    let name=cmd["name"].as_str().unwrap();assert!(name.bytes().all(|x|x.is_ascii_alphanumeric()));
    let dir=format!("client/{name}");fs::create_dir(&dir)?;
    let mut log=File::create(format!("{dir}/client.jsonl"))?;
    let gen=cmd["gen"].as_u64().unwrap()as usize;
    let prompt_len=cmd["prompt_len"].as_u64().unwrap_or(128)as usize;
    let handoffs:Vec<String>=serde_json::from_value(cmd["handoffs"].clone())?;
    let labels:Vec<String>=cmd.get("labels").and_then(|v|serde_json::from_value(v.clone()).ok()).unwrap_or_else(||(0..handoffs.len()).map(|i|format!("t{i}")).collect());
    assert!(gen>0&&!handoffs.is_empty()&&labels.len()==handoffs.len());
    let mode_tag:u64=4;
    wire.write_all(&((mode_tag<<32)|handoffs.len()as u64).to_le_bytes())?;
    wire.write_all(&0u64.to_le_bytes())?;
    let start=Instant::now();let mut ready=[0u8;8];
    let p0=b.chain.q[0];
    let lw=s_lwe.len()+1;
    let mut ct=0u64;let mut trials=Vec::new();let mut generated=0usize;
    for (trial,(hpath,label))in handoffs.iter().zip(&labels).enumerate(){
        wire.read_exact(&mut ready)?;assert_eq!(u64::from_le_bytes(ready),32);
        let pbytes=hpath.as_bytes();
        let sent=Instant::now();
        wire.write_all(&(prompt_len as u64).to_le_bytes())?;
        wire.write_all(&(gen as u64).to_le_bytes())?;
        wire.write_all(&(pbytes.len()as u64).to_le_bytes())?;
        wire.write_all(pbytes)?;
        let mut inj_bits=[0u8;8];wire.read_exact(&mut inj_bits)?;
        let inject_ms=f64::from_bits(u64::from_le_bytes(inj_bits));
        let mut cnt=[0u8;8];wire.read_exact(&mut cnt)?;
        let steps=u64::from_le_bytes(cnt)as usize;assert_eq!(steps,gen);
        let server_s=sent.elapsed().as_secs_f64();
        let mut hdrs=vec![[0u64;5];steps];wire.read_exact(buf(&mut hdrs[..]))?;
        let down_compact_B=8+8+steps*40+gen*17*lw*4;
        let mut tokens=Vec::with_capacity(gen);
        let mut worst_bit_err=0f64;
        let mut cbits=vec![0u32;17*lw];
        let dec_start=Instant::now();
        for g in 0..gen{
            wire.read_exact(buf(&mut cbits[..]))?;
            let (token,berr)=decode_compact_bits(&cbits,s_lwe,p0);
            worst_bit_err=worst_bit_err.max(berr);
            assert!(token<128256,"compact LWE decoded pad token {token}");
            let length=prompt_len+g;
            let row=json!({"trial":trial,"label":label,"gen_idx":g+1,"length":length,"greedy":token,
                "compact":true,"bit_err":berr,
                "gpu_ms":f64::from_bits(hdrs[g][1]),"vram_B":hdrs[g][2],"graph":hdrs[g][3],"stage_ms":f64::from_bits(hdrs[g][4])});
            writeln!(log,"{}",row)?;
            if g<5||g%8==7||g+1==gen{
                println!("m3_handoff {name} [{label}] gen {:2}/{gen} len={length} [COMPACT 57KB] => tok {:6} bit_err {:.4} gpu {:.1} ms",
                         g+1,token,berr,f64::from_bits(hdrs[g][1]));
            }
            tokens.push(token);ct+=1;
        }
        let dec_ms=dec_start.elapsed().as_secs_f64()*1e3;
        generated+=gen;
        let gpu:Vec<f64>=hdrs.iter().map(|h|f64::from_bits(h[1])).collect();
        let stage:Vec<f64>=hdrs.iter().map(|h|f64::from_bits(h[4])).collect();
        let dec_gpu=&gpu[1..];let dec_stage=&stage[1..];
        trials.push(json!({
            "trial":trial,"label":label,"handoff_path":hpath,"prompt_len":prompt_len,"gen":gen,"compact":true,
            "tokens":tokens,"worst_bit_err":worst_bit_err,"inject_ms":inject_ms,"server_s":server_s,"decrypt_ms":dec_ms,
            "down_compact_B":down_compact_B,"bytes_per_tok":17*lw*4,
            "argmax0_gpu_ms":gpu[0],"argmax0_stage_ms":stage[0],
            "decode_steps":dec_gpu.len(),
            "decode_gpu_ms_mean":if !dec_gpu.is_empty(){dec_gpu.iter().sum::<f64>()/dec_gpu.len()as f64}else{0.0},
            "decode_stage_ms_mean":if !dec_stage.is_empty(){dec_stage.iter().sum::<f64>()/dec_stage.len()as f64}else{0.0},
            "gpu_ms_all":gpu,"stage_ms_all":stage,"vram_B_max":hdrs.iter().map(|h|h[2]).max(),
        }));
    }
    let mut fin=[0u8;8];wire.read_exact(&mut fin)?;
    let r=json!({"name":name,"m3_handoff":true,"compact":true,"samples":ct,"generated":generated,"server_steps":u64::from_le_bytes(fin),
        "outer_s":start.elapsed().as_secs_f64(),"threads":rayon::current_num_threads(),"trials":trials,"client_rounds_during_generation":0});
    fs::write(format!("{dir}/done.json"),r.to_string())?;
    writeln!(back,"{}",json!({"name":name,"m3_handoff":true,"compact":true,"samples":ct,"generated":generated}))?;
    Ok(())
}

struct ClientPaths {
    edges_dir: String,
    work_dir: Option<String>,
    keys_bin: String,
}

fn parse_client_paths() -> Res<ClientPaths> {
    let mut edges_dir = std::env::var("NI_EDGES_DIR").unwrap_or_else(|_| "./edges".into());
    let mut work_dir = std::env::var("NI_WORK_DIR").ok();
    let mut keys_bin = std::env::var("NI_KEYS_BIN").unwrap_or_else(|_| "bin/keys".into());
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--edges-dir" => edges_dir = it.next().ok_or("--edges-dir requires a value")?,
            "--work-dir" => work_dir = Some(it.next().ok_or("--work-dir requires a value")?),
            "--keys-bin" => keys_bin = it.next().ok_or("--keys-bin requires a value")?,
            "-h" | "--help" => {
                println!(
                    "nicliopt — Non-Interactive FHE Llama-3.1-8B-Instruct CPU Client Daemon\n\
                     Generates fresh client-owned secrets (a == b, s_lwe, s_br) and public evaluation keys\n\
                     in anonymous memfds, then listens on <work-dir>/client/control.\n\
                     Options (also configurable via env vars):\n\
                       --work-dir <DIR>   Client lab directory (env: NI_WORK_DIR, default: current dir)\n\
                       --edges-dir <DIR>  Directory with first.i128 and plan.json (env: NI_EDGES_DIR, default: ./edges)\n\
                       --keys-bin <PATH>  Auxiliary keygen helper binary (env: NI_KEYS_BIN, default: bin/keys)"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other} (pass --help for usage)").into()),
        }
    }
    Ok(ClientPaths { edges_dir, work_dir, keys_bin })
}

fn main()->Res<()>{
    let cli_paths=parse_client_paths()?;
    if let Some(ref wd)=cli_paths.work_dir{std::env::set_current_dir(wd)?;}
    let mut p=Prng::from_os()?;let t=Instant::now();
    let mut archive=Vec::<File>::new();
    for f in ["tmp/ak","tmp/bk","tmp/dj","tmp/ck_c2.bank","tmp/cj_cu7.keys","tmp/cv/down.keys","tmp/tk"]{
        archive.push(lane_scratch("lane.eval",f)?);
    }
    // Non-interactive generation: ONE client secret (a = b), so the server's own encrypted selector (under b)
    // enters the embedding lookup directly. Both handles are generated from the same fresh OS seed.
    let seed=p.ksk_seed().0;
    let mut a=Client::new("n32sph",ClientSecret::generate(&mut Prng::from_seed(seed,0),N)?)?;
    let mut b=Client::new("n32sph",ClientSecret::generate(&mut Prng::from_seed(seed,0),N)?)?;
    assert!(a.secret().sk.s==b.secret().sk.s);
    {
        // Strictly client-side secret storage (mode 0600, inside client/ only — NEVER symlinked to site/!)
        // Allows the client harness of batched prefill to encrypt prompts under the EXACT SAME client SecretKey.
        use std::os::unix::fs::OpenOptionsExt;
        let mut skf=fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open("client/m3_sk.bin")?;
        skf.write_all(bytes(&a.secret().sk.s))?;
        skf.write_all(bytes(&a.secret().sk.s_sparse))?;
        println!("wrote client-only client/m3_sk.bin ({} bytes, mode 0600)",2*N);
    }
    let plan:Value=serde_json::from_slice(&fs::read(format!("{}/plan.json", cli_paths.edges_dir))?)?;
    let mut rots:Vec<i64>=serde_json::from_value(plan["rots"].clone())?;
    let extra=[72i64,-320,-384,-448,-512,768,496,-496];
    assert_eq!(rots.len(),63);
    for &step in &extra{
        let r=step.rem_euclid(32768);
        assert!(!rots.contains(&r));
        rots.push(r);
    }
    rots.sort_unstable();
    assert!(rots.windows(2).all(|w|w[0]<w[1]));
    let mut child=Command::new(&cli_paths.keys_bin).stdin(Stdio::piped()).spawn()?;
    {let mut pipe=child.stdin.take().unwrap();for x in [&a,&b]{pipe.write_all(bytes(&x.secret().sk.s))?;}}
    generate(&mut a,true,&[1,64,4096,8192,16384],&mut p)?;
    generate(&mut b,false,&rots,&mut p)?;
    assert!(child.wait()?.success());
    let s_lwe:Vec<i64>={
        // TFHE scalar path of the server-side argmax: LWE key switch, blind-rotation and repacking keys under b
        let tk=Instant::now();
        let sb:Vec<i64>=b.secret().sk.s.iter().map(|&x|x as i64).collect();
        let mut params=pc_tfhe::params::Params::new(N)?;
        params.chain=true;params.out_cf=3;
        let (sw,s_lwe,_)=pc_tfhe::switch::Switcher::generate_keep(params,&sb,b.chain.q[0],b.chain.q[1],&mut p)?;
        sw.save("tmp/tk")?;
        println!("tmp/tk TFHE bundle {} bytes {} s (s_lwe len {})",fs::metadata("tmp/tk")?.len(),tk.elapsed().as_secs_f64(),s_lwe.len());
        s_lwe
    };
    let direct_t=Instant::now();direct(&b,&plan,&cli_paths.edges_dir,&mut p)?;
    let mut files=serde_json::Map::new();
    for f in ["tmp/ak","tmp/bk","tmp/dj","tmp/ck_c2.bank","tmp/cj_cu7.keys","tmp/cv/down.keys","tmp/tk"]{
        files.insert(f.into(),fs::metadata(f)?.len().into());
    }
    let basis=Basis::new(&a)?;
    let meta=json!({"startup_s":t.elapsed().as_secs_f64(),"dj_s":direct_t.elapsed().as_secs_f64(),"files":files,"client_threads":rayon::current_num_threads(),"contract":"t1full","parallel_pages":true,"single_use_pages":true,"permuted_units":true,"extra_rotations":extra,"packed_greedy":true,"ram_staging":true,"three_row_reply":true,"seeded_input":true});
    println!("ready {meta}");
    fs::write("client/keys.json",meta.to_string())?;
    let mut rng=[Prng::from_os()?,Prng::from_os()?];
    let listener=UnixListener::bind("client/control")?;
    for z in listener.incoming(){
        let mut stream=z?;let mut line=String::new();
        BufReader::new(&stream).read_line(&mut line)?;
        if line.trim()=="stop"{break;}
        let v:Value=serde_json::from_str(&line)?;
        let res=if v["m3_handoff"].as_bool()==Some(true){request_m3_handoff(&b,&s_lwe,&v,&mut stream)}
            else if v["ni"].as_bool()==Some(true){request_ni(&mut archive,&basis,&a,&b,&s_lwe,&mut rng,&v,&mut stream)}
            else{request(&mut archive,&basis,&a,&b,&mut rng,&v,&mut stream)};
        if let Err(e)=res{eprintln!("client measurement failed: {e}");let _=writeln!(stream,"failed {e}");}
    }
    Ok(())
}
