// Standalone exercise of the exact v2 constructs used in the server patch (control flow, FFI peek, write-failure path).
use std::io::{Read,Write};
use std::ffi::c_void;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn bytes<T>(v:&[T])->&[u8]{unsafe{std::slice::from_raw_parts(v.as_ptr().cast(),std::mem::size_of_val(v))}}
fn buf<T>(v:&mut[T])->&mut[u8]{unsafe{std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(),std::mem::size_of_val(v))}}
fn main()->Res<()>{
    let _=std::fs::remove_file("m.sock");
    let listener=std::os::unix::net::UnixListener::bind("m.sock")?;
    let mut num=0usize;let n=4usize;
    let mut ni_in:Vec<u32>=Vec::new();let mut ni_out:Vec<u32>=Vec::new();let mut ni_hdrs:Vec<[u64;5]>=Vec::new();
    for link in listener.incoming(){
        let mut wire=link?;
        let mut cfg=[0u64;2];wire.read_exact(buf(&mut cfg))?;
        if cfg==[0,0]{break;}
        let ni_mode=(cfg[0]>>32)as u32;let ni=ni_mode!=0;
        let trials=(cfg[0]&0xffff_ffff)as usize;let samples=cfg[1]as usize;
        let mut done_steps=0usize;
        let stream_v2=ni_mode==4;
        let mut gone=false;
        if stream_v2{
            let _=wire.set_write_timeout(Some(std::time::Duration::from_secs(30)));
            let _=wire.set_read_timeout(Some(std::time::Duration::from_secs(120)));
        }
        macro_rules! v2io{($e:expr)=>{match $e{Ok(v)=>v,Err(e)=>{
            if stream_v2{println!("[ni] v2: connection lost before the trial started ({e}); serving the next connection");gone=true;break;}
            else{return Err(e.into());}
        }}}}
        for trial in 0..trials{
            v2io!(wire.write_all(&32u64.to_le_bytes()));
            let (plen,gen)=if ni{let mut h=[0u64;2];v2io!(wire.read_exact(buf(&mut h)));(h[0]as usize,h[1]as usize)}else{(usize::MAX,0)};
            let samples=if ni{plen+gen-1}else{samples};
            if ni{
                ni_in.clear();ni_in.resize(plen*(80+10*n),0);v2io!(wire.read_exact(buf(&mut ni_in[..])));
                ni_out.clear();ni_hdrs.clear();
            }
            for length in 2..=samples+1{
                let j=length-2;
                if stream_v2&&num>=2{
                    if !gone{
                        unsafe extern "C"{fn recv(fd:i32,buf:*mut c_void,len:usize,flags:i32)->isize;}
                        let mut probe=0u8;
                        let r=unsafe{recv(std::os::unix::io::AsRawFd::as_raw_fd(&wire),(&mut probe as *mut u8).cast(),1,0x02|0x40)}; // MSG_PEEK|MSG_DONTWAIT
                        if r>=0||!matches!(std::io::Error::last_os_error().kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::Interrupted){gone=true;}
                    }
                    if gone{
                        println!("[ni] v2: trial {trial} cancelled by the peer after {j} of {samples} steps");
                        break;
                    }
                }
                let a_run=ni&&j+1>=plen;
                done_steps+=1;
                std::thread::sleep(std::time::Duration::from_millis(20));
                if a_run{ni_out.extend(vec![j as u32;17*3]);}
                let hdr=[1u64,2,3,4,j as u64];
                if ni{
                    ni_hdrs.push(hdr);
                    if stream_v2{
                        if !gone{
                            if let Err(e)=wire.write_all(bytes(&hdr)).and_then(|_|wire.write_all(bytes(&ni_out[..]))){
                                println!("[ni] v2: reply write failed at length {length} ({e}); cancelling at the next step boundary");
                                gone=true;
                            }
                        }
                        ni_out.clear();
                    }
                }
                num+=1;
            }
            if stream_v2{
                println!("[ni] v2 trial {trial}: {} decoder steps streamed{}",ni_hdrs.len(),if gone{" (cancelled)"}else{""});
                if gone{break;}
            }else if ni{
                wire.write_all(&(ni_hdrs.len() as u64).to_le_bytes())?;
                wire.write_all(bytes(&ni_hdrs[..]))?;
                wire.write_all(bytes(&ni_out[..]))?;
            }
        }
        let count=done_steps as u64;
        if stream_v2{if !gone{let _=wire.write_all(&count.to_le_bytes());}}else{wire.write_all(&count.to_le_bytes())?;}
        println!("conn done steps {done_steps} num {num}");
    }
    Ok(())
}
