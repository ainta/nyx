#pragma once
#include <cuda_runtime.h>
#include "switch.cuh"
#include "pack.cuh"
namespace bz {
inline void verify(cudaError_t rc,const char*file,int code){if(rc!=cudaSuccess)throw std::runtime_error(std::string(file)+" at "+std::to_string(code)+": "+cudaGetErrorString(rc));}
#define BZCHK(x) ::bz::verify((x),__FILE__,__LINE__)
template<class F>struct Device{
    F *p=nullptr;size_t n;
    explicit Device(size_t nn):n(nn){BZCHK(cudaMalloc(&p,n*sizeof(F)));}
    bool owned=true;
    void share(Device<F>&other){
        ok(owned&&other.owned&&n==other.n,"shared buffer sizes");
        BZCHK(cudaFree(p));p=other.p;owned=false;
    }
    ~Device(){if(p&&owned)cudaFree(p);}
    Device(const Device&)=delete;
    void upload(const F*src){BZCHK(cudaMemcpy(p,src,n*sizeof(F),cudaMemcpyHostToDevice));}
    void upload(const vector<F>&v){ok(n==v.size(),"size error");upload(v.data());}
    void download(vector<F>&v){ok(n==v.size(),"size error");BZCHK(cudaMemcpy(v.data(),p,n*sizeof(F),cudaMemcpyDeviceToHost));}
    void file_in(FILE*f){vector<F>d(n);read_exact(f,d.data(),n);upload(d);}
    size_t count()const{return n*sizeof(F);}
};
struct Marks{
    cudaEvent_t e[10];
    Marks(){for(auto&v:e)BZCHK(cudaEventCreate(&v));}
    ~Marks(){for(auto&v:e)cudaEventDestroy(v);}
    double time(int a,int b){float t;BZCHK(cudaEventElapsedTime(&t,e[a],e[b]));return t;}
};
#include "direct.inc"
struct DeviceOps{
    Shape s;
    int first,rows,cols;
    Device<Data>ctx;
    Device<Pair>into,baby,late,back;
    Device<Pair>src,ephem,smallX,sh,raw,fin,cbuf;
    Device<u>packW;
    explicit DeviceOps(Shape shape):s(shape),first(s.in*s.count()),rows(s.out()*s.giant()),cols(s.in*s.count()),ctx(1),
        into(s.in*T*4*D),baby(s.count()*4*D),late(s.giant()*4*D),back(2*T*4*D),
        src(T*4*D),ephem(4*D*std::max(std::max(first,s.out()),T)),smallX(s.in*4*D),sh(2*D*first),
        raw(4*D*rows),fin(4*D*s.out()),cbuf(T*4*D),packW(2*s.wsize()/16*13){
        s.check();ok(cols%64==0,"requires a multiple of 64 contractions");Data x{};x.init(s);ctx.upload(&x);
    }
    size_t temporary()const{return src.count()+ephem.count()+smallX.count()+sh.count()+raw.count()+fin.count()+cbuf.count();}
    size_t keysize()const{return into.count()+baby.count()+late.count()+back.count();}
    void load(FILE*f){into.file_in(f);baby.file_in(f);late.file_in(f);back.file_in(f);}
    void build(const int*coeff,cudaStream_t st){
        Device<u>W(2*s.wsize());
        prepack<<<dim3(s.wsize()/D,2),threads,0,st>>>(coeff,W.p,ctx.p);
        pack26<<<dim3(s.wsize()/16/block,2),block,0,st>>>(W.p,packW.p);
        BZCHK(cudaStreamSynchronize(st));
    }
    void run(const Pair*in,Pair*out,int wide,cudaStream_t st, Marks*m=nullptr){
        constexpr int nw=D/threads;
        auto record=[&](int i){if(m)BZCHK(cudaEventRecord(m->e[i],st));};
        start<<<dim3(T,2,4),threads,0,st>>>(in,src.p,ctx.p);
        apply<IN><<<dim3(nw,s.in,4),threads,0,st>>>(src.p,into.p,ephem.p,ctx.p);
        divide<4><<<dim3(s.in,2),threads,0,st>>>(ephem.p,smallX.p,ctx.p);
        extend_a<false><<<s.in,threads,0,st>>>(smallX.p,ctx.p);
        record(1);
        apply<BABY><<<dim3(nw,first,4),threads,0,st>>>(smallX.p,baby.p,ephem.p,ctx.p);
        divide<2><<<dim3(first,2),threads,0,st>>>(ephem.p,sh.p,ctx.p);
        record(2);
        dim3 grid(nw,rows,2);
        packed<<<grid,threads,0,st>>>(packW.p,sh.p,raw.p,cols);
        record(3);
        extend_a<false><<<rows,threads,0,st>>>(raw.p,ctx.p);
        apply<GIANT><<<dim3(nw,s.out(),4),threads,0,st>>>(raw.p,late.p,ephem.p,ctx.p);
        divide<4><<<dim3(s.out(),2),threads,0,st>>>(ephem.p,fin.p,ctx.p);
        extend_a<false><<<s.out(),threads,0,st>>>(fin.p,ctx.p);
        record(4);
        if(s.out()==7)direct_back_gu<<<dim3(nw,T,4),threads,0,st>>>(fin.p,back.p,cbuf.p,ctx.p);
        else if(wide==0)direct_back<<<dim3(nw,T,4),threads,0,st>>>(fin.p,back.p,cbuf.p,ctx.p);
        else apply<BACK><<<dim3(nw,T,4),threads,0,st>>>(fin.p,back.p,cbuf.p,ctx.p);
        inverse_chunk<<<dim3(T,4,2),threads,0,st>>>(cbuf.p,ctx.p);
        export_q<<<dim3(nw,T),threads,0,st>>>(cbuf.p,out);
        record(5);
    }
};
}
