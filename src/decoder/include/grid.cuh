#pragma once
#include "convert.hpp"
// This specialization is provided by CN.
#include "device.cuh"
namespace cj {
using namespace bz;
struct Ultra{
    u factors[3][T][D];
    template<u p>void init(int h){
        constexpr u omega=power(primitive<p>(),(p-1)/(2*N),p);
        static_assert(power(omega,N,p)==p-1);
        for(int i=0;i<D;i++){
            l f=power(omega,2*N-1-2*i,p),w=mf<p>(power(T,p-2,p));
            for(int j=0;j<T;j++){factors[h][j][i]=w;w=w*f%p;}
        }
    }
};
// Fuse a public complex mask and stage 1 of the 65536 point inverse FFT.
// These kernels use natural-order odd prime roots in standard residue form.
template<u p,int h>DEV void firstpass(const Pair*src,const u*mask,Pair*tmp,const Ultra*ultra){
    int y=blockIdx.x*blockDim.x+threadIdx.x;u v[T];int part=blockIdx.y;
    #pragma unroll
    for(int j=0;j<T;j++){
        int pos=h*N+j*D+y;auto x=src[pos];v[j]=mul<p>(part?x.b:x.a,mask[pos]);
    }
    local16<p,true>(v);
    #pragma unroll
    for(int r=0;r<T;r++){
        u w=mul<p>(red4<p>(v[r]),ultra->factors[h][r][y]);
        auto &a=tmp[h*N+r*D+y];(part?a.b:a.a)=w;
    }
}
__global__ void unroll(const Pair*x,const u*mask,Pair*y,const Ultra*table){
    if(blockIdx.z==0)firstpass<U,0>(x,mask,y,table);
    else if(blockIdx.z==1)firstpass<V0,1>(x,mask,y,table);
    else firstpass<R,2>(x,mask,y,table);
}
template<u p,int h>DEV void secondpass(const Pair*x,Pair*out,const Data*ctx,u*v){
    int r=blockIdx.x,b=blockIdx.y;
    BZ_ALL(j){auto y=x[h*N+r*D+j];v[j]=b?y.b:y.a;}
    __syncthreads();ntt<p,false>(v,ctx);
    BZ_ALL(j){auto &y=out[h*N+T*j+r];(b?y.b:y.a)=undo<p>(v[j],ctx,j);}
}
__global__ void inverse(const Pair*x,Pair*y,const Data*c,const Data*third){
    __shared__ u v[D];
    if(!blockIdx.z)secondpass<U,0>(x,y,c,v);
    else if(blockIdx.z==1)secondpass<V0,1>(x,y,c,v);
    else secondpass<R,2>(x,y,third,v);
}
__global__ void import_q(const Pair*x,Pair*y){
    int j=threadIdx.x+blockIdx.x*threads;
    auto a=x[j],b=x[N+j],c=x[2*N+j];
    l z=start32(a.a,b.a,c.a),w=start32(a.b,b.b,c.b);
    y[j]={u(z%A),u(w%A)};y[N+j]={u(z%B0),u(w%B0)};
}
template<u p>DEV Pair subpair(Pair x,Pair y,bool neg){
    if(neg)return plus<p>(x,y);
    return Pair{sub<p>(x.a,y.a),sub<p>(x.b,y.b)};
}
// The first two differences form (1-X)(1+X^2)
template<u p>DEV Pair pair1(const Pair*x,int j){
    return subpair<p>(x[j],x[(j-1)&(N-1)],j==0);
}
template<u p>DEV Pair pair2(const Pair*x,int j){
    return subpair<p>(pair1<p>(x,j),pair1<p>(x,(j-2)&(N-1)),j>=2);
}
template<u p>DEV Pair code(const Pair*x,int j){
    return subpair<p>(pair2<p>(x,j),pair2<p>(x,(j-(N/2+4))&(N-1)),j<(N/2+4));
}
__global__ void export_p(const Pair*x,Pair*y){
    int j=threadIdx.x+blockIdx.x*threads;
    auto a=code<A>(x,j),b=code<B0>(x+N,j);
    l z=end32(join<A,B0>(a.a,b.a)),w=end32(join<A,B0>(a.b,b.b));
    y[j]={u(z%U),u(w%U)};y[N+j]={u(z%V0),u(w%V0)};
}
template<u p>DEV Pair diff2(const Pair*x,int j){
    return subpair<p>(x[j],x[(j-2)&(N-1)],j<2);
}
template<u p>DEV Pair gu_code(const Pair*x,int j){
    return subpair<p>(diff2<p>(x,j),diff2<p>(x,(j-(N/2+1))&(N-1)),j<(N/2+1));
}
__global__ void gu_export_p(const Pair*x,Pair*y){
    int j=threadIdx.x+blockIdx.x*threads;
    auto a=gu_code<A>(x,j),b=gu_code<B0>(x+N,j);
    l z=end32(join<A,B0>(a.a,b.a)),w=end32(join<A,B0>(a.b,b.b));
    y[j]={u(z%U),u(w%U)};y[N+j]={u(z%V0),u(w%V0)};
}
struct Grid {
    DeviceOps op;
    Device<Pair>src,tmp,coeff,inp,mid,dst;
    Device<u>mask;
    Device<Ultra>roots;Device<Data>third;
    explicit Grid(bool gu=false):op(gu?Shape{1,8,1,128,0}:Shape{1,2,0,128,0}),src(3*N),tmp(3*N),coeff(3*N),inp(2*N),mid(2*N),dst(2*N),mask(3*N),roots(1),third(1){
        auto table=new Ultra;
        table->init<U>(0);table->init<V0>(1);table->init<R>(2);
        roots.upload(table);delete table;
        Data d{};d.mod[pid<R>()].build<R>();third.upload(&d);
    }
    size_t bytes(){return src.count()+tmp.count()+coeff.count()+inp.count()+mid.count()+dst.count()+mask.count()+roots.count()+third.count()+op.ctx.count()+op.temporary();}
    void launch(cudaStream_t st,Marks*m=nullptr){
        auto mark=[&](int t){if(m)BZCHK(cudaEventRecord(m->e[t],st));};
        unroll<<<dim3(D/128,2,3),128,0,st>>>(src.p,mask.p,tmp.p,roots.p);
        inverse<<<dim3(T,2,3),threads,0,st>>>(tmp.p,coeff.p,op.ctx.p,third.p);mark(6);
        import_q<<<N/threads,threads,0,st>>>(coeff.p,inp.p);mark(7);
        op.run(inp.p,mid.p,0,st,m);
        if(op.s.out()==7)gu_export_p<<<N/threads,threads,0,st>>>(mid.p,dst.p);
        else export_p<<<N/threads,threads,0,st>>>(mid.p,dst.p);
        mark(8);
    }
};
}
