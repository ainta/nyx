#pragma once
#include "transform.cuh"
namespace bz {
// In each pass perform the inner product on the source secret(s) once per evaluation
// point, leaving P corrections in place for the inverse and the lift below.
enum Switch { IN, BABY, GIANT, BACK };
template<u p,Switch mode>DEV Pair mixed(const Pair*src,const Pair*key,const Data&ctx,int r,int y){
    Shape s=ctx.s;constexpr int h=pid<p>();
    if constexpr(mode==BACK)return operate<p>(ctx,src,key,r,y);
    if constexpr(mode==BABY){
        int k=r/s.count(),j=r%s.count();
        auto x=src[s.inoff(k,h,slot(ctx.baby[j],y,D))];
        auto v=dot<p>(x.a,key[s.inoff(j,h,y)]);
        if constexpr(h<2)v=plus_b<p>(v,mul<p>(x.b,mf<p>(P)));
        return v;
    }
    Pair v{};u b=0;
    for(int j=0;j<(mode==IN?T:s.giant());j++){
        int f=mode==IN?y:slot(ctx.giant[j],y,D);
        auto x=src[s.inoff(mode==IN?j:r*s.giant()+j,h,f)];
        auto t=key[s.inoff(mode==IN?s.es(r,j):j,h,y)];
        v=plus<p>(v,dot<p>(x.a,t));
        if constexpr(h<2)if(mode!=IN||j==r*T/s.in)b=add<p>(b,x.b);
    }
    if constexpr(h<2)v=plus_b<p>(v,mul<p>(b,mf<p>(P)));
    return v;
}
template<Switch mode>__global__ void apply(const Pair*src,const Pair*key,Pair*dest,const Data*c){
    int y=blockIdx.x*threads+threadIdx.x;
    int r=blockIdx.y,h=blockIdx.z;
    Pair t{};
    switch(h){
        case 0:t=mixed<A,mode>(src,key,*c,r,y);break;case 1:t=mixed<B0,mode>(src,key,*c,r,y);break;
        case 2:t=mixed<U,mode>(src,key,*c,r,y);break;default:t=mixed<V0,mode>(src,key,*c,r,y);break;
    }
    dest[(r*4+h)*D+y]=t;
}
// Compute the quotient by P in the transformed domain. The P remainder undergoes
// inverse and forward transforms, with the same bit-reversal on each side.
template<int width>__global__ void divide(const Pair*src,Pair*dest,const Data*ctx){
    __shared__ u x[D],y[D];
    int m=blockIdx.y,r=blockIdx.x;
    auto a=src+4*D*r;
    BZ_ALL(i){x[i]=m?a[2*D+i].b:a[2*D+i].a;y[i]=m?a[3*D+i].b:a[3*D+i].a;}
    __syncthreads();ntt<U,false>(x,ctx);ntt<V0,false>(y,ctx);
    BZ_ALL(j){
        int i=rev(j);l rem=join<U,V0>(undo<U>(x[j],ctx,i),undo<V0>(y[j],ctx,i));
        x[j]=twist<A>(lift<A>(rem,P),ctx,i);
        y[j]=twist<B0>(lift<B0>(rem,P),ctx,i);
    }
    __syncthreads();ntt<A,true>(x,ctx);ntt<B0,true>(y,ctx);
    constexpr u ia=mf<A>(power(P%A,A-2,A)),ib=mf<B0>(power(P%B0,B0-2,B0));
    auto dst=dest+width*D*r;
    BZ_ALL(i){
        auto left=a[i],right=a[i+D];
        (m?dst[i].b:dst[i].a)=mul<A>(sub<A>(m?left.b:left.a,x[i]),ia);
        (m?dst[D+i].b:dst[D+i].a)=mul<B0>(sub<B0>(m?right.b:right.a,y[i]),ib);
    }
}
// Flatten to consecutive outputs and reuse each pair of shifted inputs across L weights.
template<int L,u p>DEV void products(const u*__restrict__ W,const Pair*__restrict__ x,Pair*__restrict__ res,int n){
    static_assert((l(p)-1)*64<(l(1)<<32));
    constexpr int h=pid<p>();
    int y=threadIdx.x+blockIdx.x*threads;
    int t=L*blockIdx.y;
    W+=(t*n*2+h)*D+y;x+=h*D+y;res+=(4*t+h)*D+y;
    Pair acc[L]{};
    for(int b=0;b<n;b+=64){
        l a[L]{},c[L]{};
        #pragma unroll 8
        for(int j=0;j<64;j++){
            Pair z=x[2*D*(b+j)];
            #pragma unroll
            for(int k=0;k<L;k++){
                u w=W[2*D*(b+j+k*n)];
                a[k]+=l(w)*z.a;c[k]+=l(w)*z.b;
            }
        }
        #pragma unroll
        for(int k=0;k<L;k++)acc[k]=plus<p>(acc[k],scale<p>(a[k],c[k]));
    }
    #pragma unroll
    for(int k=0;k<L;k++)res[k*4*D]=acc[k];
}
template<int L>__global__ void matmul(const u*W,const Pair*x,Pair*out,int n){
    if(blockIdx.z)products<L,B0>(W,x,out,n);else products<L,A>(W,x,out,n);
}
__global__ void pollution(u*p){int i=blockIdx.x*blockDim.x+threadIdx.x;p[i]=i*16777619+19;}
}
