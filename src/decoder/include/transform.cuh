#pragma once
#include "plan.hpp"
namespace bz {
constexpr int threads=256;
#define BZ_ALL(j) for(int j=threadIdx.x;j<D;j+=threads)
#define DEV __device__ __forceinline__
}
#include "radix.cuh"
namespace bz {
template<u p>DEV void start_impl(const Pair*input,Pair*dest,const Data*c,u*v){
    constexpr int h=pid<p>();
    const int r=blockIdx.x,m=blockIdx.y;
    // launch separately by limb. Input is Q in parent coefficient order.
    BZ_ALL(j){
        const int i=r+j*T;
        u w=0;
        if constexpr(h<2){
            auto x=input[h*N+i];w=m?x.b:x.a;
        }else w=lift<p>(join<A,B0>(input[i].a,input[N+i].a),Q);
        v[rev(j)]=twist<p>(w,c,j);
    }
    __syncthreads();ntt<p,true>(v,c);
    BZ_ALL(j){
        auto&z=dest[(r*4+h)*D+j];(m?z.b:z.a)=v[j];
    }
}
__global__ void start(const Pair*in,Pair*out,const Data*c){
    __shared__ u t[D];
    switch(blockIdx.z){
        case 0:start_impl<A>(in,out,c,t);break;case 1:start_impl<B0>(in,out,c,t);break;
        case 2:if(!blockIdx.y)start_impl<U>(in,out,c,t);break;default:if(!blockIdx.y)start_impl<V0>(in,out,c,t);break;
    }
}
template<u p>DEV void prepack_impl(const int*coeff,u*weight,const Data*c,u*v){
    constexpr int h=pid<p>();const Shape s=c->s;
    int d=blockIdx.x,j=(d/2)%H,k=(d/D)%s.in,r=d/(D*s.in),g=j/s.baby;
    int row=s.wrow(r,g,k,j%s.baby,d%2);
    int off=c->inv[(row/(s.in*s.count()))%s.giant()];
    BZ_ALL(i)v[rev(i)]=twist<p>(signed_mod<p>(coeff[d*D+i]),c,i);
    __syncthreads();ntt<p,true>(v,c);
    BZ_ALL(i)weight[(row*2+h)*D+i]=mont<p>(v[slot(off,i,D)]);
}
__global__ void prepack(const int*coeff,u*weight,const Data*c){
    __shared__ u t[D];
    if(blockIdx.y)prepack_impl<B0>(coeff,weight,c,t);
    else prepack_impl<A>(coeff,weight,c,t);
}
// Extend one component from Q to QP without changing the two spectral Q rows.
template<bool gap>__global__ void extend_a(Pair*arr,const Data*c){
    __shared__ u x[D],y[D];int r=blockIdx.x;
    auto a=arr+r*D*4;
    BZ_ALL(i){x[i]=a[i].a;y[i]=a[i+D].a;}
    __syncthreads();ntt<A,false>(x,c);ntt<B0,false>(y,c);
    BZ_ALL(j){
        int i=rev(j);
        l v=join<A,B0>(undo<A>(x[j],c,i),undo<B0>(y[j],c,i));
        x[j]=twist<U>(lift<U>(v,Q),c,i);y[j]=twist<V0>(lift<V0>(v,Q),c,i);
    }
    __syncthreads();ntt<U,true>(x,c);ntt<V0,true>(y,c);
    BZ_ALL(i){a[2*D+i]={x[i],0};a[3*D+i]={y[i],0};}
}
__global__ void inverse_chunk(Pair*arr,const Data*c){
    // Inverse transform both members independently. Output still has four limbs.
    __shared__ u v[D];
    int r=blockIdx.y;auto a=arr+4*D*blockIdx.x+r*D;
    BZ_ALL(j)v[j]=blockIdx.z?a[j].b:a[j].a;
    __syncthreads();
    #define BZ_BACK(p) ntt<p,false>(v,c); BZ_ALL(j){int i=rev(j); (blockIdx.z?a[i].b:a[i].a)=undo<p>(v[j],c,i);}
    switch(r){case 0:BZ_BACK(A);break;case 1:BZ_BACK(B0);break;case 2:BZ_BACK(U);break;default:BZ_BACK(V0);break;}
    #undef BZ_BACK
}
DEV Pair drop_limb(Pair a,l x,l y,int h){
    return h?Pair{drop<B0>(a.a,x),drop<B0>(a.b,y)}:Pair{drop<A>(a.a,x),drop<A>(a.b,y)};
}
__global__ void export_q(const Pair*arr,Pair*out){
    int pos=blockIdx.y;
    int i=blockIdx.x*threads+threadIdx.x;
    auto a=arr+pos*4*D+i;
    l x=join<U,V0>(a[2*D].a,a[3*D].a),y=join<U,V0>(a[2*D].b,a[3*D].b);
    out[pos+i*T]=drop_limb(a[0],x,y,0);
    out[N+pos+i*T]=drop_limb(a[D],x,y,1);
}
}
