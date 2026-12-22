#pragma once
// Two alternatives to 8-byte coefficients in the cached weight table.
// Pack signed input coefficients exactly into 16 or 24 bits before online NTT,
// or pack each group of 16 transformed residues into 13 striped 32-bit words.
namespace bz {
using i16=int16_t;
using i8=int8_t;
static_assert(A<(1u<<26)&&B0<(1u<<26));
constexpr int block=256;
static_assert(threads==block);
template<bool small>__global__ void compact(const int*input,i16*compact0,i8*compact1,u*fail){
    int i=blockIdx.x*block+threadIdx.x;
    int x=input[i];compact0[i]=i16(x);
    if constexpr(small){if(x!=int(i16(x)))atomicOr(fail,1u);}
    else{
        compact1[i]=i8(x>>16);
        if(x!=int(i8(x>>16))*65536+int(uint16_t(x)))atomicOr(fail,2u);
    }
}
template<bool small,u p>DEV void unpack_impl(const i16*lo,const i8*hi0,u*weight,const Data*c,u*v){
    constexpr int h=pid<p>();const Shape s=c->s;
    int d=blockIdx.x,j=(d/2)%H,k=(d/D)%s.in,r=d/(D*s.in),g=j/s.baby;
    int row=s.wrow(r,g,k,j%s.baby,d%2);
    int off=c->inv[(row/(s.in*s.count()))%s.giant()];
    BZ_ALL(i){
        int a=lo[d*D+i];
        if constexpr(!small)a=int(uint16_t(a))+int(hi0[d*D+i])*65536;
        v[i]=u(a<0?a+int(p):a);
    }
    __syncthreads();ntt<p,true>(v,c);
    BZ_ALL(i)weight[(row*2+h)*D+i]=mont<p>(v[slot(off,i,D)]);
}
template<bool small>__global__ void unpack(const i16*lo,const i8*hi0,u*weight,const Data*c){
    __shared__ u t[D];
    if(blockIdx.y)unpack_impl<small,B0>(lo,hi0,weight,c,t);
    else unpack_impl<small,A>(lo,hi0,weight,c,t);
}
__global__ void pack26(const u*in,u*out){
    int r=blockIdx.x/(D/block),t=blockIdx.x%(D/block);
    int y=t*block+threadIdx.x,h=blockIdx.y;
    in+=((r*16)*2+h)*D+y;
    out+=(((r*2+h)*(D/block)+t)*13)*block+threadIdx.x;
    u z[13]{};
    #pragma unroll
    for(int i=0;i<16;i++){
        u x=in[i*2*D];int b=(26*i)&31,j=(26*i)>>5;
        z[j]|=x<<b;
        if(b>6)z[j+1]|=x>>(32-b);
    }
    #pragma unroll
    for(int j=0;j<13;j++)out[j*block]=z[j];
}
template<u p>DEV void packed_inner(const u*__restrict__ w,const Pair*__restrict__ x,Pair*__restrict__ out,int n){
    int r=blockIdx.y,t=blockIdx.x,h=pid<p>(),y=t*block+threadIdx.x;
    w+=(((r*(n/16)*2+h)*(D/block)+t)*13)*block+threadIdx.x;
    x+=h*D+y;
    Pair acc{};
    for(int g=0;g<n;g+=64){
        l a=0,c=0;
        #pragma unroll 1
        for(int j=0;j<4;j++){
            u z[13];
            #pragma unroll
            for(int k=0;k<13;k++)z[k]=w[k*block];
            #pragma unroll
            for(int i=0;i<16;i++){
                int b=(i*26)&31,k=(i*26)>>5;
                u q=z[k]>>b;if(b>6)q|=z[k+1]<<(32-b);
                q&=(1u<<26)-1;
                Pair v=x[i*2*D];
                a+=l(q)*v.a;c+=l(q)*v.b;
            }
            w+=2*13*D;x+=16*2*D;
        }
        acc=plus<p>(acc,scale<p>(a,c));
    }
    out[(4*r+h)*D+y]=acc;
}
__global__ void packed(const u*w,const Pair*x,Pair*y,int n){
    if(blockIdx.z)packed_inner<B0>(w,x,y,n);
    else packed_inner<A>(w,x,y,n);
}
}
