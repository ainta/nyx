// Evaluate both independent lookup tables or both head pages together.
// The coefficient upload scratch is free after preparation. Its first
// 128 * 2 * 5 * 65536 words hold the products consumed by the giant steps.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
using U=uint32_t;
struct Edge{
    U *w[3],*baby;
    int *coeff;
};
namespace t1both{
using D=unsigned long long;
constexpr int N=65536,B=64,H=4096;
static_assert(128*2*5*N<=2*H*N);
struct Mods{U p[5],r[5];D inv[5];};
__device__ __forceinline__ U canon(U x,U p,U r){
    U q=x-__umulhi(x,r)*p;
    return min(q,q-p);
}
__device__ __forceinline__ U reduce(D x,U p,D r){
    U q=U(x)-U(__umul64hi(x,r))*p;
    return min(q,q-p);
}
template<int Tiles,int L>
__global__ void __launch_bounds__(128) fused(
        const U* w0,const U* w1,const U* __restrict__ baby,
        U* __restrict__ out,const __grid_constant__ Mods mods){
    constexpr int S=L*N;
    static_assert(L==3||L==5);
    static_assert(64%Tiles==0);
    const unsigned r=blockIdx.y,off=r*N+blockIdx.x*128+threadIdx.x;
    const U p=mods.p[r],mu=mods.r[r];
    const int start=blockIdx.z*Tiles;
    D x[2][Tiles]={},y[2][Tiles]={};
    // p < 2^28, so 128 canonical products fit below 2^63.
    #pragma unroll 1
    for(int m=0;m<(L==5?2:1);m++){
        #pragma unroll 4
        for(int j=0;j<64;j++){
            const auto* b=baby+(2*(m*B+j))*S+off;
            const U a0=canon(b[0],p,mu),a1=canon(b[S],p,mu);
            #pragma unroll
            for(int k=0;k<2;k++){
                const auto* w=k?w1:w0;
                #pragma unroll
                for(int u=0;u<Tiles;u++){
                    const size_t pos=size_t(m*H+(start+u)*B+j)*S+off;
                    const U v=canon(w[pos],p,mu);
                    x[k][u]+=D(v)*a0;
                    y[k][u]+=D(v)*a1;
                }
            }
        }
    }
    #pragma unroll
    for(int k=0;k<2;k++){
        #pragma unroll
        for(int u=0;u<Tiles;u++){
            auto* a=out+2*(64*k+start+u)*S+off;
            a[0]=reduce(x[k][u],p,mods.inv[r]);
            a[S]=reduce(y[k][u],p,mods.inv[r]);
        }
    }
}
template<int L,int T>
inline void dot(const Edge* e,U* out,Mods q,cudaStream_t s){
    const U* x=L==5?e->w[0]:e->w[2];
    const U* y=L==5?e->w[1]:e->w[2]+size_t(H)*L*N;
    fused<T,L><<<dim3(N/128,L,64/T),128,0,s>>>(x,y,e->baby,out,q);
}
__global__ void same(const U* a,const U* b,size_t stride){
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(a[blockIdx.y*stride+i]!=b[blockIdx.y*gridDim.x*256+i])__trap();
}
}
extern "C" int t1_both(const Edge* e,cudaStream_t s,U* dst,size_t stride,int k,int g,int page,const U* mod,int check,int tile){
    using namespace t1both;
    if(k<0||k>2||g<0||g>63||page<0||page>int(k==2)||stride<5*N||!e->coeff)return -951;
    const int y=k==2?page:k;
    const int span=(k==2?3:5)*N;
    U* bank=reinterpret_cast<U*>(e->coeff);
    if(g==63 && y==0){
        Mods q{};
        for(int i=0;i<5;++i){
            U p=mod[i];
            if(p<3||p>=1u<<28||!(p&1))return -952;
            q.p[i]=p;q.r[i]=~U(0)/p;q.inv[i]=~D(0)/p;
        }
        if(tile==4){
            if(k==2)dot<3,4>(e,bank,q,s);
            else dot<5,4>(e,bank,q,s);
        }else if(tile==2){
            if(k==2)dot<3,2>(e,bank,q,s);
            else dot<5,2>(e,bank,q,s);
        }else return -953;
        if(cudaGetLastError()!=cudaSuccess)return -954;
    }
    auto* product=bank+2*(64*y+g)*span;
    if(check){
        same<<<dim3(span/256,2),256,0,s>>>(dst,product,stride);
        int rc=int(cudaStreamSynchronize(s));
        if(rc)return rc;
    }
    return int(cudaMemcpy2DAsync(dst,stride*4,product,span*4,span*4,2,cudaMemcpyDeviceToDevice,s));
}
