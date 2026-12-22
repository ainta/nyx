// Original physical bank stride, limited public Q prefix for the G/U lift.
// The underlying 51-prime table is identical for both lift heights.
// Compiled into libt1hs_opt.so alongside hs_opt.cu and gs_write.cu.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
using U=uint32_t;
using D=unsigned long long;
constexpr int N=65536,R=51,T=49,L=R*N;
struct Table{U*p,*map;int lo,k;};
__constant__ U prime[T];
__constant__ D inv[T];
__device__ __forceinline__ U residue(D x,U q,D r){
    U a=U(x-__umul64hi(x,r)*q);return a>=q?a-q:a;
}
template<bool Check> __global__ void gs_bank(const U*__restrict__ p,const U*__restrict__ map,
                                              const U*__restrict__ x,U*__restrict__ y,int stride){
    __shared__ U slot[512];
    const int j=blockIdx.x*256+threadIdx.x,r=j/N,i=j%N;
    const U q=prime[r];const D m=inv[r];
    slot[threadIdx.x]=residue(x[j],q,m);
    slot[256+threadIdx.x]=residue(x[stride+j],q,m);
    __syncthreads();
    D v=0,z=0,w=0;
    #pragma unroll 16
    for(int k=0;k<64;k++){
        const int h=map[k*N+i]&255;
        const U u=slot[h],t=slot[256+h];
        auto d=p+3*L*k+j;
        v+=D(u)*d[0];z+=D(t)*d[L];w+=D(t)*d[2*L];
    }
    U sum=residue(v,q,m)+residue(z,q,m);
    U a=sum>=q?sum-q:sum,b=residue(w,q,m);
    if constexpr(Check){if(y[j]!=a||y[stride+j]!=b)__trap();}
    else{y[j]=a;y[stride+j]=b;}
}
}
extern "C" int gs_begin(const U* q){
    D r[T];
    for(int i=0;i<T;i++){if(q[i]<3||q[i]>=(1u<<28))return -832;r[i]=~0ull/q[i];}
    if(cudaMemcpyToSymbol(prime,q,T*sizeof(U))!=cudaSuccess)return -833;
    return int(cudaMemcpyToSymbol(inv,r,sizeof(r)));
}
extern "C" int gs_apply(void* raw,cudaStream_t s,D stride,const U* x,U* y,int check){
    const auto t=static_cast<const Table*>(raw);
    if(stride!=64ull*N||x==y||t->k!=64||t->lo>=64)return -834;
    if(check){
        gs_bank<true><<<T*N/256,256,0,s>>>(t->p,t->map,x,y,int(stride));
        return int(cudaStreamSynchronize(s));
    }
    gs_bank<false><<<T*N/256,256,0,s>>>(t->p,t->map,x,y,int(stride));
    return int(cudaGetLastError());
}
