// One encrypted weighted transform on the small, freshly raised pair.
// Test key generation and diagnostic access are outside the timed entry.
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdio>
using U=uint32_t;using D=unsigned long long;
constexpr int N=65536,K=16,R=51,L=R*N;
struct Table{
    U *p,*map;int lo,k;
};
__constant__ U Q[64];
__constant__ D invQ[64];
#define CHECK(X) do{auto e=(X);if(e!=cudaSuccess){fprintf(stderr,"CZ line %d %s\n",__LINE__,cudaGetErrorString(e));return __LINE__;}}while(0)
__host__ __device__ inline U modpow(U x,U e,U m){
    D a=x,r=1;
    while(e){if(e&1)r=(r*a)%m;a=(a*a)%m;e>>=1;}
    return U(r);
}
__global__ void validate(const U *roots,const U *perm,U power,U *count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int r=j/N,i=j%N;
    if(modpow(roots[j],power,Q[r])!=roots[r*N+perm[N+i]]%Q[r])atomicAdd(count,1);
}
extern "C" int dj_begin(Table** dest,const U* q,const U* roots,void* stream,U stride,int *lo){
    auto s=(cudaStream_t)stream;
    auto t=new Table{};const int K=N/(2*stride);t->k=K;*dest=t;
    std::vector<D> inv(R);
    for(int j=0;j<R;j++){if(q[j]>=(1u<<28))return __LINE__;inv[j]=~0ull/q[j];}
    CHECK(cudaMemcpyToSymbol(Q,q,R*4));CHECK(cudaMemcpyToSymbol(invQ,inv.data(),R*8));
    std::vector<U> map(K*N),x(N);
    CHECK(cudaMemcpy(x.data(),roots,N*4,cudaMemcpyDeviceToHost));
    std::unordered_map<U,U> where;
    for(U i=0;i<N;i++){where[x[i]%q[0]]=i;map[i]=i;}
    if(where.size()!=N)return __LINE__;
    U e=modpow(5,stride,2*N);
    U mask=0;
    for(U i=0;i<N;i++){
        auto it=where.find(modpow(x[i],e,q[0]));
        if(it==where.end())return __LINE__;
        map[N+i]=it->second;mask|=i^it->second;
    }
    for(int l=2;l<K;l++)for(U i=0;i<N;i++)map[l*N+i]=map[N+map[(l-1)*N+i]];
    for(U i=0;i<N;i++)if(map[N+map[(K-1)*N+i]]!=i)return __LINE__;
    *lo=t->lo=mask;
    CHECK(cudaMalloc(&t->p,size_t(3)*L*K*4));CHECK(cudaMalloc(&t->map,K*N*4));
    CHECK(cudaMemcpy(t->map,map.data(),K*N*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemset(t->p,0,4));
    validate<<<L/256,256,0,s>>>((const U*)roots,t->map,e,t->p);
    CHECK(cudaGetLastError());CHECK(cudaStreamSynchronize(s));
    U fails=0;CHECK(cudaMemcpy(&fails,t->p,4,cudaMemcpyDeviceToHost));
    if(fails){fprintf(stderr,"%u rotation mismatches\n",fails);return __LINE__;}
    return 0;
}
// (d, b' + d sigma(s_sparse), a') with (b',a') fresh encryptions of zero.
__global__ void fill(U* dst,const U *map,const U* pt,const U *sk,const U *zero,int S){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int r=j/N,i=j%N;
    U q=Q[r],k=r*N+map[i];D d=pt[j]%q;
    dst[j]=d;
    dst[L+j]=(zero[j]+d*sk[S+k])%q;
    dst[2*L+j]=zero[S+j]%q;
}
extern "C" int dj_fill(Table* t,void *stream,int b,D stride,const void* pt,const void *sk,const void *zero){
    if(stride<L||stride>(1ull<<27)||b<0||b>=t->k)return __LINE__;
    fill<<<L/256,256,0,(cudaStream_t)stream>>>(t->p+3*L*b,t->map+N*b,(const U*)pt,(const U*)sk,(const U*)zero,int(stride));
    CHECK(cudaGetLastError());return 0;
}
__device__ __forceinline__ U rem(D acc,U q,D inv){
    U r=U(acc-__umul64hi(acc,inv)*q);return r>=q?r-q:r;
}
template<bool WARP> __global__ void weighted(const U* __restrict__ p,const U* __restrict__ map,
            const U* __restrict__ x,U* __restrict__ y,int S){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int r=j/N,i=j%N;
    U b=0,a=0;
    if constexpr(WARP){b=x[j];a=x[S+j];}
    D v=0,w=0,z=0;
    #pragma unroll
    for(int l=0;l<K;l++){
        int h=map[l*N+i];U u,t;
        if constexpr(WARP){
            u=__shfl_sync(~0u,b,h&31);
            t=__shfl_sync(~0u,a,h&31);
        }else{u=x[r*N+h];t=x[S+r*N+h];}
        auto d=p+3*L*l+j;
        v+=D(u)*d[0];z+=D(t)*d[L];
        w+=D(t)*d[2*L];
    }
    U s=rem(v,Q[r],invQ[r])+rem(z,Q[r],invQ[r]);y[j]=s>=Q[r]?s-Q[r]:s;y[S+j]=rem(w,Q[r],invQ[r]);
}
template<int K> __global__ void large_bank(const U* __restrict__ p,const U* __restrict__ map,const U* __restrict__ x,U* __restrict__ y,int S){
    constexpr int W=256;
    __shared__ U slot[2*W];
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int r=j/N,i=j%N;
    // Canonicalize both components. For K<=64 each 64-bit accumulator stays below 2^62.
    U b=rem(x[j],Q[r],invQ[r]),a=rem(x[S+j],Q[r],invQ[r]);
    if constexpr(K>32){slot[threadIdx.x]=b;slot[W+threadIdx.x]=a;__syncthreads();}
    D v=0,w=0,z=0;
    #pragma unroll 16
    for(int l=0;l<K;l++){
        int h=map[l*N+i];U u,t;
        if constexpr(K<=32){
            u=__shfl_sync(~0u,b,h&31);t=__shfl_sync(~0u,a,h&31);
        }else{
            u=slot[h&(W-1)];t=slot[W+(h&(W-1))];
        }
        auto d=p+3*L*l+j;
        v+=D(u)*d[0];z+=D(t)*d[L];w+=D(t)*d[2*L];
    }
    U s=rem(v,Q[r],invQ[r])+rem(z,Q[r],invQ[r]);y[j]=s>=Q[r]?s-Q[r]:s;y[S+j]=rem(w,Q[r],invQ[r]);
}
extern "C" int dj_apply(Table* t,void *stream,D stride,const void *x,void *y){
    if(x==y||stride<L||stride>(1ull<<27)||t->lo>=t->k)return __LINE__;
    if(t->k==16)weighted<true><<<L/256,256,0,(cudaStream_t)stream>>>(t->p,t->map,(const U*)x,(U*)y,int(stride));
    else if(t->k==32)large_bank<32><<<L/256,256,0,(cudaStream_t)stream>>>(t->p,t->map,(const U*)x,(U*)y,int(stride));
    else if(t->k==64)large_bank<64><<<L/256,256,0,(cudaStream_t)stream>>>(t->p,t->map,(const U*)x,(U*)y,int(stride));
    else return __LINE__;
    CHECK(cudaGetLastError());return 0;
}
extern "C" int dj_end(Table* t){
    CHECK(cudaFree(t->p));CHECK(cudaFree(t->map));delete t;return 0;
}
