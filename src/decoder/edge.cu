// All operands on this interface are public model constants or ciphertexts.
// The diagonal bank uses exactly the same forward transform as the evaluator.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <vector>
#include <cstring>
using U=uint32_t;using D=uint64_t;
constexpr size_t N=65536, S=32768, B=64, H=4096;
__constant__ U primes[5];
struct Edge{
    U *w[3],*baby;
    int *coeff;
};
#define CHECK(z) do{cudaError_t edge_rc=(z);if(edge_rc!=cudaSuccess){fprintf(stderr,"edge CUDA %d %s\n",__LINE__,cudaGetErrorString(edge_rc));return __LINE__;}}while(0)
extern "C" int edge_start(Edge**pe,const U*q){
    Edge*e=new Edge{};*pe=e;
    CHECK(cudaMemcpyToSymbol(primes,q,20));
    CHECK(cudaMalloc(&e->baby,2*B*2*5*N*4));
    CHECK(cudaMalloc(&e->coeff,2*H*N*4));
    for(int j=0;j<3;j++)CHECK(cudaMalloc(&e->w[j],2*H*(j==2?3:5)*N*4));
    return 0;
}
extern "C" int edge_load(Edge*e,int k){
    const char*path[]={"tmp/ee/embed.i32","tmp/ee/normed.i32","tmp/ee/head.i32"};
    auto f=fopen(path[k],"rb");if(!f)return __LINE__;
    std::vector<int> t(64*N);
    for(size_t i=0;i<2*H;i+=64){
        if(fread(t.data(),4,t.size(),f)!=t.size())return __LINE__;
        CHECK(cudaMemcpy(e->coeff+i*N,t.data(),t.size()*4,cudaMemcpyHostToDevice));
    }
    assert(getc(f)==EOF);fclose(f);return 0;
}
__global__ void widen(const int* src,U*dst){
    int h=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
    int p=int(primes[h]),x=src[j]%p;
    dst[h*N+j]=x<0?x+p:x;
}
extern "C" int edge_prep(Edge*e,cudaStream_t st,U*dst,int k,int j){
    widen<<<dim3(256,k==2?3:5),256,0,st>>>(e->coeff+size_t(j)*N,dst);
    CHECK(cudaGetLastError());return 0;
}
extern "C" int edge_store(Edge*e,cudaStream_t st,U*src,int k,int j){
    size_t r=(k==2?3:5)*N;
    CHECK(cudaMemcpyAsync(e->w[k]+size_t(j)*r,src,r*4,cudaMemcpyDeviceToDevice,st));return 0;
}
extern "C" int edge_baby(Edge*e,cudaStream_t st,const U*src,size_t stride,int rows,int off){
    size_t r=rows*N;auto p=e->baby+2*off*r;
    CHECK(cudaMemcpy2DAsync(p,r*4,src,stride*4,r*4,2,cudaMemcpyDeviceToDevice,st));return 0;
}
template<int L,bool HEAD> __global__ void product(const U*__restrict__ weights,const U*__restrict__ baby,U* dst,size_t stride,int g,int page){
    constexpr size_t span=L*N;
    U r=blockIdx.y,p=primes[r];
    U off=blockDim.x*blockIdx.x+threadIdx.x+r*N;
    D b=0,a=0;
    #pragma unroll
    for(int m=0;m<(HEAD?1:2);m++){
        auto w=weights+(size_t(HEAD?page:m)*H+g*B)*span+off;
        auto src=baby+size_t(m)*B*2*span+off;
        #pragma unroll 8
        for(int j=0;j<64;j++){
            U t=w[j*span]%p;
            b+=D(t)*(src[2*j*span]%p);
            a+=D(t)*(src[(2*j+1)*span]%p);
        }
    }
    dst[off]=b%p;dst[off+stride]=a%p;
}
extern "C" int edge_dot(Edge*e,cudaStream_t st,U*dst,size_t stride,int k,int g,int page){
    if(k==2)product<3,true><<<dim3(256,3),256,0,st>>>(e->w[k],e->baby,dst,stride,g,page);
    else product<5,false><<<dim3(256,5),256,0,st>>>(e->w[k],e->baby,dst,stride,g,0);
    CHECK(cudaGetLastError());return 0;
}
// The weighted-entry public evaluation key is made in the CPU client.
extern "C" int edge_dj(void*ctx){
    auto f=fopen("tmp/dj","rb");if(!f)return __LINE__;
    U*base=*static_cast<U**>(ctx);
    std::vector<U>row(3*51*N);
    for(int i=0;i<64;i++){
        if(fread(row.data(),4,row.size(),f)!=row.size())return __LINE__;
        CHECK(cudaMemcpy(base+i*row.size(),row.data(),row.size()*4,cudaMemcpyHostToDevice));
    }
    assert(fgetc(f)==EOF);fclose(f);return 0;
}
