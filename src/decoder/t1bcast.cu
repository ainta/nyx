// Layout of the existing weighted evaluation key, private to the server
// process. Every 64-column orbit consumes the same pair of input words
// at step k. Reorder the three weights together so both sums are unchanged.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
using U=uint32_t;
using D=unsigned long long;
constexpr int N=65536,R=51,L=R*N;
struct Table{const U *p,*map;int lo,k;};
__constant__ U bprime[R];
__constant__ D brecip[R];
__global__ void invert_rows(const U* map,unsigned char* back){
    const int i=blockIdx.x*256+threadIdx.x;
    D seen=0;
    for(int h=0;h<64;++h){
        U u=map[h*N+i];
        if((u>>6)!=(U(i)>>6))__trap();
        U k=u&63;
        seen|=1ull<<k;
        back[k*N+i]=h;
    }
    if(seen!=~0ull)__trap();
}
template<bool Pack>
__global__ void transpose_key(const U* __restrict__ p,const unsigned char* __restrict__ back,
                               U* __restrict__ dest){
    const int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y,g=blockIdx.z,j=r*N+i;
    int h[8];
    #pragma unroll
    for(int u=0;u<8;u++)h[u]=back[(8*g+u)*N+i];
    #pragma unroll
    for(int plane=0;plane<3;plane++){
        U x[8];
        #pragma unroll
        for(int u=0;u<8;u++){
            const U word=p[(3*h[u]+plane)*L+j];
            if(word>=bprime[r])__trap();
            x[u]=word;
        }
        if constexpr(Pack){
            #pragma unroll
            for(int u=0;u<7;u++)
                dest[((3*g+plane)*7+u)*L+j]=(x[u]>>(4*u))|(x[u+1]<<(28-4*u));
        }else{
            auto v=reinterpret_cast<uint4*>(dest);
            #pragma unroll
            for(int u=0;u<2;u++)
                v[((3*g+plane)*2+u)*L+j]=make_uint4(x[4*u],x[4*u+1],x[4*u+2],x[4*u+3]);
        }
    }
}
template<bool Pack>
__device__ __forceinline__ void decode8(const U* __restrict__ p,int t,int j,U(&x)[8]){
    if constexpr(Pack){
        U z[7];
        #pragma unroll
        for(int i=0;i<7;i++)z[i]=__ldg(p+(7*t+i)*L+j);
        x[0]=z[0]&0x0fffffffu;
        #pragma unroll
        for(int i=1;i<7;i++)x[i]=__funnelshift_r(z[i-1],z[i],32-4*i)&0x0fffffffu;
        x[7]=z[6]>>4;
    }else{
        auto v=reinterpret_cast<const uint4*>(p);
        #pragma unroll
        for(int i=0;i<2;i++){
            auto word=__ldg(v+(2*t+i)*L+j);
            x[4*i]=word.x;x[4*i+1]=word.y;x[4*i+2]=word.z;x[4*i+3]=word.w;
        }
    }
}
__device__ __forceinline__ U mod(D x,U q,D inv){
    U v=U(x-__umul64hi(x,inv)*q);
    return v>=q?v-q:v;
}
template<bool Pack,bool Check>
__global__ void bcast_bank(const U* __restrict__ p,const U* __restrict__ x,U* __restrict__ y,int stride){
    __shared__ uint2 slot[256];
    const int j=blockIdx.x*256+threadIdx.x,r=j/N,base=threadIdx.x&~63;
    const U q=bprime[r];const D inv=brecip[r];
    slot[threadIdx.x]=make_uint2(mod(x[j],q,inv),mod(x[stride+j],q,inv));
    __syncthreads();
    D v=0,z=0,w=0;
    #pragma unroll 2
    for(int g=0;g<8;g++){
        U d[8],b[8],a[8];
        decode8<Pack>(p,3*g,j,d);
        decode8<Pack>(p,3*g+1,j,b);
        decode8<Pack>(p,3*g+2,j,a);
        #pragma unroll
        for(int k=0;k<8;k++){
            uint2 u=slot[base+8*g+k];
            v+=D(u.x)*d[k];z+=D(u.y)*b[k];w+=D(u.y)*a[k];
        }
    }
    // All three sums are below 64 * 2^56. No intermediate rounding.
    const U sum=mod(v,q,inv)+mod(z,q,inv);
    const U b=sum>=q?sum-q:sum,a=mod(w,q,inv);
    if constexpr(Check){if(y[j]!=b||y[stride+j]!=a)__trap();}
    else{y[j]=b;y[stride+j]=a;}
}
}
extern "C" int broadcast_start(const void* handle,cudaStream_t s,const U* primes,int mode,void** dest){
    auto t=static_cast<const Table*>(handle);
    if(!t||t->lo!=63||t->k!=64||(mode!=1&&mode!=2))return -900;
    D mul[R];
    for(int j=0;j<R;j++){
        if(primes[j]<3||primes[j]>=(1u<<28))return -901;
        mul[j]=~0ull/primes[j];
    }
    if(cudaMemcpyToSymbol(bprime,primes,R*4)!=cudaSuccess ||
       cudaMemcpyToSymbol(brecip,mul,R*8)!=cudaSuccess)return -902;
    unsigned char* inv=nullptr;
    if(cudaMalloc(&inv,64*N)!=cudaSuccess)return -903;
    if(cudaMalloc(dest,4ull*L*24*(mode==1?8:7))!=cudaSuccess)return -904;
    invert_rows<<<N/256,256,0,s>>>(t->map,inv);
    auto dst=static_cast<U*>(*dest);
    dim3 grid(N/256,R,8);
    if(mode==1)transpose_key<false><<<grid,256,0,s>>>(t->p,inv,dst);
    else transpose_key<true><<<grid,256,0,s>>>(t->p,inv,dst);
    if(cudaGetLastError()!=cudaSuccess||cudaStreamSynchronize(s)!=cudaSuccess)return -905;
    return int(cudaFree(inv));
}
extern "C" int broadcast_apply(const U* p,cudaStream_t s,D stride,const U* x,U* y,int rows,int mode,int test){
    if(!p||stride!=64ull*N||x==y||(rows!=41&&rows!=49&&rows!=51)||(mode!=1&&mode!=2))return -906;
    if(mode==1){
        if(test)bcast_bank<false,true><<<rows*N/256,256,0,s>>>(p,x,y,int(stride));
        else bcast_bank<false,false><<<rows*N/256,256,0,s>>>(p,x,y,int(stride));
    }else{
        if(test)bcast_bank<true,true><<<rows*N/256,256,0,s>>>(p,x,y,int(stride));
        else bcast_bank<true,false><<<rows*N/256,256,0,s>>>(p,x,y,int(stride));
    }
    if(test&&cudaStreamSynchronize(s)!=cudaSuccess)return -907;
    return int(cudaGetLastError());
}
