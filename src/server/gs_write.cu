// All operands refer to the same n32sph ring and a single trial.  The hot
// destination is a full-size register.  The live copy has no inactive rows.
// Compiled into libt1hs_opt.so alongside hs_opt.cu and gs_lift.cu.
#include <cstdint>
#include <cuda_runtime.h>
#include <algorithm>
namespace gswrite {
using U=uint32_t;
using Wide=unsigned long long;
constexpr int N=65536;
struct Page{const U* src;const U* mask;U* live;U* hot;};
struct Job{Page page[48];U q[24];Wide reciprocal[24];};
__device__ __forceinline__ U plus_product(U a,U b,U y,U q,Wide r){
    Wide z=Wide(a)*b+y;
    U v=U(z)-U(__umul64hi(z,r))*q;
    return v>=q?v-q:v;
}
template<int Count,bool Check>
__global__ void fused_write(const __grid_constant__ Job job){
    Page p=job.page[(Count==23?0:16)+blockIdx.z];
    const U row=blockIdx.y;
    const U i=row*N+4*(blockIdx.x*128+threadIdx.x);
    const U q=job.q[row];
    const Wide r=job.reciprocal[row];
    const auto c=*(const uint4*)(p.mask+i);
    #pragma unroll
    for(int k=0;k<2;k++){
        const auto x=*(const uint4*)(p.src+i+k*64*N);
        auto* current=(uint4*)(p.live+i+k*Count*N);
        auto* out=(uint4*)(p.hot+i+k*64*N);
        const auto y=*current;
        auto z=make_uint4(plus_product(x.x,c.x,y.x,q,r),plus_product(x.y,c.y,y.y,q,r),
                          plus_product(x.z,c.z,y.z,q,r),plus_product(x.w,c.w,y.w,q,r));
        if constexpr(Check){
            const uint4 v=*out;
            if(v.x!=z.x||v.y!=z.y||v.z!=z.z||v.w!=z.w)__trap();
        }else *out=z;
        *current=z;
    }
}
}
using namespace gswrite;
extern "C" int gs_gg_write(const Page* pages,const U* primes,cudaStream_t s,int test){
    Job J;
    std::copy_n(pages,48,J.page);
    for(int j=0;j<24;j++){
        if(primes[j]>=0x80000000u||primes[j]%2==0||primes[j]<3)return -796;
        J.q[j]=primes[j];
        J.reciprocal[j]=(~Wide(0))/primes[j];
    }
    dim3 keys(128,23,16),values(128,7,32);
    if(test){
        fused_write<23,true><<<keys,128,0,s>>>(J);
        fused_write<7,true><<<values,128,0,s>>>(J);
        if(cudaStreamSynchronize(s)!=cudaSuccess)return -797;
    }else{
        fused_write<23,false><<<keys,128,0,s>>>(J);
        fused_write<7,false><<<values,128,0,s>>>(J);
    }
    return int(cudaGetLastError());
}
