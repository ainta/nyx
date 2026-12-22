// Recreate only the transmitted selector's public c1 pages. The untouched
// library generates the ChaCha20 blocks. The CPU checks the whole first frame.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include "chacha.cuh"
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
namespace t1frame {
using U=uint32_t;
using D=unsigned long long;
constexpr int N=65536,T=256;
struct Prime { D p,rem,inv; };
struct Moduli { Prime row[5]; };
template<bool ForceScan>
__global__ void expand(const U* __restrict__ seed, U* __restrict__ a,U* __restrict__ b, Moduli table) {
    // One CTA consumes a complete row, in PRNG order even after a rejection.
    using Scan=cub::BlockScan<int,T>;
    __shared__ typename Scan::TempStorage scratch;
    unsigned i=threadIdx.x,r=blockIdx.x;
    auto q=table.row[r%5];
    U* out=(r<5?a:b)+(r%5)*N;
    int offset=0;
    for(D ctr=i;offset<N;ctr+=T){
        U stream[16],y[8];
        pc::chacha::chacha_r<20>(seed+8*r,U(ctr),U(ctr>>32),0,0x47425244u,stream);
        int mask=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            D v=D(stream[2*k])|(D(stream[2*k+1])<<32);
            mask|=int(v>=q.rem)<<k;
            D x=v-__umul64hi(v,q.inv)*q.p;
            y[k]=U(x>=q.p?x-q.p:x);
        }
        int start=i*8,accepted=T*8;
        if(ForceScan||__syncthreads_or(mask!=255)){
            Scan(scratch).ExclusiveSum(__popc(mask),start,accepted);
            __syncthreads();
        }
        if(mask==255 && offset+start+8<=N && (start+offset)%8==0){
            auto dst=reinterpret_cast<uint4*>(out+offset+start);
            dst[0]=make_uint4(y[0],y[1],y[2],y[3]);
            dst[1]=make_uint4(y[4],y[5],y[6],y[7]);
        }else{
            int pos=offset+start;
            #pragma unroll
            for(int k=0;k<8;k++)if((mask>>k)&1){
                if(pos<N)out[pos]=y[k];
                ++pos;
            }
        }
        offset+=accepted;
    }
}
}
using namespace t1frame;
extern "C" int t1_public_frame(cudaStream_t s,const U* host,U* seed,U* a,U* b,const uint64_t* mod,const U* reference){
    Moduli table;
    for(int i=0;i<5;++i){
        D p=mod[i];
        if(p<3 || p>=1ull<<28 || !(p&1))return -1;
        table.row[i]={p,(~D(0)%p+1)%p,~D(0)/p};
    }
    if(cudaMemcpyAsync(seed,host,320,cudaMemcpyHostToDevice,s)!=cudaSuccess)return -2;
    for(int test=reference?1:0;test>=0;test--){
        if(test)expand<true><<<10,T,0,s>>>(seed,a,b,table);
        else expand<false><<<10,T,0,s>>>(seed,a,b,table);
        if(cudaGetLastError()!=cudaSuccess)return -3;
        if(reference){
            std::vector<U> got(10*N);
            for(int i=0;i<2;++i)if(cudaMemcpyAsync(got.data()+i*5*N,i?b:a,5*N*4,cudaMemcpyDeviceToHost,s)!=cudaSuccess)return -4;
            if(cudaStreamSynchronize(s)!=cudaSuccess)return -5;
            if(!std::equal(got.begin(),got.end(),reference))return -6;
        }
    }
    return 0;
}
