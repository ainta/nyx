// Public-length update of packed attention constants. This code only reads public tables.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <array>
using U=uint32_t;
using D=uint64_t;
constexpr int N=65536;
struct Bank {
    U primes[23];
    U* source[16];
    U* out[29];
    U* now;
};
__device__ __forceinline__ U col(U i,U g){
    U j=__brev(i)>>16;
    return __brev((((2*j+1)*g)>>1)&65535u)>>16;
}
__device__ __forceinline__ U add(U a,U b,U q){
    U r=a+b;return r>=q?r-q:r;
}
__global__ void em_public(Bank b,U j,U k0,U k1,U k2){
    const U i=threadIdx.x+blockIdx.x*blockDim.x,h=blockIdx.y;
    // One writer. All layer reads are ordered after this kernel on the compute stream.
    if(!h&&!i){ b.now[0]=j;b.now[1]=k0;b.now[2]=k2; }
    if(h<61){
        const U table=h<23?1:h<42?2:3;
        const U r=h<23?h:h<42?h-23:h-42;
        const U stride=table==1?23:19;
        const U t=r*N+i;
        const U z=b.source[table][(j*stride+r)*1024+(i>>6)];
        // Separate sign and 512-slot factors are much smaller than one full mask per position.
        b.out[table-1][t]=(table==1)?D(z)*b.source[0][t]%b.primes[r]:z;
    }else{
        const U table=h<78?4:5,r=h<78?h-61:h-78;
        const U* v=b.source[table]+r*N;
        U dst=table==4?7:9,t=r*N+i;
        b.out[dst][t]=v[col(i,k0)];
        b.out[dst+1][t]=v[col(i,k1)];
    }
}
__global__ void em_layer(Bank b,U ix){
    U j=b.now[0],k0=b.now[1],k1=b.now[2];
    const U i=threadIdx.x+blockIdx.x*blockDim.x,h=blockIdx.y;
    const U p=h/14,r=h%14,q=b.primes[r],width=p==4?12:14,t=r*N+i;
    const U* v=b.source[6+2*p]+(p==4?ix:2*ix)*width*N+r*N;
    const U c=b.source[7+2*p][((ix*512+j)*width+r)*128+(i>>9)];
    const U a=v[i],y=p==4?v[col(i,k1)]:v[width*N+col(i,k0)];
    const U d=p==4?(a>=y?a-y:a+q-y):add(a,y,q);
    b.out[p==4?15:25+p][t]=add(d,c,q);
}
U perm(U j){
    U p=5,z=1;
    for(U t=64*((512-j)&511);t;t>>=1,p=p*p&131071)if(t&1)z=z*p&131071;
    return z;
}
#define EK(call) do {cudaError_t code=(call);if(code!=cudaSuccess){fprintf(stderr,"EK %s at line %d\n",cudaGetErrorString(code),__LINE__);return int(code);}}while(0)
struct Bundle {
    Bank gpu;
    std::array<size_t,16>size;
    size_t bytes=0;
    int start(const U* qs,const U* rs,U** target){
        std::ifstream file("tmp/ee/embank.txt");int groups;file>>groups;assert(groups==16);
        for(int i=0;i<23;i++){
            U q,r;file>>q>>r;assert(q>0&&r>0);
            if(qs)assert(q==qs[i]&&r==rs[i]);
            gpu.primes[i]=q;
        }
        for(int i=0;i<29;i++)gpu.out[i]=target[i];
        FILE* input=fopen("tmp/ee/embank.ntt","rb");assert(input);
        std::vector<U>buf(1<<22);
        for(int i=0;i<16;i++){
            std::string name;int rows,n,k;file>>name>>rows>>n>>k;
            assert(n>0&&rows>0&&k>0&&k<=23);
            size[i]=size_t(rows)*n*k;bytes+=size[i]*4;
            U*& ptr=gpu.source[i];EK(cudaMalloc(&ptr,size[i]*4));
            for(size_t off=0;off<size[i];off+=buf.size()){
                size_t len=std::min(buf.size(),size[i]-off);
                assert(fread(buf.data(),4,len,input)==len);
                EK(cudaMemcpy(ptr+off,buf.data(),4*len,cudaMemcpyHostToDevice));
            }
        }
        assert(getc(input)==EOF);fclose(input);assert(bytes==1751121920);
        EK(cudaMalloc(&gpu.now,3*sizeof(U)));bytes+=3*sizeof(U);
        return 0;
    }
    ~Bundle(){cudaFree(gpu.now);for(auto p:gpu.source)cudaFree(p);}
};
extern "C" int em_start(void** addr,U** target,U* qs,U* rs,size_t* bytes){
    auto b=new Bundle{};*addr=b;int rc=b->start(qs,rs,target);*bytes=b->bytes;return rc;
}
extern "C" int em_pos(void* ctx,cudaStream_t st,U n){
    assert(n>1&&n<=512);U j=n-1;Bank b=static_cast<Bundle*>(ctx)->gpu;
    em_public<<<dim3(256,86),256,0,st>>>(b,j,perm(j),perm(j+4),perm(n));
    EK(cudaGetLastError());return 0;
}
extern "C" int em_row(void* ctx,cudaStream_t st,U ix){
    assert(ix<32);Bank b=static_cast<Bundle*>(ctx)->gpu;
    em_layer<<<dim3(256,68),256,0,st>>>(b,ix);
    EK(cudaGetLastError());return 0;
}
extern "C" int em_end(void* ctx){delete static_cast<Bundle*>(ctx);return 0;}
#ifdef CHECK_PUBLIC
// CPU oracle uses a left-to-right table of reversed indices and one exact modular reduction per answer.
#include <numeric>
struct Oracle {
    Bundle *ctx;
    std::vector<U>cpu[16],rev,out;
    U *target[29]{};
    size_t count=0;
    Oracle():rev(N),out(23*N){
        for(U i=0;i<N;i++)for(int k=0;k<16;k++)rev[i]=(rev[i]<<1)+((i>>k)&1);
        for(U i=0;i<N;i++)assert(rev[rev[i]]==i);
    }
    int start(){
        for(auto &p:target)EK(cudaMalloc(&p,23*N*4));
        size_t sz;void* addr=nullptr;
        assert(em_start(&addr,target,nullptr,nullptr,&sz)==0);ctx=(Bundle*)addr;
        auto f=fopen("tmp/ee/embank.ntt","rb");assert(f);
        for(int i=0;i<16;i++){
            cpu[i].resize(ctx->size[i]);
            assert(fread(cpu[i].data(),4,cpu[i].size(),f)==cpu[i].size());
        }
        assert(getc(f)==EOF);fclose(f);return 0;
    }
    void check(U n,U ix,bool common){
        U j=n-1;
        std::vector<U>map[3];
        int delta[3]={0,4,1};
        for(int d=0;d<3;d++){
            U p=1;for(U k=0;k<64*((512-j-delta[d])&511);k++)p=(5*p)%131072;
            map[d].resize(N);
            for(U i=0;i<N;i++)map[d][i]=rev[(((2*rev[i]+1)*p)%131072)/2];
        }
        auto test=[&](int num,int width,auto formula){
            assert(cudaSuccess==cudaMemcpy(out.data(),target[num],width*N*4,cudaMemcpyDeviceToHost));
            for(int h=0;h<width;h++){
                U q=ctx->gpu.primes[h];
                for(int i=0;i<N;i++){
                    U expected=formula(h,i,q);
                    if(out[h*N+i]!=expected){
                        fprintf(stderr,"mismatch at n=%u ix=%u pack=%d h=%d i=%d %u vs %u\n",n,ix,num,h,i,out[h*N+i],expected);
                        abort();
                    }
                }
                count+=N;
            }
        };
        if(common){
            assert(em_pos(ctx,0,n)==0);
            for(int b=0;b<3;b++){
                int k=b?19:23;
                test(b,k,[&](int h,int i,U q){
                    D a=cpu[1+b][(k*j+h)*1024+i/64];
                    return b?U(a):U(a*cpu[0][h*N+i]%q);
                });
            }
            for(int b=0;b<4;b++){
                test(7+b,b<2?17:8,[&](int h,int i,U q){return cpu[4+b/2][h*N+map[b%2][i]];});
            }
        }
        assert(em_row(ctx,0,ix)==0);
        for(int b=0;b<5;b++){
            int k=b<4?14:12;
            test(b==4?15:25+b,k,[&](int h,int i,U q){
                U a=b<4?ix*2:ix;
                U u=cpu[6+2*b][(k*a+h)*N+i];
                U v=cpu[6+2*b][(k*(a+(b<4))+h)*N+map[b==4?2:0][i]];
                U w=cpu[7+2*b][((512*ix+j)*k+h)*128+i/512];
                return (u+(b<4?v:q-v)+w)%q;
            });
        }
    }
};
int main(){
    using C=std::chrono::steady_clock;auto start=C::now();
    Oracle o;assert(o.start()==0);
    double load=std::chrono::duration<double>(C::now()-start).count();
    for(U n:{2,3,7,17,63,64,128,239,256,257,379,501,509,511,512})for(U ix:{0,14,30})o.check(n,ix,ix==0);
    cudaEvent_t a,b;EK(cudaEventCreate(&a));EK(cudaEventCreate(&b));
    printf("{\"words\":%zu,\"startup_s\":%.6f,\"ms\":[",o.count,load);fflush(stdout);
    for(int rep=0;rep<5;rep++){
        EK(cudaEventRecord(a));
        for(int n=2;n<=512;n++){
            assert(em_pos(o.ctx,0,n)==0);
            for(int ix=0;ix<32;ix++)assert(em_row(o.ctx,0,ix)==0);
        }
        EK(cudaEventRecord(b));EK(cudaEventSynchronize(b));float t;EK(cudaEventElapsedTime(&t,a,b));
        printf("%s%.7f",rep?",":"",t/511);
    }
    printf("]}\n");em_end(o.ctx);
    for(auto p:o.target)cudaFree(p);
}
#endif
