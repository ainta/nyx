// Portable copy of the T1_GS=0/1 runtime-configurable host/GPU table generator for libt1hs_opt.so.
// Reads `NI_TABLES_DIR` (default: "./tables") for `gg/full.f64` and `gv/query.f64`.
// Set `T1_GS=0` (recommended high-fidelity default) to run 8-stage GV+FO+HN+HS on all 31 layers,
// or `T1_GS=1` to enable 7-stage GS on layers 5..31.
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <vector>
namespace {
using U=uint32_t;
constexpr int N=65536;
constexpr int terms=(50+31*4*3)*N;
constexpr int scalars=16*23*15;
struct Bank {
    double *base,*pos;
    U *rows,*dest[36],*coeff[46],prime[24];
    double sf[24],gain[31],vg;
    int use_gs;
};
#define CHECK_FT(expr) do {auto err=(expr);if(err!=cudaSuccess){fprintf(stderr,"ft public line %d %s\n",__LINE__,cudaGetErrorString(err));return int(err);}}while(0)
U shift(U j){
    U g=1;
    for(U d=64*j,p=5;d;d>>=1,p=p*p&131071)if(d&1)g=(g*p)&131071;
    return g;
}
__device__ __forceinline__ double rotated(const double *v,U i,U k){
    U u=i*k;
    double x=v[u&65535];
    return (u&65536)?-x:x;
}
struct FullSteps{U x[13];};
__global__ void rope(Bank b,U j,FullSteps steps){
    U i=blockIdx.x*blockDim.x+threadIdx.x,h=blockIdx.y;
    double x=0;
    if(h<16){
        U a=h&3, c=h&12, at=j+c;
        U p=i*steps.x[c];
        auto r=b.base+17*N+j*128;
        #pragma unroll
        for(int m=0;m<16;m++){
            double u=b.base[m*N+(p&65535)];
            x=fma(u,r[2*((4*(at+a)+((m&7)>>1))&63)+(m>>3)],x);
        }
        if(p&65536)x=-x;
    }else if(h<24){
        x=rotated(b.base+16*N,i,steps.x[h-16]);
    }else if((i&31)==0){
        x=b.base[18*N+j*2048+(i>>5)];
    }
    b.pos[h*N+i]=x;
}
__global__ void select(Bank b,U page){
    U i=blockIdx.x*blockDim.x+threadIdx.x, h=blockIdx.y;
    U f=h/15, r=h%15;
    b.coeff[f][r*N+i]=b.rows[(page+8*(f/23))*23*15+h%(23*15)];
}
__global__ void generate(Bank b,U j,U ix,U right,U pad){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    bool full_bank=(ix==0)||(b.use_gs && ix==4);
    U h=blockIdx.y+(!full_bank?29:(blockIdx.y>=25?4:0));
    U top=h<16||(h>=24&&h<28)?23:h<24?6:h==31?20:21;
    if(b.use_gs && ix>=4 && top>6)--top;
    double x;
    if(h<28){
        x=b.pos[h*N+i]*b.gain[ix];
        if(h>=16&&h<24)x*=8192*b.vg*((b.use_gs && ix>=4)?b.sf[23]/b.sf[22]:1.);
    }else{
        auto f=b.base+50*N+((ix*4+(h-28))*3)*N;
        x=f[i]+rotated(f+N,i,h==31?pad:right);
        if((i&511)==0)x+=f[2*N+j*128+(i>>9)];
    }
    long long z=__double2ll_rn(x*b.sf[top]);
    unsigned long long u=z<0?-z:z;
    auto ptr=b.dest[h]+i;
    #pragma unroll 4
    for(U r=0;r<=top;r++){
        U q=b.prime[r];
        U y=u<q?U(u):(u<=4294967295ull?U(u)%q:U(u%q));
        ptr[r*N]=z<0&&y?q-y:y;
    }
}
}
extern "C" int ft_start(void** addr,U** target,U** coeff,const U* qs,const double* scale,const double* gain,double vg,const U* tables,size_t* bytes){
    Bank* b=new Bank{};
    const char* g=getenv("T1_GS");
    b->use_gs=(!g || g[0]!='0')?1:0;
    const char* tdir_env=getenv("NI_TABLES_DIR");
    std::string tdir=(tdir_env && tdir_env[0])?std::string(tdir_env):std::string("./tables");
    *addr=b;
    std::copy_n(target,36,b->dest);
    std::copy_n(coeff,46,b->coeff);
    std::copy_n(qs,24,b->prime);
    std::copy_n(scale,24,b->sf);
    std::copy_n(gain,31,b->gain);
    b->vg=vg;
    CHECK_FT(cudaMalloc(&b->rows,scalars*sizeof(U)));
    CHECK_FT(cudaMalloc(&b->base,terms*sizeof(double)));
    CHECK_FT(cudaMalloc(&b->pos,28*N*sizeof(double)));
    *bytes=scalars*sizeof(U)+(terms+28*N)*sizeof(double);
    CHECK_FT(cudaMemcpy(b->rows,tables,scalars*sizeof(U),cudaMemcpyHostToDevice));
    std::string full_path=tdir+"/gg/full.f64";
    FILE* file=fopen(full_path.c_str(),"rb");
    if(!file){fprintf(stderr,"ft_start: failed to open %s (set NI_TABLES_DIR)\n",full_path.c_str());return -1;}
    std::vector<double> tmp(N*8);
    for(int ix=0;ix<terms;ix+=tmp.size()){
        int len=std::min<int>(terms-ix,tmp.size());
        assert(fread(tmp.data(),sizeof(double),len,file)==len);
        CHECK_FT(cudaMemcpy(b->base+ix,tmp.data(),sizeof(double)*len,cudaMemcpyHostToDevice));
    }
    assert(getc(file)==EOF);fclose(file);
    std::string query_path=tdir+"/gv/query.f64";
    file=fopen(query_path.c_str(),"rb");
    if(!file){fprintf(stderr,"ft_start: failed to open %s (set NI_TABLES_DIR)\n",query_path.c_str());return -1;}
    for(int j=0;j<2;j++){
        assert(fread(tmp.data(),sizeof(double),8*N,file)==8*N);
        CHECK_FT(cudaMemcpy(b->base+(18+j*8)*N,tmp.data(),8*N*sizeof(double),cudaMemcpyHostToDevice));
    }
    assert(getc(file)==EOF);fclose(file);
    return 0;
}
extern "C" int ft_pos(void* ctx,cudaStream_t st,U n,U floor){
    auto b=*static_cast<Bank*>(ctx);assert(n>=2&&n<=512&&floor<=512);
    U j=n-1;
    FullSteps steps{};
    for(U c=0;c<13;c++)steps.x[c]=shift(j+c);
    rope<<<dim3(256,25),256,0,st>>>(b,j,steps);
    select<<<dim3(256,46*15),256,0,st>>>(b,(std::max(n,floor)-1)/64);
    CHECK_FT(cudaGetLastError());return 0;
}
extern "C" int ft_row(void* ctx,cudaStream_t st,U n,U ix){
    assert(n>=2&&n<=512&&ix<31);
    auto& b=*static_cast<Bank*>(ctx);
    bool full_bank=(ix==0)||(b.use_gs && ix==4);
    generate<<<dim3(256,full_bank?28:3),256,0,st>>>(b,n-1,ix,shift(n-1),shift(n));
    CHECK_FT(cudaGetLastError());return 0;
}
extern "C" int ft_end(void* ctx){
    auto b=static_cast<Bank*>(ctx);
    CHECK_FT(cudaFree(b->rows));
    CHECK_FT(cudaFree(b->base));
    CHECK_FT(cudaFree(b->pos));
    delete b;
    return 0;
}

namespace {
using U64=unsigned long long;
__constant__ U t1_prime[31];
__constant__ U64 t1_mu[31];
__device__ inline U t1_rem(U64 w,U p,U64 m){
    U a=w-__umul64hi(w,m)*p;return min(a,a-p);
}
template<bool test>
__global__ void t1_separate(const U* x,const U* y,U* z,U* w,int stride,U a,U b){
    int r=blockIdx.y;
    int i=(blockIdx.z*stride+r*N)+blockIdx.x*256+threadIdx.x;
    U p=t1_prime[r];U64 m=t1_mu[r];
    U l=x[i],h=y[i];
    U v=t1_rem(U64(l+h)*a,p,m);
    U t=t1_rem(U64(l+2*p-h)*b,p,m);
    if constexpr(test){
        if(l>=2*p||h>=2*p||v!=U((U64(l%p)+h%p)*a%p)||t!=U((U64(l%p)+p-h%p)*b%p))__trap();
    }
    z[i]=v;w[i]=t;
}
}
extern "C" int t1_split_init(const U* q){
    U64 m[31];
    for(int i=0;i<31;i++){if(q[i]<3||q[i]>=1u<<28)return -875;m[i]=~0ull/q[i];}
    CHECK_FT(cudaMemcpyToSymbol(t1_prime,q,sizeof(U)*31));
    CHECK_FT(cudaMemcpyToSymbol(t1_mu,m,sizeof(m)));
    return 0;
}
extern "C" int t1_split(cudaStream_t s,size_t stride,const U* x,const U* y,U* z,U* w,U a,U b,int test){
    if(stride!=64*N||x==y||z==w||x==z||x==w||y==z||y==w||!a||!b||a>=131072||b>=131072)return -876;
    dim3 grid(N/256,31,2);
    if(test)t1_separate<true><<<grid,256,0,s>>>(x,y,z,w,stride,a,b);
    else t1_separate<false><<<grid,256,0,s>>>(x,y,z,w,stride,a,b);
    return int(cudaGetLastError());
}
extern "C" int gs_split(cudaStream_t s,size_t stride,const U* x,const U* y,U* z,U* w,U a,U b,int test){
    if(stride!=64*N||x==y||z==w||x==z||x==w||y==z||y==w||!a||!b||a>=131072||b>=131072)return -876;
    dim3 grid(N/256,29,2);
    if(test)t1_separate<true><<<grid,256,0,s>>>(x,y,z,w,stride,a,b);
    else t1_separate<false><<<grid,256,0,s>>>(x,y,z,w,stride,a,b);
    return int(cudaGetLastError());
}
