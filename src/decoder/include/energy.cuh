#pragma once
#include "grid.cuh"
namespace ck32 {
using namespace cj;
constexpr int E=8192,L=N/E,spread=16,steps=3;
static_assert(L==8&&E/2==spread*spread*spread);
template<u p>DEV u dropQ(u z,l rem){
    constexpr u inv=mf<p>(power(Q%p,p-2,p));
    return mul<p>(sub<p>(z,lift<p>(rem,Q)),inv);
}
template<u p>DEV u dropR(u z,u rem){
    constexpr u inv=mf<p>(power(R,p-2,p));
    u r=rem>R/2?rem+(p-R):rem;
    return mul<p>(sub<p>(z,r),inv);
}
struct Factors{
    u roots[4][2][D];
    int autos[steps*spread];
    void init(){
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int h=pid<p>();
            constexpr u a=power(primitive<p>(),(p-1)/(2*E),p);
            for(int i=0;i<D;i++)for(int j=0;j<2;j++)roots[h][j][i]=mf<p>(power(a,j?2*E-1-2*i:2*i+1,p));
        });
        for(int j=0;j<steps*spread;j++)autos[j]=power(5,(j%spread)*(1<<(4*(j/spread))),2*E)/2;
    }
};
template<u p>DEV void prod(const Pair*x,u*tmp,const Ultra*base,u gain){
    int j=threadIdx.x+blockIdx.x*blockDim.x,k=blockIdx.y,h=blockIdx.z;
    u a[T];
    auto g=mont<p>(k==0?gain*2:gain);
    #pragma unroll
    for(int r=0;r<T;r++){
        auto c=x[h*N+r*D+j];u z=k==2?c.b:c.a,w=k==1?c.a:c.b;
        a[r]=mul<p>(mul<p>(mont<p>(z),w),g);
    }
    local16<p,true>(a);
    #pragma unroll
    for(int r=0;r<T;r++)tmp[(3*k+h)*N+r*D+j]=mul<p>(red4<p>(a[r]),base->factors[h][r][j]);
}
__global__ void product(const Pair*x,u*y,const Ultra*roots,u gain){
    if(blockIdx.z==0)prod<U>(x,y,roots,gain);
    else if(blockIdx.z==1)prod<V0>(x,y,roots,gain);
    else prod<R>(x,y,roots,gain);
}
template<u p>DEV void finish_inv(const u*x,u*y,const Data*c,u*v){
    int k=blockIdx.y,h=blockIdx.z,r=blockIdx.x;
    if(k==2&&r%L!=0)return;
    BZ_ALL(i)v[i]=x[(k*3+h)*N+r*D+i];
    __syncthreads();ntt<p,false>(v,c);
    BZ_ALL(i)y[(k*3+h)*N+r%L*E+i*2+r/L]=undo<p>(v[i],c,i);
}
__global__ void sq_inv(const u*x,u*y,const Data*c,const Data*third){
    __shared__ u v[D];
    if(!blockIdx.z)finish_inv<U>(x,y,c,v);
    else if(blockIdx.z==1)finish_inv<V0>(x,y,c,v);
    else finish_inv<R>(x,y,third,v);
}
__global__ void extract(const u*x,Pair*z){
    int i=threadIdx.x+blockIdx.x*threads,r=blockIdx.y;
    int pos=r/L*3*N+r%L*E+i;
    u m=x[pos+2*N];
    z[(r*4+2)*E+i]={dropR<U>(x[pos],m),r?0:dropR<U>(x[6*N+i],x[8*N+i])};
    z[(r*4+3)*E+i]={dropR<V0>(x[pos+N],m),r?0:dropR<V0>(x[7*N+i],x[8*N+i])};
}
DEV int pos2(int i){return (i>>1)+D*(i&1);}
template<u p>DEV void expand_e(const Pair*x,Pair*y,const Data*c,const Factors*rt,u*v){
    constexpr int h=pid<p>();int r=blockIdx.x,b=blockIdx.y;
    if constexpr(h<2)if(b)return;
    auto src=x+4*r*E;
    for(int j=threadIdx.x;j<E;j+=threads){
        u val;
        if constexpr(h<2)val=lift<p>(join<U,V0>(src[2*E+j].a,src[3*E+j].a),P);
        else {auto z=src[h*E+j];val=b?z.b:z.a;}
        v[pos2(j)]=val;
    }
    __syncthreads();
    ntt<p,true>(v,c);ntt<p,true>(v+D,c);
    BZ_ALL(i){
        auto a=v[i],z=mul<p>(v[i+D],rt->roots[h][0][i]);
        auto q=y+(r*4+h)*E;
        (b?q[i].b:q[i].a)=add<p>(a,z);
        (b?q[i+D].b:q[i+D].a)=sub<p>(a,z);
    }
}
__global__ void up(const Pair*x,Pair*y,const Data*c,const Factors*rt){
    __shared__ u v[E];
    switch(blockIdx.z){
        case 0:expand_e<A>(x,y,c,rt,v);break;
        case 1:expand_e<B0>(x,y,c,rt,v);break;
        case 2:expand_e<U>(x,y,c,rt,v);break;
        default:expand_e<V0>(x,y,c,rt,v);
    }
}
template<u p>DEV void contract(const Pair*x,const Pair*key,Pair*y,const Factors*f,int step){
    constexpr int h=pid<p>();int i=blockIdx.x*threads+threadIdx.x;
    l a=0,b=0;u d=0;
    #pragma unroll
    for(int j=0;j<spread;j++){
        auto z=x[((step<0?j:0)*4+h)*E+(step<0?i:slot(f->autos[step*spread+j],i,E))];
        auto u0=key[(j*4+h)*E+i];a+=l(z.a)*u0.a;b+=l(z.a)*u0.b;
        if constexpr(h>=2)d=add<p>(d,z.b);
    }
    auto w=scale<p>(a,b);
    if constexpr(h>=2)w=plus_b<p>(w,mul<p>(mf<p>(Q),d));
    y[h*E+i]=w;
}
__global__ void combine(const Pair*x,const Pair*key,Pair*y,const Factors*f,int step){
    switch(blockIdx.z){
        case 0:contract<A>(x,key,y,f,step);break;
        case 1:contract<B0>(x,key,y,f,step);break;
        case 2:contract<U>(x,key,y,f,step);break;
        default:contract<V0>(x,key,y,f,step);
    }
}
template<u p>DEV void shrink_e(const Pair*x,Pair*y,const Data*c,const Factors*f,u*v){
    constexpr int h=pid<p>();int r=blockIdx.x,b=blockIdx.y;
    auto src=x+(r*4+h)*E;auto dst=y+(r*4+h)*E;
    BZ_ALL(i){
        auto a=b?src[i].b:src[i].a,w=b?src[i+D].b:src[i+D].a;
        v[i]=add<p>(a,w);v[D+i]=mul<p>(sub<p>(a,w),f->roots[h][1][i]);
    }
    __syncthreads();ntt<p,false>(v,c);ntt<p,false>(v+D,c);
    constexpr u inv=mf<p>(power(E,p-2,p));
    for(int i=threadIdx.x;i<E;i+=threads)(b?dst[i].b:dst[i].a)=mul<p>(v[pos2(i)],inv);
}
__global__ void inv(const Pair*x,Pair*y,const Data*c,const Factors*f){
    __shared__ u v[E];
    switch(blockIdx.z){
        case 0:shrink_e<A>(x,y,c,f,v);break;
        case 1:shrink_e<B0>(x,y,c,f,v);break;
        case 2:shrink_e<U>(x,y,c,f,v);break;
        default:shrink_e<V0>(x,y,c,f,v);
    }
}
template<bool last>__global__ void rounded(const Pair*x,Pair*out){
    int j=blockIdx.x*threads+threadIdx.x,r=blockIdx.y;
    auto w=x+r*4*E+j;
    auto a=join<A,B0>(w[0].a,w[E].a),b=join<A,B0>(w[0].b,w[E].b);
    int i=last?L*j+r:j;
    constexpr int stride=last?N:E;
    auto y=out+(last?0:2*E);
    y[i]={dropQ<U>(w[2*E].a,a),dropQ<U>(w[2*E].b,b)};
    y[i+stride]={dropQ<V0>(w[3*E].a,a),dropQ<V0>(w[3*E].b,b)};
}
template<u p>DEV u warp_scan(u x){
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int j=1;j<32;j*=2){
        u t=__shfl_up_sync(0xffffffffu,x,j);
        if(lane>=j)x=add<p>(x,t);
    }
    return x;
}
template<u p>DEV void repeat_source(const Pair*x,Pair*z,i64 bias,u*warp){
    constexpr int h=pid<p>();int id=threadIdx.x,b=blockIdx.y;
    constexpr int team=512;
    u local[E/team];u sum=0;
    #pragma unroll
    for(int j=0;j<E/team;j++){
        auto t=x[h*E+j*team+id];auto w=warp_scan<p>(b?t.b:t.a);
        if(id%32==31)warp[id/32]=w;
        __syncthreads();
        if(id<32){
            u u1=warp_scan<p>(id<team/32?warp[id]:0);
            warp[id]=u1;
        }
        __syncthreads();
        if(id>=32)w=add<p>(w,warp[id/32-1]);
        local[j]=add<p>(w,sum);sum=add<p>(sum,warp[team/32-1]);
        __syncthreads();
    }
    u c=b?signed_mod<p>(bias):0;
    #pragma unroll
    for(int j=0;j<E/team;j++){
        u w=add<p>(sub<p>(add<p>(local[j],local[j]),sum),c);
        auto&v=z[h*E+j*team+id];(b?v.b:v.a)=w;
    }
}
__global__ void repeat(const Pair*x,Pair*y,i64 bias){
    __shared__ u warp[32];
    if(!blockIdx.x)repeat_source<U>(x,y,bias,warp);else repeat_source<V0>(x,y,bias,warp);
}
template<u p>DEV void keyout(const Pair*x,const Pair*key,Pair*out){
    constexpr int h=pid<p>();
    int i=threadIdx.x+threads*blockIdx.x,r=blockIdx.y,j=(4*r+h)*E+i;
    auto z=x[h*E+i];
    auto t=dot<p>(z.a,key[j]);
    if constexpr(h>=2)t=plus_b<p>(t,mul<p>(mf<p>(Q),z.b));
    out[j]=t;
}
__global__ void to_full(const Pair*x,const Pair*k,Pair*out){
    switch(blockIdx.z){
        case 0:keyout<A>(x,k,out);break;
        case 1:keyout<B0>(x,k,out);break;
        case 2:keyout<U>(x,k,out);break;
        default:keyout<V0>(x,k,out);
    }
}
__global__ void append(const Pair*x,const Pair*y,Pair*z){
    int i=blockIdx.x*threads+threadIdx.x;
    z[i]=plus<U>(x[i],y[i]);z[i+N]=plus<V0>(x[i+N],y[i+N]);
}
struct Energy {
    Device<Pair>fold,trace,back;
    Device<u>m1,m2;
    Device<Pair>sec,ext,acc,rem,z,coded,output;
    Device<Factors>stepset;
    u gain=1;i64 bias=0;
    Energy():fold(L*2*4*E),trace(steps*spread*4*E),back(4*N),
        m1(9*N),m2(9*N),sec(4*spread*E),ext(4*spread*E),acc(4*N),rem(4*N),z(4*E),coded(4*E),output(2*N),stepset(1){
        Factors f{};f.init();stepset.upload(&f);
        BZCHK(cudaMemset(z.p,0,z.count()));BZCHK(cudaMemset(sec.p,0,sec.count()));
    }
    void load(FILE*f){fold.file_in(f);trace.file_in(f);back.file_in(f);}
    size_t keys(){return fold.count()+trace.count()+back.count();}
    size_t workspace(){return m1.count()+m2.count()+sec.count()+ext.count()+acc.count()+rem.count()+z.count()+coded.count()+output.count()+stepset.count();}
    void run(Grid&grid,cudaStream_t st,Marks*marks=nullptr){
        auto tag=[&](int n){if(marks)BZCHK(cudaEventRecord(marks->e[n],st));};
        auto c=grid.op.ctx.p;auto rt=stepset.p;
        product<<<dim3(D/128,3,3),128,0,st>>>(grid.src.p,m1.p,grid.roots.p,gain);
        sq_inv<<<dim3(T,3,3),threads,0,st>>>(m1.p,m2.p,c,grid.third.p);
        extract<<<dim3(E/threads,spread),threads,0,st>>>(m2.p,sec.p);
        tag(1);
        for(int s=-1;s<steps;s++){
            auto key=s<0?fold.p:trace.p+s*spread*4*E;
            up<<<dim3(s<0?spread:1,2,4),threads,0,st>>>(s<0?sec.p:z.p,ext.p,c,rt);
            combine<<<dim3(E/threads,1,4),threads,0,st>>>(ext.p,key,acc.p,rt,s);
            inv<<<dim3(1,2,4),threads,0,st>>>(acc.p,rem.p,c,rt);
            rounded<false><<<E/threads,threads,0,st>>>(rem.p,z.p);
            tag(s+3);
        }
        repeat<<<dim3(2,2),512,0,st>>>(z.p,coded.p,bias);tag(6);
        up<<<dim3(1,2,4),threads,0,st>>>(coded.p,ext.p,c,rt);
        to_full<<<dim3(E/threads,L,4),threads,0,st>>>(ext.p,back.p,acc.p);
        inv<<<dim3(L,2,4),threads,0,st>>>(acc.p,rem.p,c,rt);
        rounded<true><<<dim3(E/threads,L),threads,0,st>>>(rem.p,output.p);
        tag(7);
    }
};
}
