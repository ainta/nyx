#pragma once
#include "grid.hpp"
namespace bz {
template<>constexpr u primitive<cn::q2>(){return 7;}
template<>constexpr u primitive<cn::t0>(){return 7;}
}
#include "device.cuh"
namespace cn {
struct Tables {
    int little[c],large[2*g],wards[g];
    u rt[8][2][D],degree16[5][2][T][D];
    void make(Data*ctx){
        for(int i=0;i<c;i++)little[i]=baby(i);
        for(int i=0;i<2*g;i++)large[i]=giant(i);
        for(int i=0;i<g;i++)wards[i]=invgiant(i);
        run<9>([&](auto tag){
            constexpr int h=tag.value;constexpr u p=mod<h>();
            static_assert(primitive<p>()==generator<p>());
            ctx[h].mod[pid<p>()].template build<p>();
            constexpr u root=power(generator<p>(),(p-1)/(2*N),p);
            static_assert(power(root,N,p)==p-1);
            for(int i=0;i<D;i++)for(int inv=0;inv<2;inv++){
                u v=power(root,inv?2*N-2*i-1:2*i+1,p);
                if constexpr(h<8)rt[h][inv][i]=mf<p>(power(v,L,p));
                if constexpr(h<4||h==8){
                    auto s=mf<p>(inv?power(T,p-2,p):1);
                    for(int j=0;j<T;j++){
                        degree16[h==8?4:h][inv][j][i]=s;s=l(s)*v%p;
                    }
                }
            }
        });
    }
};
DEV int eo(int i){return (i>>1)+(i&1)*D;}
template<int h>DEV void forward_e(u*v,const Data*ctx,const Tables*z){
    constexpr u p=mod<h>();
    __syncthreads();ntt<p,true>(v,ctx+h);ntt<p,true>(v+D,ctx+h);
    BZ_ALL(i){
        auto a=v[i],b=mul<p>(v[D+i],z->rt[h][0][i]);
        v[i]=add<p>(a,b);v[D+i]=sub<p>(a,b);
    }
    __syncthreads();
}
template<int h>DEV void inverse_e(u*v,const Data*ctx,const Tables*z){
    constexpr u p=mod<h>();
    __syncthreads();
    BZ_ALL(i){
        auto a=v[i],b=v[D+i];
        v[i]=add<p>(a,b);v[D+i]=mul<p>(sub<p>(a,b),z->rt[h][1][i]);
    }
    __syncthreads();ntt<p,false>(v,ctx+h);ntt<p,false>(v+D,ctx+h);
}
#define CN_ALL(j) for(int j=threadIdx.x;j<E;j+=threads)
#define CN_FOUR(fn,...) switch(blockIdx.z){case 0:fn<0>(__VA_ARGS__);break;case 1:fn<1>(__VA_ARGS__);break;case 2:fn<2>(__VA_ARGS__);break;case 3:fn<3>(__VA_ARGS__);break;}
#define CN_EIGHT(fn,...) if(blockIdx.z<4){CN_FOUR(fn,__VA_ARGS__)}else switch(blockIdx.z){case 4:fn<4>(__VA_ARGS__);break;case 5:fn<5>(__VA_ARGS__);break;case 6:fn<6>(__VA_ARGS__);break;case 7:fn<7>(__VA_ARGS__);break;}
#define CN_FIVE(fn,...) if(blockIdx.z<4){CN_FOUR(fn,__VA_ARGS__)}else fn<8>(__VA_ARGS__)
template<int h>DEV void first_impl(const Pair*x,const u*mask,Pair*y,const Tables*t){
    constexpr u p=mod<h>();constexpr int limb=h==8?4:h;
    int j=threadIdx.x+blockDim.x*blockIdx.x,b=blockIdx.y;
    u v[T];
    #pragma unroll
    for(int i=0;i<T;i++){
        int pos=limb*N+i*D+j;Pair z=x[pos];
        v[i]=mul<p>(b?z.b:z.a,mask[pos]);
    }
    local16<p,true>(v);
    #pragma unroll
    for(int i=0;i<T;i++){
        auto &z=y[limb*N+i*D+j];(b?z.b:z.a)=mul<p>(red4<p>(v[i]),t->degree16[limb][1][i][j]);
    }
}
__global__ void first_ntt(const Pair*x,const u*m,Pair*y,const Tables*t){CN_FIVE(first_impl,x,m,y,t);}
template<int h>DEV void local_impl(const Pair*x,Pair*y,const Data*ctx,u*v){
    constexpr u p=mod<h>();constexpr int limb=h==8?4:h;
    int r=blockIdx.x,b=blockIdx.y;
    BZ_ALL(j){auto w=x[limb*N+r*D+j];v[j]=b?w.b:w.a;}
    __syncthreads();ntt<p,false>(v,ctx+h);
    BZ_ALL(j){auto &z=y[limb*N+(r%L)*E+2*j+r/L];(b?z.b:z.a)=undo<p>(v[j],ctx+h,j);}
}
__global__ void unroll_n(const Pair*x,Pair*y,const Data*ctx){__shared__ u v[D];CN_FIVE(local_impl,x,y,ctx,v);}
template<int h>DEV void extract_impl(const Pair*x,Pair*y){
    constexpr u p=mod<h>();
    int j=blockIdx.x*threads+threadIdx.x;
    auto t=x[h*N+j],w=x[4*N+j];
    y[off(j/E,h,j%E)]={drop1<p,q4>(t.a,w.a),drop1<p,q4>(t.b,w.b)};
}
__global__ void extract(const Pair*x,Pair*y){CN_FOUR(extract_impl,x,y);}
template<int h>DEV void grow_impl(const Pair*x,Pair*y,const Tables*z,const Data*ctx,u*v,bool compact){
    constexpr u p=mod<h>();
    int r=blockIdx.x,b=blockIdx.y;auto src=x+r*8*E;
    if constexpr(h>=4)if(b)return;
    CN_ALL(i){
        u val;
        if constexpr(h>=4)val=lift4<p,false>(digits<q0,q1,q2,q3>(src[i].a,src[E+i].a,src[2*E+i].a,src[3*E+i].a));
        else {auto w=src[h*E+i];val=b?w.b:w.a;}
        v[eo(i)]=val;
    }
    forward_e<h>(v,ctx,z);
    CN_ALL(i){auto &w=y[compact?matoff(r,h,i):off(r,h,i)];(b?w.b:w.a)=v[i];}
}
__global__ void grow(const Pair*x,Pair*y,const Tables*t,const Data*c,bool compact){
    __shared__ u v[E];CN_EIGHT(grow_impl,x,y,t,c,v,compact);
}
template<int h>DEV void shrink_impl(const Pair*x,Pair*y,const Tables*z,const Data*ctx,u*v){
    constexpr u p=mod<h>();constexpr u inv=mf<p>(power(E,p-2,p));
    int r=blockIdx.x,b=blockIdx.y;
    CN_ALL(i){auto a=x[off(r,h,i)];v[i]=b?a.b:a.a;}
    inverse_e<h>(v,ctx,z);
    CN_ALL(i){auto &a=y[off(r,h,i)];(b?a.b:a.a)=mul<p>(v[eo(i)],inv);}
}
__global__ void shrink(const Pair*x,Pair*y,const Tables*t,const Data*c){__shared__ u v[E];CN_EIGHT(shrink_impl,x,y,t,c,v);}
__global__ void reduce(const Pair*x,Pair*y){
    int i=blockIdx.x*threads+threadIdx.x;int r=blockIdx.y;
    auto m=x+off(r,0,i);
    auto a=digits<t0,t1,t2,t3>(m[4*E].a,m[5*E].a,m[6*E].a,m[7*E].a);
    auto b=digits<t0,t1,t2,t3>(m[4*E].b,m[5*E].b,m[6*E].b,m[7*E].b);
    #define CN_STORE(h) y[off(r,h,i)]={drop4<mod<h>()>(m[h*E].a,a),drop4<mod<h>()>(m[h*E].b,b)}
    CN_STORE(0);CN_STORE(1);CN_STORE(2);CN_STORE(3);
    #undef CN_STORE
}
template<int h>DEV void last_impl(const Pair*x,Pair*y,const Data*ctx,u*v){
    constexpr u p=mod<h>();
    int r=blockIdx.x,b=blockIdx.y;
    BZ_ALL(i){
        auto a=x[off(r%L,h,i*2+r/L)],z=x[off(r%L,3,i*2+r/L)];
        v[i]=drop1<p,q3>(b?a.b:a.a,b?z.b:z.a);
    }
    __syncthreads();ntt<p,true>(v,ctx+h);
    BZ_ALL(i){auto& a=y[h*N+r*D+i];(b?a.b:a.a)=v[i];}
}
__global__ void pack_n(const Pair*x,Pair*y,const Data*ctx){__shared__ u v[D];CN_FOUR(last_impl,x,y,ctx,v);}
template<int h>DEV void final_impl(const Pair*x,const Pair*skip,Pair*y,const Tables*t){
    constexpr u p=mod<h>();int b=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
    u v[T];
    #pragma unroll
    for(int r=0;r<T;r++){
        auto a=x[h*N+r*D+j];v[r]=mul<p>(b?a.b:a.a,t->degree16[h][0][r][j]);
    }
    local16<p,false>(v);
    #pragma unroll
    for(int r=0;r<T;r++){
        auto z=skip[h*N+r*D+j];auto& a=y[h*N+r*D+j];
        (b?a.b:a.a)=add<p>(red4<p>(v[r]),b?z.b:z.a);
    }
}
__global__ void add_n(const Pair*x,const Pair*r,Pair*y,const Tables*t){CN_FOUR(final_impl,x,r,y,t);}
}
