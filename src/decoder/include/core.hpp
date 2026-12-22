#pragma once
// Arithmetic for a public-fixture, directed RLWE linear map. Natural order odd roots.
// Buffers store standard residues unless named mont. No production key material.
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <array>
#include <algorithm>
#include <type_traits>
#include <string>
#include <stdexcept>
#include <vector>
#include <numeric>
namespace bz {
using u=uint32_t; using l=uint64_t;using i64=int64_t;using std::vector;
constexpr int N=65536,D=4096,H=D/2,T=N/D;
constexpr u A=65929217,B0=64749569,U=268042241,V0=265420801;
constexpr l Q=l(A)*B0,P=l(U)*V0;
static_assert(A>B0&&U>V0&&U<(1<<28)&&N==T*D);
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
inline void ok(bool v,const char*reason){if(!v)throw std::runtime_error(reason);}
#ifdef __CUDACC__
#define BOTH __device__ __host__ __forceinline__
#else
#define BOTH inline
#endif
BOTH constexpr u power(l b,u e,u q){l a=1;while(e){if(e&1)a=a*b%q;b=b*b%q;e>>=1;}return u(a);}
BOTH constexpr u inv32(u p){u a=p;for(int i=0;i<5;++i)a*=2u-p*a;return a;}
BOTH u hi(u x,u y){
#ifdef __CUDA_ARCH__
    return __umulhi(x,y);
#else
    return u(l(x)*y>>32);
#endif
}
template<u p>BOTH u add(u x,u y){u a=x+y;return a>=p?a-p:a;}
template<u p>BOTH u sub(u x,u y){return x>=y?x-y:x+(p-y);}
template<u p>BOTH u red(l t){
    // 0 <= t < p*2^32, including nonnegative sums of up to sixteen products.
    constexpr u inv=inv32(p);
    u k=u(t)*inv;
    u r=u(t>>32)+p-hi(k,p);
    return r>=p?r-p:r;
}
template<u p>BOTH u mul(u x,u y){return red<p>(l(x)*y);}
template<u p>BOTH constexpr u mf(l x){return u((x%p)*((1ull<<32)%p)%p);}
template<u p>BOTH u mont(u x){constexpr u rr=mf<p>(1ull<<32);return mul<p>(x,rr);}
template<u p>BOTH u signed_mod(i64 a){return a<0?sub<p>(0,u(l(-a)%p)):u(l(a)%p);}
template<u p>BOTH u lift(l x,l lim){u a=u(x%p);return x<=lim/2?a:sub<p>(a,u(lim%p));}
template<u a,u b>BOTH l join(u x,u y){
    static_assert(a>b);
    constexpr u ib=mf<a>(power(b,a-2,a));
    return l(mul<a>(sub<a>(x,y),ib))*b+y;
}
template<u p>BOTH u drop(u v,l rem){
    constexpr u ip=mf<p>(power(P%p,p-2,p));
    return mul<p>(sub<p>(v,lift<p>(rem,P)),ip);
}
BOTH i64 centered(l v){return v>Q/2?i64(v)-i64(Q):i64(v);}
template<u p>BOTH constexpr int pid(){return p==A?0:p==B0?1:p==U?2:3;}
template<u p>constexpr u primitive(){return p==V0?11:3;}
template<int i>BOTH constexpr u prime(){return i==0?A:i==1?B0:i==2?U:V0;}
template<int count=4,class Fn>inline void each(Fn fn){
    fn(std::integral_constant<u,A>{});fn(std::integral_constant<u,B0>{});
    if constexpr(count==4){fn(std::integral_constant<u,U>{});fn(std::integral_constant<u,V0>{});}
}
BOTH int slot(int k,int y,int d){return ((u(2*y+1)*u(2*k+1))&(2*d-1))>>1;}
BOTH int keyloc(int y,int z,int d){
    // Returns the row of the odd automorphism sending root y to z.
    return int(((inv32(2*y+1)*u(2*z+1))&u(2*d-1))>>1);
}
template<int d>struct Tables {
    static_assert((d&(d-1))==0&&d>=2&&d<=N);
    u roots[2*d],undo[d];
    template<u p>void build(){
        constexpr u root=power(primitive<p>(),(p-1)/(2*d),p);
        static_assert(power(root,d,p)==p-1);
        constexpr u inv=power(d,p-2,p);
        roots[0]=mf<p>(1);for(int j=1;j<2*d;j++)roots[j]=u(l(roots[j-1])*root%p);
        for(int j=0;j<d;j++)undo[j]=u(l(roots[(-j)&(2*d-1)])*inv%p);
    }
};
template<int d>struct Cpu {
    Tables<d> rt[4]; u tw[4][2][d];int rev[d];
    Cpu(){
        for(int x=0,j=0;x<d;x++){
            rev[x]=j;int b=d/2;for(;b && (b&j);b/=2)j^=b;j^=b;
        }
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int i=pid<p>();
            rt[i].template build<p>();
            for(int b=1;b<d;b*=2)for(int j=0;j<b;j++){
                tw[i][0][b+j]=rt[i].roots[d/b*j];
                tw[i][1][b+j]=rt[i].roots[(-d/b*j)&(2*d-1)];
            }
        });
    }
    template<u p,bool inverse>void ntt(u*x)const{
        constexpr int r=pid<p>();
        if constexpr(!inverse){
            for(int i=0;i<d;i++)x[i]=mul<p>(x[i],rt[r].roots[i]);
        }
        for(int i=0;i<d;++i)if(rev[i]>i)std::swap(x[i],x[rev[i]]);
        for(int b=1;b<d;b*=2){
            auto*f=tw[r][inverse]+b;
            for(int k=0;k<d;k+=2*b){
                u *a=x+k,*h=a+b;
                #pragma omp simd
                for(int j=0;j<b;j++){
                    u a0=a[j],a1=mul<p>(h[j],f[j]);
                    a[j]=add<p>(a0,a1);h[j]=sub<p>(a0,a1);
                }
            }
        }
        if constexpr(inverse)for(int j=0;j<d;++j)x[j]=mul<p>(x[j],rt[r].undo[j]);
    }
    template<u p>void fw(u*x)const{ntt<p,false>(x);}
    template<u p>void bw(u*x)const{ntt<p,true>(x);}
};
template<int d>const Cpu<d>& cpu(){static const Cpu<d> value;return value;}
struct alignas(8) Pair{u a,b;};
static_assert(sizeof(Pair)==8);
template<u p>BOTH Pair dot(u a,Pair b){return {mul<p>(a,b.a),mul<p>(a,b.b)};}
template<u p>BOTH Pair plus(Pair a,Pair b){return {add<p>(a.a,b.a),add<p>(a.b,b.b)};}
template<u p>BOTH Pair scale(l a,l b){return {red<p>(a),red<p>(b)};}
template<u p>BOTH Pair plus_b(Pair x,u b){return {x.a,add<p>(x.b,b)};}
template<u p>BOTH Pair standard(Pair z){return {red<p>(z.a),red<p>(z.b)};}
template<u p>BOTH Pair prm(Pair z){return {mont<p>(z.a),mont<p>(z.b)};}
template<class T>inline void read_exact(FILE*f,T*p,size_t m){ok(fread(p,sizeof *p,m,f)==m,"read");}
template<class T>inline void write_exact(FILE*f,const T*p,size_t m){ok(fwrite(p,sizeof *p,m,f)==m,"write");}
inline FILE* file(const char*path,const char*how){auto f=fopen(path,how);ok(f,"file");return f;}
}
