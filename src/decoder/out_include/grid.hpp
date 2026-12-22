#pragma once
#include "core.hpp"
namespace cn {
using namespace bz;
constexpr u q0=U,q1=V0,q2=156499969,q3=95027201,q4=95813633;
constexpr u t0=239861761,t1=239337473,t2=A,t3=B0;
constexpr int E=8192,H0=E/2,L=N/E,charts=2,c=64,span=1024,g=span/c,limbs=8;
constexpr size_t wt=size_t(charts)*span*E;
constexpr u ds[9]={q0,q1,q2,q3,t0,t1,t2,t3,q4};
template<int i>BOTH constexpr u mod(){
    return i==0?q0:i==1?q1:i==2?q2:i==3?q3:i==4?t0:i==5?t1:i==6?t2:i==7?t3:q4;
}
template<u p>BOTH constexpr u generator(){return p==q1?11:p==q2||p==t0?7:3;}
template<int stop=8,int i=0,class Fn>inline void run(Fn f){
    if constexpr(i<stop){f(std::integral_constant<int,i>{});run<stop,i+1>(f);}
}
template<u p>BOTH u montT(){
    constexpr u h=mf<p>((l(t0)*t1%p)*(l(t2)*t3%p)%p);return h;
}
template<u p,u r>BOTH u drop1(u x,u z){
    constexpr u inv=mf<p>(power(r,p-2,p));
    u v;
    if constexpr(p>r)v=z<=r/2?z:z+(p-r);
    else v=z<=r/2?z:(z+p-r);
    return mul<p>(sub<p>(x,v),inv);
}
struct Lift{l a,b;bool minus;};
template<u x0,u x1,u x2,u x3>BOTH Lift digits(u a,u b,u e,u f){
    constexpr l lo=l(x0)*x1,hi=l(x2)*x3;
    constexpr u inv2=mf<x2>(power(lo%x2,x2-2,x2)),inv3=mf<x3>(power(lo%x3,x3-2,x3));
    l v=join<x0,x1>(a,b);
    u k=mul<x2>(sub<x2>(e,u(v%x2)),inv2),r=mul<x3>(sub<x3>(f,u(v%x3)),inv3);
    l w=join<x2,x3>(k,r);
    return {v,w,w>hi/2||(w==hi/2&&v>lo/2)};
}
template<u p,bool aux>BOTH u lift4(Lift L){
    constexpr l lo=aux?l(t0)*t1:l(q0)*q1;
    constexpr l hi=aux?l(t2)*t3:l(q2)*q3;
    auto r=add<p>(u(L.a%p),mul<p>(u(L.b%p),mf<p>(lo)));
    if(L.minus)r=sub<p>(r,u((lo%p)*(hi%p)%p));return r;
}
template<u p>BOTH u drop4(u x,Lift rem){
    constexpr u h=mf<p>(power((l(t0)*t1%p)*(l(t2)*t3%p)%p,p-2,p));
    return mul<p>(sub<p>(x,lift4<p,true>(rem)),h);
}
BOTH int giant(int j){
    int k=power(5,(j/2)*c,2*E);return ((j&1)?2*E-k:k)/2;
}
BOTH int baby(int j){return power(5,j,2*E)/2;}
BOTH int invgiant(int j){return (inv32(1+2*giant(2*j))%(2*E))/2;}
BOTH int matoff(int row,int h,int j){return (row*4+h)*E+j;}
BOTH int off(int row,int h,int j){return (row*8+h)*E+j;}
BOTH int destination(int diag,int part){return ((diag/c)*charts+part)*c+diag%c;}
}
