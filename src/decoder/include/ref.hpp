#pragma once
#include "grid.hpp"
#include "fixture.hpp"
#include <omp.h>
namespace cn {
using Vec=vector<Pair>;
template<int n,u p>struct Modulus {
    u table[2*n],inv[n];
    int perm[n];
    Modulus(){
        constexpr u omega=power(generator<p>(),(p-1)/(2*n),p);
        static_assert(power(omega,n,p)==p-1);
        table[0]=mf<p>(1);for(int i=1;i<2*n;i++)table[i]=l(table[i-1])*omega%p;
        for(int i=0,j=0;i<n;i++){
            perm[i]=j;int k=n/2;for(;k&&(k&j);k/=2)j^=k;j^=k;
            inv[i]=l(table[(-i)&(2*n-1)])*power(n,p-2,p)%p;
        }
    }
    void transform(u*x,bool back)const{
        if(!back)for(int i=0;i<n;i++)x[i]=mul<p>(x[i],table[i]);
        for(int i=0;i<n;i++)if(perm[i]>i)std::swap(x[i],x[perm[i]]);
        for(int k=1;k<n;k*=2)for(int i=0;i<n;i+=2*k)
            for(int j=0;j<k;j++){
                u a=x[i+j],b=mul<p>(x[i+k+j],table[(j*(back?-n:n)/k)&(2*n-1)]);
                x[i+j]=add<p>(a,b);x[i+k+j]=sub<p>(a,b);
            }
        if(back)for(int i=0;i<n;i++)x[i]=mul<p>(x[i],inv[i]);
    }
};
template<int n,u p>void ntt(u*x,bool back=false){static const Modulus<n,p> m;m.transform(x,back);}
template<int n,int count=8>void cvt(Pair*a,bool back=false,bool both=false){
    vector<u>x(n);
    run<count>([&](auto t){
        constexpr int h=t.value;constexpr u p=mod<h>();
        Pair*in=a+h*n;
        for(int j=0;j<1+(h<4||both);j++){
            for(int i=0;i<n;i++)x[i]=j?in[i].b:in[i].a;
            ntt<n,p>(x.data(),back);
            for(int i=0;i<n;i++)(j?in[i].b:in[i].a)=x[i];
        }
    });
}
template<int n>struct Key{
    vector<int>v;vector<u>s;
    Key(Coins&rand):v(n),s(9*n){
        for(auto&a:v)a=rand.ternary();update();
    }
    void update(){
        run<9>([&](auto t){constexpr int h=t.value;constexpr u p=mod<h>();auto z=s.data()+h*n;
            for(int i=0;i<n;i++)z[i]=signed_mod<p>(v[i]);ntt<n,p>(z);
            for(int i=0;i<n;i++)z[i]=mont<p>(z[i]);});
    }
};
template<u p>u uniform(Coins&rand){constexpr u lim=UINT32_MAX-UINT32_MAX%p;u v;do{v=rand.raw();}while(v>=lim);return v%p;}
template<int n>void gen(const Key<n>&x,const Key<n>&y,Pair*dst,int k,Coins&r){
    vector<int>noise(n);for(auto&t:noise)t=r.error();
    run([&](auto t){
        constexpr int h=t.value;constexpr u p=mod<h>();vector<u>v(n);
        for(int i=0;i<n;i++)v[i]=signed_mod<p>(noise[i]);ntt<n,p>(v.data());
        for(int i=0;i<n;i++){
            auto a=uniform<p>(r);
            auto b=sub<p>(v[i],mul<p>(a,y.s[h*n+i]));
            if constexpr(h<4)b=add<p>(b,mul<p>(red<p>(montT<p>()),x.s[h*n+slot(k,i,n)]));
            dst[h*n+i]=prm<p>({a,b});
        }
    });
}
template<class A>void save(FILE*f,const vector<A>&v){write_exact(f,v.data(),v.size());}
template<class A>void read(FILE*f,vector<A>&v){read_exact(f,v.data(),v.size());}
struct Switches{
    Vec enter,early,late,exit;
    Switches():enter(charts*L*8*E),early(c*8*E),late(2*g*8*E),exit(8*N){}
    void make(const Key<N>&x,const Key<N>&y,Coins&rand){
        Key<E>src(rand),start(rand),middle(rand),last(rand);
        for(int j=0;j<charts*L;j++){
            int r=j/L*L/charts,k=j%L,w=(r-k+L)%L;
            for(int i=0;i<E;i++){
                int f=i+(r<k);src.v[f%E]=(f>=E?-1:1)*x.v[i*L+w];
            }
            src.update();gen(src,start,enter.data()+8*E*j,0,rand);
        }
        for(int j=0;j<c;j++)gen(start,middle,early.data()+j*8*E,baby(j),rand);
        for(int j=0;j<2*g;j++)gen(middle,last,late.data()+j*8*E,giant(j),rand);
        Key<N>from(rand);for(int i=0;i<N;i++)from.v[i]=i%L?0:last.v[i/L];from.update();
        gen(from,y,exit.data(),0,rand);
    }
    size_t bytes(){return (enter.size()+early.size()+late.size()+exit.size())*sizeof(Pair);}
    void write(FILE*f){
        save(f,enter);save(f,early);save(f,late);
        auto a=exit;cvt<N>(a.data(),true,true);
        Vec enc(8*N);
        for(int k=0;k<L;k++){
            auto t=enc.data()+k*8*E;
            for(int h=0;h<8;h++)for(int i=0;i<E;i++)t[h*E+i]=a[h*N+i*L+k];
            cvt<E>(t,false,true);
        }
        save(f,enc);
    }
};
template<int count>Vec encrypt(const vector<i64>&m,const Key<N>&key,Coins&rand){
    Vec x(N*count);vector<int>noise(N);for(auto&e:noise)e=rand.error();
    run<count>([&](auto t){
        constexpr int h=t.value;constexpr int ix=h==4?8:h;constexpr u p=mod<ix>();vector<u>v(N);
        for(int i=0;i<N;i++)v[i]=signed_mod<p>(m[i]+noise[i]);ntt<N,p>(v.data());
        for(int i=0;i<N;i++){
            u a=uniform<p>(rand);x[h*N+i]={a,sub<p>(v[i],mul<p>(a,key.s[ix*N+i]))};
        }
    });
    return x;
}
inline Vec select5(const Vec&in,const vector<i64>&mask,vector<u>&mx){
    Vec a(5*N),out(4*N);mx.resize(5*N);
    run<5>([&](auto t){
        constexpr int h=t.value;constexpr u p=mod<(h==4?8:h)>();auto z=mx.data()+h*N;
        for(int i=0;i<N;i++)z[i]=signed_mod<p>(mask[i]);ntt<N,p>(z);
        for(int i=0;i<N;i++){z[i]=mont<p>(z[i]);a[h*N+i]=dot<p>(z[i],in[h*N+i]);}
        vector<u>v(N);
        for(int j=0;j<2;j++){
            for(int i=0;i<N;i++)v[i]=j?a[h*N+i].b:a[h*N+i].a;ntt<N,p>(v.data(),true);
            for(int i=0;i<N;i++)(j?a[h*N+i].b:a[h*N+i].a)=v[i];
        }
    });
    run<4>([&](auto t){constexpr int h=t.value;constexpr u p=mod<h>();
        for(int i=0;i<N;i++){
            auto v=a[h*N+i],z=a[4*N+i];out[h*N+i]={drop1<p,q4>(v.a,z.a),drop1<p,q4>(v.b,z.b)};
        }
    });return out;
}
template<int n>void extend(Pair*z){
    for(int i=0;i<n;i++){
        auto d=digits<q0,q1,q2,q3>(z[i].a,z[n+i].a,z[2*n+i].a,z[3*n+i].a);
        run<8,4>([&](auto tag){constexpr int h=tag.value;z[h*n+i]={lift4<mod<h>(),false>(d),0};});
    }
    cvt<n>(z);
}
template<int n>void down(Pair*z){
    cvt<n>(z,true,true);
    for(int i=0;i<n;i++){
        auto a=digits<t0,t1,t2,t3>(z[4*n+i].a,z[5*n+i].a,z[6*n+i].a,z[7*n+i].a);
        auto b=digits<t0,t1,t2,t3>(z[4*n+i].b,z[5*n+i].b,z[6*n+i].b,z[7*n+i].b);
        run<4>([&](auto tag){constexpr int h=tag.value;constexpr u p=mod<h>();auto v=z[h*n+i];z[h*n+i]={drop4<p>(v.a,a),drop4<p>(v.b,b)};});
    }
}
}
