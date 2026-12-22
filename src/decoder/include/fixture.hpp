#pragma once
#include "core.hpp"
#include <random>
#include <limits>
// Known inputs, test keys only. The fixed-seed option is for reproducibility.
// Live fixture draws use the installed libcrypto. No production sampler assurance.
extern "C" int RAND_bytes(unsigned char*,int);
namespace bz {
struct Coins {
    static constexpr int block=4096;
    u buf[block];int pos=block;
    std::mt19937_64 gen;bool known;
    Coins(l seed=0):gen(seed),known(seed!=0) {}
    void refill(){
        if(known){for(int j=0;j<block;j+=2){l x=gen();buf[j]=x;buf[j+1]=x>>32;}}
        else ok(RAND_bytes((unsigned char*)buf,sizeof buf)==1,"test randomness");
        pos=0;
    }
    u raw(){if(pos==block)refill();return buf[pos++];}
    int ternary(){u x;do{x=raw();}while(x==UINT32_MAX);return int(x%3)-1;}
    template<u p>u random(){u x;do{x=raw()&((1u<<((p>=(1u<<27))?28:26))-1);}while(x>=p);return x;}
    int error(){
        // Signed magnitude with sigma=3.2. Half unit CDF at zero is accounted in the absolute-value law.
        static const auto tab=[](){
            std::array<l,32>v{};long double f=1,c=0;
            for(int i=1;i<=32;i++)f+=2*expl(-i*i/(2*3.2L*3.2L));
            for(int i=0;i<32;i++){
                c+=(i?2:1)*expl(-i*i/(2*3.2L*3.2L));
                v[i]=l(std::min(1.L,c/f)*ldexpl(1.L,63));
            }
            return v;
        }();
        l r=l(raw())<<32;r|=raw();int h=0;
        while(h<32 && (r>>1)>=tab[h])h++;
        return r&1?h:-h;
    }
};
template<int d>struct Secret {
    vector<int> coeff;
    vector<u> sp;
    explicit Secret(Coins&g):coeff(d),sp(4*d){
        for(auto &x:coeff)x=g.ternary();
        run();
    }
    void run(){
        each([&](auto tag){
            constexpr u p=tag.value;auto z=sp.data()+d*pid<p>();
            for(int x=0;x<d;x++)z[x]=signed_mod<p>(coeff[x]);
            cpu<d>().template fw<p>(z);for(int x=0;x<d;x++)z[x]=mont<p>(z[x]);
        });
    }
};
template<int d>inline void keyrow(const Secret<d>&src,const Secret<d>&dst,Pair*out,int k,Coins&g,bool coefficient=false,int*noise=nullptr){
    // k is the automorphism index. P*s(src) is added on Q only.
    vector<int>err(d);for(auto&x:err)x=g.error();
    if(noise)std::copy(err.begin(),err.end(),noise);
    vector<u>e(d);
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int j=pid<p>();
        for(int i=0;i<d;i++)e[i]=signed_mod<p>(err[i]);
        cpu<d>().template fw<p>(e.data());
        for(int y=0;y<d;y++){
            const u a=g.random<p>();
            u b=sub<p>(e[y],mul<p>(a,dst.sp[j*d+y]));
            if constexpr(j<2)b=add<p>(b,coefficient?signed_mod<p>(i64(P)*src.coeff[k]):mul<p>(P%p,src.sp[j*d+slot(k,y,d)]));
            out[j*d+y]=prm<p>({a,b});
        }
    });
}
// Coefficients arranged as [limb][slab][coefficient][a,b].
// Selector input a in coefficient order and b in spectral order.
template<int d,int slabs>void query(Pair*out,const Secret<d>&sec,int token,l factor,Coins&g,
                                  const i64*external=nullptr, bool ntt_a=false){
    vector<u>a(d),b(d);
    vector<int>err(d);
    for(int k=0;k<slabs;k++){
        for(int i=0;i<d;i++)err[i]=g.error();
        each<2>([&](auto tag){
            constexpr u p=tag.value;constexpr int j=pid<p>();
            Pair*f=out+(j*slabs+k)*d;
            for(int i=0;i<d;i++){
                i64 x=external?external[k*d+i]:i64(factor)*(token==k*d+i);
                b[i]=signed_mod<p>(err[i]+x);f[i].a=a[i]=g.random<p>();
            }
            cpu<d>().template fw<p>(a.data());cpu<d>().template fw<p>(b.data());
            for(int i=0;i<d;i++){
                f[i].b=sub<p>(b[i],mul<p>(a[i],sec.sp[j*d+i]));
                if(ntt_a)f[i].a=a[i];
            }
        });
    }
}
template<int d>void decrypt(const Pair*c,const Secret<d>&s,i64*out,bool spectral=false,int step=d){
    vector<u>tmp(2*d);
    each<2>([&](auto tag){
        constexpr u p=tag.value;constexpr int j=pid<p>();auto a=tmp.data()+j*d;
        for(int i=0;i<d;i++)a[i]=c[j*step+i].a;
        if(!spectral)cpu<d>().template fw<p>(a);
        for(int i=0;i<d;i++){
            a[i]=mul<p>(a[i],s.sp[j*d+i]);
            if(spectral)a[i]=add<p>(a[i],c[j*step+i].b);
        }
        cpu<d>().template bw<p>(a);
        if(!spectral)for(int i=0;i<d;i++)a[i]=add<p>(a[i],c[j*step+i].b);
    });
    for(int i=0;i<d;i++)out[i]=centered(join<A,B0>(tmp[i],tmp[i+d]));
}
template<int d>void domain_cpu(Pair*arr,bool inv){
    vector<u>x(d);
    each([&](auto tag){
        constexpr u p=tag.value;
        auto v=arr+pid<p>()*d;
        for(int t=0;t<2;t++){
            for(int i=0;i<d;i++)x[i]=t?v[i].b:v[i].a;
            if(inv)cpu<d>().template bw<p>(x.data());else cpu<d>().template fw<p>(x.data());
            for(int i=0;i<d;i++)(t?v[i].b:v[i].a)=x[i];
        }
    });
}
template<int d>void rounded_cpu(const Pair*in,Pair*dst){
    for(int i=0;i<d;i++){
        l a=join<U,V0>(in[i+2*d].a,in[i+3*d].a);
        l b=join<U,V0>(in[i+2*d].b,in[i+3*d].b);
        dst[i]={drop<A>(in[i].a,a),drop<A>(in[i].b,b)};
        dst[i+d]={drop<B0>(in[i+d].a,a),drop<B0>(in[i+d].b,b)};
    }
}
}
