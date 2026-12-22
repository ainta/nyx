#pragma once
#include "keys.hpp"
#include <omp.h>
namespace bz {
// Standard-residue CPU reference. Degree-D polynomials are physically adjacent.
template<int n>void convert(Pair*value,bool inverse,bool aux){
    vector<u> v(n);
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int h=pid<p>();
        if(h>=2&&!aux)return;
        Pair*t=value+h*n;
        for(int k=0;k<1+(h<2);k++){
            for(int j=0;j<n;j++)v[j]=k?t[j].b:t[j].a;
            if(inverse)cpu<n>().template bw<p>(v.data());else cpu<n>().template fw<p>(v.data());
            for(int j=0;j<n;j++)(k?t[j].b:t[j].a)=v[j];
        }
    });
}
inline void extend(Pair*z){
    for(int y=0;y<D;y++){
        l a=join<A,B0>(z[y].a,z[D+y].a);
        z[y+2*D]={lift<U>(a,Q),0};
        z[y+3*D]={lift<V0>(a,Q),0};
    }
    convert<D>(z,false,true);
}
inline void moddown(Pair*in,Pair*out){
    domain_cpu<D>(in,true);
    rounded_cpu<D>(in,out);
}
inline Vec p_to_sub(const Vec&inp,const Data&ctx,const Switches&sw){
    auto s=ctx.s;
    Vec c(T*4*D),z(s.in*4*D);
    #pragma omp parallel for
    for(int j=0;j<T;j++){
        auto q=c.data()+j*4*D;
        for(int h=0;h<2;h++)for(int y=0;y<D;y++)q[h*D+y]=inp[h*N+y*T+j];
        extend(q);
    }
    for(int k=0;k<s.in;k++){
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int l0=pid<p>();
            for(int y=0;y<D;y++){
                Pair total{};
                for(int j=0;j<T;j++){
                    auto x=c[s.inoff(j,l0,y)];
                    total=plus<p>(total,dot<p>(x.a,sw.into[s.inoff(s.es(k,j),l0,y)]));
                    if constexpr(l0<2)if(k*T/s.in==j)total=plus_b<p>(total,mul<p>(x.b,mf<p>(P)));
                }
                z[s.inoff(k,l0,y)]=total;
            }
        });
        auto q=z.data()+k*4*D;
        moddown(q,q);
        extend(q);
    }
    return z;
}
inline Vec prepare_shifts(const Vec&compact,const Data&ctx,const Switches&sw){
    const auto s=ctx.s;
    Vec answer(s.in*s.count()*2*D);
    #pragma omp parallel for
    for(int i=0;i<s.in*s.count();i++){
        Vec z(4*D);int k=i/s.count(),j=i%s.count();
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int l0=pid<p>();
            for(int y=0;y<D;y++){
                auto x=compact[s.inoff(k,l0,slot(ctx.baby[j],y,D))];
                Pair v=dot<p>(x.a,sw.baby[s.inoff(j,l0,y)]);
                if constexpr(l0<2)v=plus_b<p>(v,mul<p>(x.b,mf<p>(P)));
                z[l0*D+y]=v;
            }
        });
        auto dst=answer.data()+i*2*D;
        moddown(z.data(),dst);
        convert<D>(dst,false,false);
    }
    return answer;
}
inline void prepare_rns(const Data&ctx,const int*weights,u*dest){
    const auto s=ctx.s;
    #pragma omp parallel for schedule(static)
    for(int diag=0;diag<int(s.wsize()/D);diag++){
        const int j=(diag/2)%H,k=(diag/D)%s.in,r=diag/(D*s.in),g=j/s.baby;
        int row=s.wrow(r,g,k,j%s.baby,diag%2);
        each<2>([&](auto tag){
            constexpr u p=tag.value;u tmp[D];
            for(int i=0;i<D;i++)tmp[i]=signed_mod<p>(weights[diag*D+i]);
            cpu<D>().template fw<p>(tmp);
            for(int i=0;i<D;i++)dest[(row*2+pid<p>())*D+i]=mont<p>(tmp[slot(ctx.inv[(row/(s.in*s.count()))%s.giant()],i,D)]);
        });
    }
}
inline Vec dense(const Data&ctx,const Vec&x,const u*w){
    auto s=ctx.s;Vec out(s.out()*s.giant()*4*D);
    #pragma omp parallel for
    for(int t=0;t<s.out()*s.giant();t++){
        auto dst=out.data()+4*D*t;
        each<2>([&](auto tag){
            constexpr u p=tag.value;constexpr int l0=pid<p>();
            for(int b=0;b<s.count()*s.in;b++){
                auto pix=w+((t*s.count()*s.in+b)*2+l0)*D;
                auto psh=x.data()+(b*2+l0)*D;
                for(int i=0;i<D;i++){
                    dst[l0*D+i]=plus<p>(dst[l0*D+i],dot<p>(pix[i],psh[i]));
                }
            }
        });
        convert<D>(dst,true,false);
        extend(dst);
    }
    return out;
}
inline Vec finish(const Data&ctx,const Vec&grouped,const Switches&sw){
    auto s=ctx.s;
    Vec final(s.out()*4*D);
    #pragma omp parallel for
    for(int r=0;r<s.out();r++){
        auto dst=final.data()+4*D*r;
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int l0=pid<p>();
            for(int j=0;j<s.giant();j++)for(int y=0;y<D;y++){
                auto x=grouped[s.inoff(r*s.giant()+j,l0,slot(ctx.giant[j],y,D))];
                auto z=dot<p>(x.a,sw.last[s.inoff(j,l0,y)]);
                if constexpr(l0<2)z=plus_b<p>(z,mul<p>(x.b,mf<p>(P)));
                dst[l0*D+y]=plus<p>(dst[l0*D+y],z);
            }
        });
        moddown(dst,dst);
        extend(dst);
    }
    return final;
}
inline Vec toparent(const Data&ctx,const Vec&final,const Switches&sw){
    Vec y(2*N);
    #pragma omp parallel for
    for(int r=0;r<T;r++){
        Vec x(4*D);
        each([&](auto tag){
            constexpr u p=tag.value;
            for(int j=0;j<D;j++)x[pid<p>()*D+j]=operate<p>(ctx,final.data(),sw.back.data(),r,j);
        });
        moddown(x.data(),x.data());
        for(int j=0;j<D;j++)for(int h=0;h<2;h++)y[h*N+T*j+r]=x[h*D+j];
    }
    return y;
}
inline Vec reference(const Data&ctx,const Vec&inp,const u*weights,const Switches&sw){
    auto x=p_to_sub(inp,ctx,sw);
    auto sh=prepare_shifts(x,ctx,sw);
    auto raw=dense(ctx,sh,weights);
    auto combined=finish(ctx,raw,sw);
    return toparent(ctx,combined,sw);
}
}
