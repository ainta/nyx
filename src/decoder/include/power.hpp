#pragma once
#include "limbs.hpp"
// Separate directed evaluation branch for energy. At the bottom the two
// data primes are U,V0 and the two auxiliary primes are A,B0, in that order
// of roles. Arrays themselves keep bz's fixed ABI A,B0,U,V0.
namespace ck32{
using namespace cj;
constexpr int E=8192,L=N/E,spread=16,steps=3;
static_assert(L==8&&E/2==spread*spread*spread);
using Half=Secret<E>;
template<u p>BOTH u removeQ(u z,l rem){
    constexpr u inv=mf<p>(power(Q%p,p-2,p));
    return mul<p>(sub<p>(z,lift<p>(rem,Q)),inv);
}
template<u p>BOTH u removeR(u z,u rem){
    constexpr u inv=mf<p>(power(R,p-2,p));
    u r=rem>R/2?rem+(p-R):rem;
    return mul<p>(sub<p>(z,r),inv);
}
template<int d>void make_row(const Secret<d>&x,const Secret<d>&y,int k,Coins&g,Pair*dest){
    vector<int>w(d);for(auto&v:w)v=g.error();
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int h=pid<p>();vector<u>a(d);
        for(int i=0;i<d;i++)a[i]=signed_mod<p>(w[i]);
        cpu<d>().template fw<p>(a.data());
        for(int i=0;i<d;i++){
            u r=g.random<p>(),s=sub<p>(a[i],mul<p>(r,y.sp[h*d+i]));
            if constexpr(h>=2)s=add<p>(s,mul<p>(Q%p,x.sp[h*d+slot(k,i,d)]));
            dest[h*d+i]=prm<p>({r,s});
        }
    });
}
BOTH int ixrot(int t){return power(5,(t%spread)*(1<<(4*(t/spread))),2*E)/2;}
struct PowerKeys {
    Vec fold,trace,back;
    PowerKeys():fold(L*2*4*E),trace(steps*spread*4*E),back(4*N){}
    void make(const Full&src,const Full&dst,Coins&g){
        vector<u>v(N);for(int i=0;i<N;i++)v[i]=red<A>(mul<A>(src.sp[i],src.sp[i]));
        cpu<N>().bw<A>(v.data());vector<int>s2(N);
        for(int i=0;i<N;i++){s2[i]=int(v[i])-int(v[i]>A/2)*int(A);ok(abs(s2[i])<=N,"s2");}
        Half s(g),r(g);
        for(int t=0;t<2*L;t++){
            int j=t%L,h=(L-j)%L;
            auto&coef=t>=L?s2:src.coeff;
            for(int y=0;y<E;y++){
                int pos=y+int(j>0);
                r.coeff[pos%E]=(pos>=E?-1:1)*coef[L*y+h];
            }
            r.run();make_row(r,s,0,g,fold.data()+t*4*E);
        }
        for(int t=0;t<steps;t++){
            Half z(g);
            for(int k=0;k<spread;k++){
                int j=t*spread+k;make_row(s,z,ixrot(j),g,trace.data()+j*4*E);
            }
            s=std::move(z);
        }
        // Encode the final eight repeated sections in the source of one
        // full-size switch, under the independent full-size destination.
        Full embed(g);
        for(int j=0;j<N;j++)embed.coeff[j]=s.coeff[j/L];
        embed.run();make_row(embed,dst,0,g,back.data());
    }
    size_t bytes(){return sizeof(Pair)*(fold.size()+trace.size()+back.size());}
    void save(FILE*f){for(auto*v:{&fold,&trace,&back})writevec(f,*v);}
};
inline Vec square(const Vec&src,u m){
    vector<u>all(3*3*N);
    trio([&](auto tag,int h){
        constexpr u p=tag.value;
        for(int i=0;i<N;i++){
            auto w=src[h*N+i];
            u a=mf<p>(l(w.a)*m),b=mf<p>(l(w.b)*m);
            all[h*N+i]=mul<p>(add<p>(a,a),w.b);
            all[(3+h)*N+i]=mul<p>(a,w.a);
            all[(6+h)*N+i]=mul<p>(b,w.b);
        }
        for(int j=0;j<3;j++)bw<p>(all.data()+(j*3+h)*N);
    });
    Vec z(2*L*4*E);
    // First 8 sections hold the coefficient of s, the next 8 the coefficient
    // of s^2. Only section 0 of the constant enters the selected output.
    for(int j=0;j<2*L;j++)for(int y=0;y<E;y++){
        int pos=y*L+j%L,base=3*N*(j/L)+pos;
        u lo=removeR<U>(all[base],all[base+2*N]),hi=removeR<V0>(all[base+N],all[base+2*N]);
        z[(j*4+2)*E+y]={lo,j?0:removeR<U>(all[6*N+pos],all[8*N+pos])};
        z[(j*4+3)*E+y]={hi,j?0:removeR<V0>(all[7*N+pos],all[8*N+pos])};
    }
    return z;
}
template<int d>void up(Pair*z){
    for(int i=0;i<d;i++){
        l a=join<U,V0>(z[i+2*d].a,z[i+3*d].a);
        z[i]={lift<A>(a,P),0};z[i+d]={lift<B0>(a,P),0};
    }
    domain_cpu<d>(z,false);
}
template<int d>void down(Pair*z){
    domain_cpu<d>(z,true);
    for(int i=0;i<d;i++){
        l a=join<A,B0>(z[i].a,z[i+d].a),b=join<A,B0>(z[i].b,z[i+d].b);
        auto x=z[i+2*d],y=z[i+3*d];
        z[i+2*d]={removeQ<U>(x.a,a),removeQ<U>(x.b,b)};
        z[i+3*d]={removeQ<V0>(y.a,a),removeQ<V0>(y.b,b)};
    }
}
inline Vec reduce(Vec&x,const Pair*keys,int stage){
    Vec v(4*E);
    for(int r=0;r<(stage<0?spread:1);r++)up<E>(x.data()+r*4*E);
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int h=pid<p>();
        for(int j=0;j<spread;j++){
            int k=stage<0?0:ixrot(stage*spread+j),r=stage<0?j:0;
            for(int i=0;i<E;i++){
                auto q=x[(r*4+h)*E+slot(k,i,E)];
                auto a=dot<p>(q.a,keys[(j*4+h)*E+i]);
                if constexpr(h>=2)a=plus_b<p>(a,mul<p>(q.b,mf<p>(Q)));
                v[h*E+i]=plus<p>(v[h*E+i],a);
            }
        }
    });
    down<E>(v.data());return v;
}
inline Vec sum(Vec x,const PowerKeys&bank){
    auto v=reduce(x,bank.fold.data(),-1);
    for(int h=0;h<steps;h++)v=reduce(v,bank.trace.data()+h*spread*4*E,h);
    return v;
}
inline Vec placement(const Vec&v,u m,i64 bias,const PowerKeys&keys){
    Vec x(4*N);
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int h=pid<p>();
        if constexpr(h>=2){
            Pair total{},z{};
            for(int y=0;y<E;y++)total=plus<p>(total,v[h*E+y]);
            for(int y=0;y<E;y++){
                z=plus<p>(z,v[h*E+y]);
                u a=mul<p>(mf<p>(m),sub<p>(add<p>(z.a,z.a),total.a));
                u b=add<p>(mul<p>(mf<p>(m),sub<p>(add<p>(z.b,z.b),total.b)),signed_mod<p>(bias));
                for(int j=0;j<L;j++)x[h*N+L*y+j]={j?0:a,b};
            }
        }
    });
    up<N>(x.data());
    each([&](auto tag){
        constexpr u p=tag.value;constexpr int h=pid<p>();
        for(int i=0;i<N;i++){
            auto t=x[h*N+i];auto a=dot<p>(t.a,keys.back[h*N+i]);
            if constexpr(h>=2)a=plus_b<p>(a,mul<p>(mf<p>(Q),t.b));
            x[h*N+i]=a;
        }
    });
    down<N>(x.data());
    return Vec(x.begin()+2*N,x.end());
}
}
