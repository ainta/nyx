#pragma once
// Single-prime transformations used ONLY by the independent 32-bit CPU path.
// Standard natural order, odd powers of a primitive 2n-th root. 
#include "convert.hpp"
#include "reference.hpp"
namespace cj {
using namespace bz;
template<u p,int n>struct Mod {
    static constexpr u rootgen(){return p==R ? 7 : primitive<p>();}
    static constexpr u root=power(rootgen(),(p-1)/(2*n),p);
    static_assert(power(root,n,p)==p-1);
    u z[2*n],r[n];
    Mod(){
        z[0]=mf<p>(1);
        for(int i=1;i<2*n;i++)z[i]=u(l(z[i-1])*root%p);
        for(int i=0;i<n;i++)r[i]=u(l(z[(2*n-i)%(2*n)])*power(n,p-2,p)%p);
    }
    template<bool inv>void trans(u*x)const{
        if(!inv)for(int i=0;i<n;i++)x[i]=mul<p>(x[i],z[i]);
        for(int i=0,j=0;i<n;i++){
            if(i<j)std::swap(x[i],x[j]);
            int h=n/2;for(;h&&(h&j);h/=2)j^=h;
            j^=h;
        }
        for(int h=1;h<n;h*=2){
            for(int k=0;k<n;k+=2*h){
                for(int j=0;j<h;j++){
                    u a=x[k+j],b=mul<p>(x[k+h+j],z[((inv?-1:1)*j*(n/h))&(2*n-1)]);
                    x[k+j]=add<p>(a,b);x[k+h+j]=sub<p>(a,b);
                }
            }
        }
        if(inv)for(int j=0;j<n;j++)x[j]=mul<p>(x[j],r[j]);
    }
};
template<u p,int n=N>const Mod<p,n>& root(){static const Mod<p,n> value;return value;}
template<u p,int n=N>void fw(u*x){root<p,n>().template trans<false>(x);}
template<u p,int n=N>void bw(u*x){root<p,n>().template trans<true>(x);}
template<class F>void trio(const F&f){
    f(std::integral_constant<u,U>{},0);
    f(std::integral_constant<u,V0>{},1);
    f(std::integral_constant<u,R>{},2);
}
// Encrypt at the native three-prime top2. Store a,b in NTT order.
inline Vec encode_input(const Full&source,const vector<i64>&x,Coins&coin){
    Vec inp(3*N);vector<int>error(N);for(auto&t:error)t=coin.error();
    trio([&](auto tag,int h){
        constexpr u p=tag.value;
        vector<u>s(N),m(N);
        for(int i=0;i<N;i++){
            s[i]=signed_mod<p>(source.coeff[i]);m[i]=signed_mod<p>(x[i]+error[i]);
        }
        fw<p>(s.data());fw<p>(m.data());
        for(int i=0;i<N;i++){
            u a=coin.random<p>();inp[h*N+i]={a,sub<p>(m[i],mul<p>(a,mont<p>(s[i])))};
        }
    });
    return inp;
}
inline Vec mask_input(const Vec&c,const vector<i64>&mask,vector<u>&mx){
    Vec z(3*N);mx.resize(3*N);
    trio([&](auto tag,int h){
        constexpr u p=tag.value;vector<u>v(N);auto m=mx.data()+h*N;
        for(int i=0;i<N;i++)m[i]=signed_mod<p>(mask[i]);
        fw<p>(m);for(int i=0;i<N;i++)m[i]=mont<p>(m[i]);
        for(int b=0;b<2;b++){
            for(int i=0;i<N;i++)v[i]=mul<p>(m[i],b?c[i+h*N].b:c[i+h*N].a);
            bw<p>(v.data());for(int i=0;i<N;i++)(b?z[i+h*N].b:z[i+h*N].a)=v[i];
        }
    });
    return z;
}
inline Vec narrow(const Vec&c){
    Vec in(2*N);
    for(int i=0;i<N;i++){
        l a=start32(c[i].a,c[N+i].a,c[2*N+i].a);
        l b=start32(c[i].b,c[N+i].b,c[2*N+i].b);
        in[i]={u(a%A),u(b%A)};in[i+N]={u(a%B0),u(b%B0)};
    }
    return in;
}
inline Vec return_pos(const Data&ctx,const Vec&final,const Switches&sw){
    Vec y(2*N);
    #pragma omp parallel for
    for(int pos=0;pos<T;pos++){
        Vec x(4*D);
        each([&](auto tag){
            constexpr u p=tag.value;constexpr int h=pid<p>();
            for(int j=0;j<D;j++){
                Pair v{};
                for(int r=0;r<7;r++){
                    Pair a=final[(r*4+h)*D+j];
                    auto key=sw.back[(((T+pos-2*r)&(T-1))*4+h)*D+j];
                    if(pos<2*r)a.a=mul<p>(a.a,rot_factor<p>(ctx,j,false));
                    v=plus<p>(v,dot<p>(a.a,key));
                    if constexpr(h<2)if(pos==2*r)v=plus_b<p>(v,mul<p>(a.b,mf<p>(P)));
                }
                x[h*D+j]=v;
            }
        });
        moddown(x.data(),x.data());
        for(int j=0;j<D;j++)for(int h=0;h<2;h++)y[h*N+T*j+pos]=x[h*D+j];
    }
    return y;
}
inline Vec terminal(Vec in){
    for(int shift:{2,N/2+1}){
        Vec out(2*N);
        each<2>([&](auto tag){
            constexpr u p=tag.value;constexpr int h=pid<p>();
            for(int j=0;j<N;j++){
                auto x=in[h*N+j],y=in[h*N+((j+N-shift)&(N-1))];
                out[h*N+j]=j<shift?plus<p>(x,y):Pair{sub<p>(x.a,y.a),sub<p>(x.b,y.b)};
            }
        });
        std::swap(in,out);
    }
    Vec out(2*N);
    for(int j=0;j<N;j++){
        l a=end32(join<A,B0>(in[j].a,in[N+j].a));
        l b=end32(join<A,B0>(in[j].b,in[N+j].b));
        out[j]={u(a%U),u(b%U)};out[j+N]={u(a%V0),u(b%V0)};
    }
    return out;
}
inline vector<i64> decode_output(const Vec&out,const Full&dst){
    vector<u> v(2*N);vector<i64>x(N);
    trio([&](auto tag,int h){
        constexpr u p=tag.value;if(h==2)return;
        auto z=v.data()+h*N;const auto s=dst.sp.data()+(h+2)*N;
        for(int i=0;i<N;i++)z[i]=out[h*N+i].a;
        fw<p>(z);for(int i=0;i<N;i++)z[i]=mul<p>(z[i],s[i]);bw<p>(z);
        for(int i=0;i<N;i++)z[i]=add<p>(z[i],out[h*N+i].b);
    });
    for(int i=0;i<N;i++){
        l a=join<U,V0>(v[i],v[i+N]);x[i]=a>P/2?i64(a)-i64(P):i64(a);
    }
    return x;
}
constexpr Shape gu{1,8,1,128,0};
}
