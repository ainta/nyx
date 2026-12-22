#pragma once
#include "fixture.hpp"
#include "plan.hpp"
namespace bz {
using Sparse=Secret<D>;
using Full=Secret<N>;
using Keys=vector<Pair>;
using Vec=vector<Pair>;
inline int direction(int m,int i){return (m*i)&(2*D-1);}
struct Switches {
    Keys into,baby,last,back;
    size_t bytes()const{return sizeof(Pair)*(into.size()+baby.size()+last.size()+back.size());}
    explicit Switches(Shape s):into(s.in*T*4*D),baby(s.count()*4*D),last(s.giant()*4*D),back(2*T*4*D){}
    // Evaluation material is independent of all checkpoint weights and inputs.
    void make(const Data&ctx,Coins&coins,const Full&parent,const Full&target){
        auto s=ctx.s;
        Sparse source(coins),small(coins),middle(coins),finalKey(coins);
        for(int i=0;i<s.in;i++)for(int j=0;j<T;j++){
            int r=i*T/s.in;
            int off=(r-j+T)%T;
            for(int k=0;k<D;k++){
                int a=k+(r<j);
                source.coeff[a%D]=(a>=D?-1:1)*parent.coeff[k*T+off];
            }
            source.run();
            keyrow(source,small,into.data()+s.es(i,j)*4*D,0,coins);
        }
        for(int j=0;j<s.count();j++)keyrow(small,middle,baby.data()+j*4*D,ctx.baby[j],coins);
        for(int j=0;j<s.giant();j++)keyrow(middle,finalKey,last.data()+j*4*D,ctx.giant[j],coins);
        // Two independent RLWE samples at degree N, serialized by residue mod T.
        // No small-degree secret is used as the encryption key of these two samples.
        Full from(coins);
        std::fill(from.coeff.begin(),from.coeff.end(),0);
        for(int j=0;j<D;j++)from.coeff[j*T]=finalKey.coeff[j];
        from.run();
        Vec mem(4*N);
        for(int kind=0;kind<2;kind++){
            keyrow(from,target,mem.data(),kind?N-1:0,coins);
            domain_cpu<N>(mem.data(),true);
            for(int k=0;k<T;k++){
                Pair*dst=back.data()+(kind*T+k)*4*D;
                for(int l0=0;l0<4;l0++)for(int j=0;j<D;j++)dst[l0*D+j]=mem[l0*N+j*T+k];
                domain_cpu<D>(dst,false);
            }
        }
        ok(bytes()==size_t(s.keycount())*4*D*sizeof(Pair),"key bytes");
    }
};
template<class T>void writevec(FILE*f,const vector<T>&v){write_exact(f,v.data(),v.size());}
template<class T>void readvec(FILE*f,vector<T>&v){read_exact(f,v.data(),v.size());}
inline void save(FILE*f,const Switches&sw){for(auto *v:{&sw.into,&sw.baby,&sw.last,&sw.back})writevec(f,*v);}
inline void get(FILE*f,Switches&sw){for(auto *v:{&sw.into,&sw.baby,&sw.last,&sw.back})readvec(f,*v);}
}
