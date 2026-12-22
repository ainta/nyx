#pragma once
#include "core.hpp"
#ifdef BZ_EARLY_CONJ
#include "paired_first.hpp"
#else
namespace bz {
// All coefficients and ciphertext residues are standard. Only table constants
// and keys are multiplied by R. The p limbs of the second component are zero
// at the input of a switch, so only the multiplier is extended.
struct Shape {
    int in,g,begin,baby,w;
    BOTH int out() const {return g-begin;}
    BOTH int giant() const {return D/baby;}
    BOTH int count() const {return baby;}
    BOTH int stride()const{return T/(2*g);}
    BOTH int step(int j)const{return (begin+j)*stride();}
    BOTH int es(int k,int j)const{return k*T+j;}
    BOTH int fold() const {return !begin;}
    BOTH int branches() const {return out()+fold();}
    BOTH int index(int j)const{return j<out()?j:0;}
    BOTH int offset(int j)const{return j<out()?step(j):T/2;}
    BOTH int inoff(int s,int limb,int y)const{return (s*4+limb)*D+y;}
    BOTH int small(int k,int j,int l,int y)const{return ((k*count()+j)*2+l)*D+y;}
    BOTH int smcol(int j,int k,int f)const{return k*count()+j;}
    BOTH int wrow(int r,int t,int k,int j,int f)const{return (r*giant()+2*t+f)*(count()*in)+smcol(j,k,f);}
    BOTH int keycount()const{return in*T+count()+giant()+T*2;}
    BOTH int64_t wsize()const{return int64_t(in)*out()*D*D;}
    void check() const {
        ok((in==1||in==4)&&(g==1||g==2||g==8),"blocks");
        ok((g==8)==(begin==1)&&in*g<=8,"projection");
        ok(16<=baby&&baby<=512&&H%baby==0&&w>=0&&w<=64,"layout");
    }
};
constexpr int nsteps=1024;
struct Data {
    Shape s;
    int baby[nsteps],giant[nsteps],inv[nsteps];
    Tables<D> mod[4];
    // formula for the integer edge multiplier and powers of Y
    u edge[4*D];
    void init(Shape a){
        s=a;a.check();
        for(int j=0;j<a.count();j++){
            u k=power(5,j,2*D);
            baby[j]=k/2;
        }
        for(int j=0;j<a.giant();j++){
            u k=power(5,a.baby*(j/2),2*D); if(j&1)k=2*D-k;
            giant[j]=k/2;inv[j]=(inv32(k)%(2*D))/2;
        }
        each([&](auto tag){
            constexpr u p=tag.value;int l=pid<p>();
            mod[l].template build<p>();
            for(int i=0;i<D;i++){
                u v=mf<p>(1);
                for(int j=0;j<a.w;j++)v=add<p>(v,mod[l].roots[((2*i+1)*j)&(2*D-1)]);
                edge[l*D+i]=v;
            }
        });
    }
};
template<u p>BOTH u rot_factor(const Data&d,int i,bool inverse){
    const u*t=d.mod[pid<p>()].roots;return t[(inverse?2*D-1-2*i:2*i+1)];
}
template<u p>BOTH Pair operate(const Data&ctx,const Pair*values,const Pair*back,int pos,int y){
    const Shape s=ctx.s;
    constexpr int l0=pid<p>();
    const int inv=D-1-y;
    const u y1=rot_factor<p>(ctx,y,false),y2=rot_factor<p>(ctx,y,true);
    Pair v{};u b=0;
    for(int j=0;j<s.branches();j++){
        int t=s.offset(j);int jj=s.index(j);
        auto a=values[s.inoff(jj,l0,y)],ar=values[s.inoff(jj,l0,inv)];
        if(j>=s.out()){
            a=dot<p>(ctx.edge[l0*D+y],a);
            ar=dot<p>(ctx.edge[l0*D+inv],ar);
        }
        if constexpr(l0<2){
            if(pos==t)b=add<p>(b,a.b);
            if(pos==((T-t)&(T-1)))b=add<p>(b,t?mul<p>(ar.b,y2):ar.b);
        }
        auto k1=back[s.inoff((T+pos-t)&(T-1),l0,y)];
        auto k2=back[s.inoff(T+((pos+t)&(T-1)),l0,y)];
        // pos = residue after multiplication by X^(+t) or X^(-t)
        v=plus<p>(v,dot<p>(pos<t?mul<p>(a.a,y1):a.a,k1));
        v=plus<p>(v,dot<p>(pos+t>=T?mul<p>(ar.a,y2):ar.a,k2));
    }
    if constexpr(l0<2)v=plus_b<p>(v,mul<p>(b,mf<p>(P)));
    return v;
}
}

#endif
