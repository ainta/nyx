#include "power.hpp"
#include "ref.hpp"
using namespace ck32;
int main(){
    Coins r;
    Full src(r),dst(r);
    auto input=[](auto&x){for(auto &v:x.coeff){int t=getchar();ok(t==0||t==1||t==255,"coeff");v=int8_t(t);}x.run();};
    input(src);input(dst);ok(getchar()==EOF,"end");
    auto f=file("tmp/cj_cu7.keys","wb");
    {
        Data plan;plan.init(gu);bz::Switches sw(gu);sw.make(plan,r,src,dst);save(f,sw);fclose(f);
    }
    {
        PowerKeys k;k.make(src,dst,r);
        domain_cpu<N>(k.back.data(),true);bz::Vec g(4*N);
        for(int j=0;j<L;j++){
            for(int h=0;h<4;h++)for(int i=0;i<E;i++)g[(j*4+h)*E+i]=k.back[h*N+L*i+j];
            domain_cpu<E>(g.data()+j*4*E,false);
        }
        k.back=std::move(g);f=file("tmp/ck_c2.bank","wb");k.save(f);fclose(f);
    }
    {
        cn::Key<N>a(r),bb(r);a.v=src.coeff;
        for(int j=0;j<N;j++)bb.v[(5*j)%N]=((5*j/N)&1?-1:1)*dst.coeff[j];
        a.update();bb.update();cn::Switches sw;sw.make(bb,a,r);
        f=file("tmp/cv/down.keys","wb");sw.write(f);fclose(f);
    }
}
