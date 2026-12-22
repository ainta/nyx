#include "ref.hpp"
using namespace cn;
int main(){
    for(int front=0;front<2;front++){
        auto f=file(front?"qfront.bin":"m31.bin","rb");
        auto g=file(front?"qfront.map":"m31.map","wb");
        if(!front){i64 v[4];read_exact(f,v,4);write_exact(g,v,4);}
        for(int block=(front?2:0);block<3;block++){
            vector<i64>m(N);read(f,m);
            run<5>([&](auto t){
                constexpr int h=t.value;constexpr u p=mod<(h==4?8:h)>();
                if(h>2&&block!=1)return;
                vector<u>r(N);for(int j=0;j<N;j++)r[j]=signed_mod<p>(m[j]);
                ntt<N,p>(r.data());for(auto&z:r)z=mont<p>(z);
                save(g,r);
            });
        }
        ok(getc(f)==EOF,"extra");fclose(f);fclose(g);
    }
}
