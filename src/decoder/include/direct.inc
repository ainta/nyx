// Reassemble positive terms at X^(2r). The return switches from a secret
// embedded at stride 16 to the real degree-65536 destination key.
template<u p>DEV Pair direct_term_gu(const Pair*x,const Pair*key,const Data*c,int pos,int y){
    constexpr int h=pid<p>();
    const u om=rot_factor<p>(*c,y,false);
    Pair v{};
    #pragma unroll
    for(int r=0;r<7;r++){
        auto a=x[(4*r+h)*D+y];
        auto k=key[(((T+pos-2*r)&(T-1))*4+h)*D+y];
        v=plus<p>(v,dot<p>(pos<2*r?mul<p>(a.a,om):a.a,k));
        if constexpr(h<2)if(pos==2*r)v=plus_b<p>(v,mul<p>(a.b,mf<p>(P)));
    }
    return v;
}
__global__ void direct_back_gu(const Pair*x,const Pair*key,Pair*dst,const Data*c){
    int pos=blockIdx.y,h=blockIdx.z,y=blockIdx.x*threads+threadIdx.x;
    Pair z{};
    switch(h){
      case 0:z=direct_term_gu<A>(x,key,c,pos,y);break;
      case 1:z=direct_term_gu<B0>(x,key,c,pos,y);break;
      case 2:z=direct_term_gu<U>(x,key,c,pos,y);break;
      default:z=direct_term_gu<V0>(x,key,c,pos,y);break;
    }
    dst[(pos*4+h)*D+y]=z;
}
// Reassemble positive terms at X^(8r). The return switches from a secret
// embedded at stride 16 to the real degree-65536 destination key.
template<u p>DEV Pair direct_term(const Pair*x,const Pair*key,const Data*c,int pos,int y){
    constexpr int h=pid<p>();
    const u om=rot_factor<p>(*c,y,false);
    Pair v{};
    #pragma unroll
    for(int r=0;r<2;r++){
        auto a=x[(4*r+h)*D+y];
        auto k=key[(((T+pos-8*r)&(T-1))*4+h)*D+y];
        v=plus<p>(v,dot<p>(pos<8*r?mul<p>(a.a,om):a.a,k));
        if constexpr(h<2)if(pos==8*r)v=plus_b<p>(v,mul<p>(a.b,mf<p>(P)));
    }
    return v;
}
__global__ void direct_back(const Pair*x,const Pair*key,Pair*dst,const Data*c){
    int pos=blockIdx.y,h=blockIdx.z,y=blockIdx.x*threads+threadIdx.x;
    Pair z{};
    switch(h){
      case 0:z=direct_term<A>(x,key,c,pos,y);break;
      case 1:z=direct_term<B0>(x,key,c,pos,y);break;
      case 2:z=direct_term<U>(x,key,c,pos,y);break;
      default:z=direct_term<V0>(x,key,c,pos,y);break;
    }
    dst[(pos*4+h)*D+y]=z;
}
