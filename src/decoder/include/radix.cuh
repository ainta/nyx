#pragma once
// ABI of bz/transform.cuh except the intermediate shared layout is now natural.
// Factor the odd-root DFT into three radix-16 steps. Stage zero absorbs the twist.
// Intermediate address maps make each warp occupy all banks in both directions.
namespace bz {
DEV int rev(int i){return i;}
template<u p>DEV u undo(u v,const Data*,int){return mul<p>(v,mf<p>(power(D,p-2,p)));}
template<u p>DEV u twist(u v,const Data*,int){return v;}
BOTH constexpr int reverse4(int i){return (i>>3)|((i>>1)&2)|((i<<1)&4)|((i<<3)&8);}
template<u p>DEV u fastmul(u x,u w){
    auto t=l(x)*w;
    return u(t>>32)+p-hi(u(t)*inv32(p),p);
}
template<u p>DEV u red2(u a){return a>=2*p?a-2*p:a;}
template<u p>DEV u red4(u a){a=red2<p>(a);return a>=p?a-p:a;}
// x is <4p. p<2^28, so fastmul gives <2p. All data stay below 4p.
template<u p,bool inverse,int m>DEV void step16(u* x){
    constexpr u base=power(primitive<p>(),(p-1)/(2*m),p);
    #pragma unroll
    for(int j=0;j<8;j++){
        int k=j&(m-1),i=2*j-k;
        u a=red2<p>(x[i]),z=x[i+m];
        if(k)z=fastmul<p>(z,mf<p>(power(base,inverse?2*m-k:k,p)));
        else z=red2<p>(z);
        x[i]=a+z;x[i+m]=a+2*p-z;
    }
}
template<u p,bool inverse>DEV void local16(u*v){
    u x[16];
    #pragma unroll
    for(int i=0;i<16;i++)x[reverse4(i)]=v[i];
    step16<p,inverse,1>(x);step16<p,inverse,2>(x);step16<p,inverse,4>(x);step16<p,inverse,8>(x);
    #pragma unroll
    for(int i=0;i<16;i++)v[i]=x[i];
}
template<u p,bool inverse,int stage>DEV void digit16(u*v,const Data*c,int pos){
    if constexpr(inverse)local16<p,true>(v);
    auto rt=c->mod[pid<p>()].roots;
    constexpr int stride=stage==0?256:stage==1?16:1;
    constexpr u root=power(primitive<p>(),(p-1)/32,p);
    #pragma unroll
    for(int i=1;i<16;i++){
        u w;
        if constexpr(stage==0)w=mf<p>(power(root,inverse?32-i:i,p));
        else w=rt[((2*pos+1)*(inverse?-stride:stride)*i)&(2*D-1)];
        v[i]=fastmul<p>(v[i],w);
    }
    if constexpr(!inverse)local16<p,false>(v);
}
DEV int sh1(int a,int b,int m){return ((b>>1)<<9)|(m<<5)|(((b^m)&1)<<4)|a;}
DEV int sh2(int a,int m,int n){return ((m>>1)<<9)|(n<<5)|(((m^n)&1)<<4)|(a^m);}
template<u p,bool fwd>DEV void ntt(u*x,const Data*c){
    const int id=threadIdx.x,l0=id&15,l1=id>>4;
    u v[16];
    #pragma unroll
    for(int i=0;i<16;i++)v[i]=x[id+i*256];
    __syncthreads();
    if constexpr(fwd){
        digit16<p,false,0>(v,c,0);
        #pragma unroll
        for(int i=0;i<16;i++)x[sh1(l0,l1,i)]=v[i];
        __syncthreads();
        #pragma unroll
        for(int i=0;i<16;i++)v[i]=x[sh1(l0,i,l1)];
        __syncthreads();
        digit16<p,false,1>(v,c,l1);
        #pragma unroll
        for(int i=0;i<16;i++)x[sh2(l0,l1,i)]=v[i];
        __syncthreads();
        #pragma unroll
        for(int i=0;i<16;i++)v[i]=x[sh2(i,l0,l1)];
        __syncthreads();
        digit16<p,false,2>(v,c,id);
    }else{
        digit16<p,true,2>(v,c,id);
        #pragma unroll
        for(int i=0;i<16;i++)x[sh2(i,l0,l1)]=v[i];
        __syncthreads();
        #pragma unroll
        for(int i=0;i<16;i++)v[i]=x[sh2(l0,l1,i)];
        __syncthreads();
        digit16<p,true,1>(v,c,l1);
        #pragma unroll
        for(int i=0;i<16;i++)x[sh1(l0,i,l1)]=v[i];
        __syncthreads();
        #pragma unroll
        for(int i=0;i<16;i++)v[i]=x[sh1(l0,l1,i)];
        __syncthreads();
        digit16<p,true,0>(v,c,0);
    }
    #pragma unroll
    for(int i=0;i<16;i++)x[id+i*256]=red4<p>(v[i]);
    __syncthreads();
}
}
