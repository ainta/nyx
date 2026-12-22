#pragma once
#include "ntt.cuh"
namespace cn {
enum Kind{Entry,Early,Late,Exit};
template<int h,Kind mode>DEV Pair switched(const Pair*src,const Pair*key,const Tables*z,int i,int r){
    constexpr u p=mod<h>();
    if constexpr(mode==Entry){
        Pair t{};
        #pragma unroll
        for(int k=0;k<L;k++){
            auto f=src[off(r*L+k,h,i)];
            t=plus<p>(t,dot<p>(f.a,key[off(k,h,i)]));
            if constexpr(h<4)if(k==0)t=plus_b<p>(t,mul<p>(f.b,montT<p>()));
        }
        return t;
    }else if constexpr(mode==Early){
        auto f=src[off(r/c,h,slot(z->little[r%c],i,E))];
        auto t=dot<p>(f.a,key[off(r%c,h,i)]);
        if constexpr(h<4)t=plus_b<p>(t,mul<p>(f.b,montT<p>()));
        return t;
    }else if constexpr(mode==Late){
        Pair t{};u b=0;
        #pragma unroll 8
        for(int k=0;k<2*g;k++){
            auto f=src[off(k/2,h,slot(z->large[k],i,E))];
            t=plus<p>(t,dot<p>(f.a,key[off(k,h,i)]));
            if constexpr(h<4)b=add<p>(b,f.b);
        }
        if constexpr(h<4)t=plus_b<p>(t,mul<p>(b,montT<p>()));
        return t;
    }else{
        auto f=src[h*E+i];
        auto t=dot<p>(f.a,key[off(r,h,i)]);
        if constexpr(h<4)if(!r)t=plus_b<p>(t,mul<p>(f.b,montT<p>()));
        return t;
    }
}
template<Kind mode>__global__ void rotate(const Pair*src,const Pair*key,const Tables*z,Pair*dest){
    int h=blockIdx.z,r=blockIdx.y,i=threadIdx.x+threads*blockIdx.x;
    Pair v{};
    #define CN_SW(k) case k: v=switched<k,mode>(src,key,z,i,r);break
    switch(h){CN_SW(0);CN_SW(1);CN_SW(2);CN_SW(3);CN_SW(4);CN_SW(5);CN_SW(6);CN_SW(7);}
    #undef CN_SW
    dest[off(r,h,i)]=v;
}
template<int h>DEV void prep_impl(const int16_t*in,u*w,const Tables*z,const Data*ctx,u*v){
    constexpr u p=mod<h>();int j=blockIdx.x,k=j%span,r=j/span;
    int row=destination(k,r),perm=z->wards[k/c];
    CN_ALL(i){int t=in[j*E+i];v[eo(i)]=t<0?p+t:t;}
    forward_e<h>(v,ctx,z);
    CN_ALL(i)w[matoff(row,h,i)]=mont<p>(v[slot(perm,i,E)]);
}
__global__ void prep(const int16_t*in,u*w,const Tables*z,const Data*ctx){
    __shared__ u v[E];CN_FOUR(prep_impl,in,w,z,ctx,v);
}
template<int h>DEV void dense_impl(const Pair*__restrict__ sh,const u*__restrict__ w,Pair*__restrict__ dest){
    constexpr u p=mod<h>();
    int i=blockIdx.x*threads+threadIdx.x,r=blockIdx.y;
    Pair t{};u qa=0,qb=0;
    // Accumulate sixteen products per exact Montgomery reduction.
    for(int j=0;j<charts*c;j+=16){
        l a=0,b=0;
        #pragma unroll
        for(int k=0;k<16;k++){
            auto t=sh[matoff(j+k,h,i)];auto v=w[matoff((r*charts*c+j+k),h,i)];
            a+=l(t.a)*v;b+=l(t.b)*v;
        }
        qa=add<p>(qa,red<p>(a));qb=add<p>(qb,red<p>(b));
    }
    dest[off(r,h,i)]={qa,qb};
}
__global__ void block_dot(const Pair*sh,const u*w,Pair*y){CN_FOUR(dense_impl,sh,w,y);}
// Stream a signed short table. In place of a persistent 1 GiB per layer,
// transform coefficient tiles resident in one thread block, add the shifted
// ciphertext products, and write partial sums in giant index order.
template<int h,int tiles>DEV void short_impl(const int16_t*in,const Pair*sh,Pair*out,const Tables*z,const Data*ctx,u*v){
    constexpr u p=mod<h>();constexpr int parts=charts*c/tiles;
    int b=blockIdx.x,part=b%parts;int r=b/parts,k=z->wards[r];
    Pair f[E/threads]{};
    #pragma unroll 1
    for(int t=0;t<tiles;t++){
        int loc=part*tiles+t,j=(loc/c)*span+r*c+(loc%c);
        CN_ALL(i){int u0=in[j*E+i];v[eo(i)]=u0<0?p+u0:u0;}
        forward_e<h>(v,ctx,z);
        #pragma unroll
        for(int s=0;s<E/threads;s++){
            int i=threadIdx.x+s*threads;
            auto q=mont<p>(v[slot(k,i,E)]);
            f[s]=plus<p>(f[s],dot<p>(q,sh[matoff(loc,h,i)]));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int s=0;s<E/threads;s++)out[matoff(b,h,threadIdx.x+s*threads)]=f[s];
}
template<int tiles>__global__ void online(const int16_t*in,const Pair*sh,Pair*out,const Tables*z,const Data*ctx){
    __shared__ u v[E];
    #define CN_ON(i) case i:short_impl<i,tiles>(in,sh,out,z,ctx,v);break
    switch(blockIdx.z){CN_ON(0);CN_ON(1);CN_ON(2);CN_ON(3);}
    #undef CN_ON
}
template<int h>DEV void reduce_impl(const Pair*partial,Pair*output,int n){
    constexpr u p=mod<h>();int r=blockIdx.y,i=blockIdx.x*threads+threadIdx.x;
    Pair a{};
    for(int j=0;j<n;j++)a=plus<p>(a,partial[matoff(r*n+j,h,i)]);
    output[off(r,h,i)]=a;
}
__global__ void collapse(const Pair*partial,Pair*output,int n){CN_FOUR(reduce_impl,partial,output,n);}
struct Operator{
    Device<Tables>t;Device<Data>plan;
    Device<Pair>in,skip,out;
    Device<u>mask;
    Device<Pair>enter,early,late,exit;
    Device<Pair>p1,p2,p3,small,sh,start;
    Device<int16_t>short_w;
    Device<u>weights;
    Device<Pair>partial;
    explicit Operator():t(1),plan(9),in(5*N),skip(3*N),out(3*N),mask(5*N),
        enter(8*E*L),early(c*8*E),late(g*2*8*E),exit(8*N),
        p1(8*E*c*charts),p2(8*E*c*charts),p3(8*E*c*charts),small(8*E*charts),
        sh(4*E*c*charts),start(8*N),short_w(wt),weights(4*wt),partial(4*E*g*8){
        Tables*tab=new Tables;vector<Data>d(9);tab->make(d.data());t.upload(tab);plan.upload(d);delete tab;
        BZCHK(cudaMemset(start.p,0,start.count()));
    }
    size_t temps(){return t.count()+plan.count()+in.count()+skip.count()+out.count()+mask.count()+p1.count()+p2.count()+p3.count()+small.count()+sh.count()+start.count();}
    size_t keys(){return enter.count()+early.count()+late.count()+exit.count();}
    void keyfile(FILE*f){enter.file_in(f);ok(!fseek(f,enter.count(),SEEK_CUR),"enter skip");
        early.file_in(f);late.file_in(f);ok(!fseek(f,3*late.count(),SEEK_CUR),"late skip");exit.file_in(f);}
    void build(cudaStream_t st){prep<<<dim3(wt/E,1,4),threads,0,st>>>(short_w.p,weights.p,t.p,plan.p);}
    template<class Fetch>void exec(cudaStream_t st,int code,Fetch fetch,Marks*marks=nullptr){
        auto tag=[&](int k){if(marks)BZCHK(cudaEventRecord(marks->e[k],st));};
        auto up1=[&](int n,const Pair*a,Pair*b,bool four=false){grow<<<dim3(n,2,four?4:8),threads,0,st>>>(a,b,t.p,plan.p,four);};
        auto project=[&](int n,Pair*y){shrink<<<dim3(n,2,8),threads,0,st>>>(p1.p,p2.p,t.p,plan.p);
            reduce<<<dim3(E/threads,n),threads,0,st>>>(p2.p,y);};
        constexpr int groups=E/threads;
        for(int m=0;m<2;m++){
        fetch(m,in.p);
        first_ntt<<<dim3(D/128,2,5),128,0,st>>>(in.p,mask.p,p1.p,t.p);
        unroll_n<<<dim3(T,2,5),threads,0,st>>>(p1.p,p2.p,plan.p);
        extract<<<dim3(N/threads,1,4),threads,0,st>>>(p2.p,start.p);
        up1(L,start.p,p3.p+m*8*N);
        }
        tag(1);
        rotate<Entry><<<dim3(groups,charts,8),threads,0,st>>>(p3.p,enter.p,t.p,p1.p);
        project(charts,p3.p);
        up1(charts,p3.p,small.p);tag(2);
        rotate<Early><<<dim3(groups,charts*c,8),threads,0,st>>>(small.p,early.p,t.p,p1.p);
        project(charts*c,p3.p);
        up1(charts*c,p3.p,sh.p,true);tag(3);
        if(code==1)block_dot<<<dim3(groups,g,4),threads,0,st>>>(sh.p,weights.p,p1.p);
        else{
            const int terms=charts*c/code;
            if(code==16)online<16><<<dim3(g*terms,1,4),threads,0,st>>>(short_w.p,sh.p,partial.p,t.p,plan.p);
            else online<32><<<dim3(g*terms,1,4),threads,0,st>>>(short_w.p,sh.p,partial.p,t.p,plan.p);
            collapse<<<dim3(groups,g,4),threads,0,st>>>(partial.p,p1.p,terms);
        }
        tag(4);
        shrink<<<dim3(g,2,4),threads,0,st>>>(p1.p,p2.p,t.p,plan.p);
        up1(g,p2.p,p3.p);
        rotate<Late><<<dim3(groups,1,8),threads,0,st>>>(p3.p,late.p,t.p,p1.p);
        project(1,p3.p);tag(5);
        up1(1,p3.p,p2.p);
        rotate<Exit><<<dim3(groups,L,8),threads,0,st>>>(p2.p,exit.p,t.p,p1.p);
        project(L,p3.p);tag(6);
        pack_n<<<dim3(T,2,3),threads,0,st>>>(p3.p,p1.p,plan.p);
        add_n<<<dim3(D/128,2,3),128,0,st>>>(p1.p,skip.p,out.p,t.p);tag(7);
    }
};
}
