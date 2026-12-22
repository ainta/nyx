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
            auto f=src[off(k,h,i)];
            t=plus<p>(t,dot<p>(f.a,key[off(r*L+k,h,i)]));
            if constexpr(h<4)if(k==r*L/charts)t=plus_b<p>(t,mul<p>(f.b,montT<p>()));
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
    constexpr u p=mod<h>();int j=blockIdx.x,k=j%H0,r=j/H0;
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
        int loc=part*tiles+t,j=(loc/c)*H0+r*c+(loc%c);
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
// In namespace cn. Q rows received in the transform domain are already
// in the required order. For a projected row let r be the centered
// representative of its four auxiliary residues. Compute
// F((x-r)/T) = F(x)/T + F(-r/T), with all operations modulo q_h.
// This saves the four inverse Q transforms for each of two parts.
__global__ void aux_inverse(const Pair* x,Pair* y,const Tables* t,const Data* c0){
    __shared__ u v[E];
    switch(blockIdx.z){
        case 0:shrink_impl<4>(x,y,t,c0,v);break;
        case 1:shrink_impl<5>(x,y,t,c0,v);break;
        case 2:shrink_impl<6>(x,y,t,c0,v);break;
        case 3:shrink_impl<7>(x,y,t,c0,v);break;
    }
}
__global__ void aux_correction(const Pair*x,Pair*y){
    const int i=blockIdx.x*threads+threadIdx.x;
    const int r=blockIdx.y;
    const auto m=x+off(r,0,i);
    const auto a0=digits<t0,t1,t2,t3>(m[4*E].a,m[5*E].a,m[6*E].a,m[7*E].a);
    const auto b0=digits<t0,t1,t2,t3>(m[4*E].b,m[5*E].b,m[6*E].b,m[7*E].b);
    #define T1CN_STORE(h) y[off(r,h,i)]={drop4<mod<h>()>(0,a0),drop4<mod<h>()>(0,b0)}
    T1CN_STORE(0);T1CN_STORE(1);T1CN_STORE(2);T1CN_STORE(3);
    #undef T1CN_STORE
}
template<int h>DEV void with_q(const Pair*x,const Pair*correction,Pair*y,const Tables*z,const Data*ctx,u*v){
    constexpr u p=mod<h>();
    constexpr u factor=mf<p>(power((l(t0)*t1%p)*(l(t2)*t3%p)%p,p-2,p));
    const int r=blockIdx.x,b=blockIdx.y;
    CN_ALL(i){auto w=correction[off(r,h,i)];v[eo(i)]=b?w.b:w.a;}
    forward_e<h>(v,ctx,z);
    CN_ALL(i){
        auto f=x[off(r,h,i)];auto &w=y[matoff(r,h,i)];
        (b?w.b:w.a)=add<p>(mul<p>(b?f.b:f.a,factor),v[i]);
    }
}
__global__ void compact_correct(const Pair*x,const Pair*corr,Pair*y,const Tables*t,const Data*c0){
    __shared__ u v[E];CN_FOUR(with_q,x,corr,y,t,c0,v);
}
// After the weight dot the four Q rows are forwarded verbatim. Only
// the first part needs coefficient representatives to compute the T rows.
template<int h>DEV void keep_q(const Pair*x,Pair*coeff,Pair*y,const Tables*z,const Data*ctx,u*v){
    constexpr u p=mod<h>();constexpr u inv=mf<p>(power(E,p-2,p));
    const int r=blockIdx.x;
    CN_ALL(i){
        int k=off(r,h,i);
        auto a=x[k];v[i]=a.a;y[k]=a;
    }
    inverse_e<h>(v,ctx,z);
    CN_ALL(i){coeff[off(r,h,i)].a=mul<p>(v[eo(i)],inv);}
}
__global__ void keep_inverse(const Pair*x,Pair*coeff,Pair*y,const Tables*t,const Data*c0){
    __shared__ u v[E];CN_FOUR(keep_q,x,coeff,y,t,c0,v);
}
__global__ void aux_forward(const Pair*x,Pair*y,const Tables*t,const Data*c0){
    __shared__ u v[E];
    switch(blockIdx.z){
        case 0:grow_impl<4>(x,y,t,c0,v,false);break;
        case 1:grow_impl<5>(x,y,t,c0,v,false);break;
        case 2:grow_impl<6>(x,y,t,c0,v,false);break;
        case 3:grow_impl<7>(x,y,t,c0,v,false);break;
    }
}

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
        enter(8*E*L*charts),early(c*8*E),late(g*2*8*E),exit(8*N),
        p1(8*E*c*charts),p2(8*E*c*charts),p3(8*E*c*charts),small(8*E*charts),
        sh(4*E*c*charts),start(8*N),short_w(wt),weights(4*wt),partial(4*E*g*8){
        Tables*tab=new Tables;vector<Data>d(9);tab->make(d.data());t.upload(tab);plan.upload(d);delete tab;
        BZCHK(cudaMemset(start.p,0,start.count()));
    }
    size_t temps(){return t.count()+plan.count()+in.count()+skip.count()+out.count()+mask.count()+p1.count()+p2.count()+p3.count()+small.count()+sh.count()+start.count();}
    size_t keys(){return enter.count()+early.count()+late.count()+exit.count();}
    void keyfile(FILE*f){enter.file_in(f);early.file_in(f);late.file_in(f);exit.file_in(f);}
    void build(cudaStream_t st){prep<<<dim3(wt/E,1,4),threads,0,st>>>(short_w.p,weights.p,t.p,plan.p);}
    void exec(cudaStream_t st,int code,Marks*marks=nullptr,int reuse=0){
        auto tag=[&](int k){if(marks)BZCHK(cudaEventRecord(marks->e[k],st));};
        auto up1=[&](int n,const Pair*a,Pair*b,bool four=false){grow<<<dim3(n,2,four?4:8),threads,0,st>>>(a,b,t.p,plan.p,four);};
        auto project=[&](int n,Pair*y){shrink<<<dim3(n,2,8),threads,0,st>>>(p1.p,p2.p,t.p,plan.p);
            reduce<<<dim3(E/threads,n),threads,0,st>>>(p2.p,y);};
        constexpr int groups=E/threads;
        first_ntt<<<dim3(D/128,2,5),128,0,st>>>(in.p,mask.p,p1.p,t.p);
        unroll_n<<<dim3(T,2,5),threads,0,st>>>(p1.p,p2.p,plan.p);
        extract<<<dim3(N/threads,1,4),threads,0,st>>>(p2.p,start.p);tag(1);
        up1(L,start.p,p3.p);
        rotate<Entry><<<dim3(groups,charts,8),threads,0,st>>>(p3.p,enter.p,t.p,p1.p);
        project(charts,p3.p);
        up1(charts,p3.p,small.p);tag(2);
        rotate<Early><<<dim3(groups,charts*c,8),threads,0,st>>>(small.p,early.p,t.p,p1.p);
        if(reuse&1){
            aux_inverse<<<dim3(charts*c,2,4),threads,0,st>>>(p1.p,p2.p,t.p,plan.p);
            aux_correction<<<dim3(groups,charts*c),threads,0,st>>>(p2.p,p3.p);
            compact_correct<<<dim3(charts*c,2,4),threads,0,st>>>(p1.p,p3.p,sh.p,t.p,plan.p);
        }else{
            project(charts*c,p3.p);
            up1(charts*c,p3.p,sh.p,true);
        }
        tag(3);
        if(code==1)block_dot<<<dim3(groups,g,4),threads,0,st>>>(sh.p,weights.p,p1.p);
        else{
            const int terms=charts*c/code;
            if(code==16)online<16><<<dim3(g*terms,1,4),threads,0,st>>>(short_w.p,sh.p,partial.p,t.p,plan.p);
            else online<32><<<dim3(g*terms,1,4),threads,0,st>>>(short_w.p,sh.p,partial.p,t.p,plan.p);
            collapse<<<dim3(groups,g,4),threads,0,st>>>(partial.p,p1.p,terms);
        }
        tag(4);
        if(reuse&2){
            keep_inverse<<<dim3(g,1,4),threads,0,st>>>(p1.p,p2.p,p3.p,t.p,plan.p);
            aux_forward<<<dim3(g,1,4),threads,0,st>>>(p2.p,p3.p,t.p,plan.p);
        }else{
        shrink<<<dim3(g,2,4),threads,0,st>>>(p1.p,p2.p,t.p,plan.p);
        up1(g,p2.p,p3.p);
        }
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
