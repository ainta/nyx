// Public shape metadata for a single diagnostic. Store scalar sizes, never data or addresses.
// Included by activity_rich.cpp only. The clock runs independently in activity.cpp.
#include "args.cuh"
#include <cstring>
#include <array>
#include <unordered_map>
namespace hwscope {
using Arr=std::array<int32_t,16>;
struct Meta {
    uint32_t correlation, domain, ids[4];
    Arr dims;
};
static_assert(sizeof(Meta)==88);
static std::mutex mu;
static std::vector<Meta> dispatch;
static std::vector<uint32_t> corr;
static std::unordered_map<std::string,uint32_t> names;
static thread_local std::vector<uint32_t> stack[4];
static thread_local Arr last{};
static CUpti_SubscriberHandle subscriber{};
extern "C" void hw_scope(uint32_t kind,const unsigned char* buf,size_t size) {
    if(kind>3)std::abort();
    auto& st=stack[kind];
    if(!buf) { if(st.empty())std::abort(); st.pop_back(); return; }
    std::string key(reinterpret_cast<const char*>(buf),size);
    std::lock_guard<std::mutex> l(mu);
    auto id=names.try_emplace(key,names.size()+1).first->second;
    st.push_back(id);
}
template<class T> static T take(void* p){T a; std::memcpy(&a,p,sizeof(a));return a;}
static Arr args(const char *name,void** p) {
    if(!p || !name || !p[0]) return {};
    auto is=[&](const char* s){return std::strstr(name,s)!=nullptr;};
    if(is("BconvArgs") && is("NttArgs")){
        auto a=take<BconvArgs>(p[0]);
        return {18,a.njobs,a.max_tgt,a.kind};
    }
    if(is("NttArgs")) {
        auto a=take<NttArgs>(p[0]);
        Arr v={1,a.nrows,a.chunk,a.epi,a.snum,a.xnum,a.lazy,a.soff!=nullptr,a.es!=nullptr};
        if(is("RescaleArgs")&&p[1]){auto b=take<RescaleArgs>(p[1]);v[9]=b.ndrop;v[10]=b.nrows;v[11]=b.K;}
        return v;
    }
    if(is("HwMany")) {
        // Only the by-value scalar fields following the 24 pointers and 8
        // permutation constants. The NttArgs variant was handled above.
        auto h=take<std::array<int32_t,4>>(static_cast<unsigned char*>(p[0])+224);
        return {19,h[0],h[1],h[2],h[3]};
    }
    if(is("coeffrows") && is("team") && is("Group")) {
        auto a=take<CoeffArgs>(p[0]);
        return {4,a.n,a.L,a.accumulate,a.pad,4};
    }
    if(is("KsKeyArgs")||is("KsRegenArgs")||is("KsArgs")) {
        auto a=take<KsArgs>(p[0]);
        Arr v={2,a.K,a.R,a.ndig,a.c0_mode,a.nq,a.nrows};
        if(is("KsKeyArgs")){auto b=take<KsKeyArgs>(p[0]);v[7]=b.key.bits;v[8]=b.key.nregen;}
        if(is("KsRegenArgs")){auto b=take<KsRegenArgs>(p[0]);v[7]=b.key.bits;v[8]=a.ndig;v[9]=b.use_epi;v[10]=b.pad;
            v[11]=b.add!=nullptr;v[12]=b.epi.alpha!=nullptr;v[13]=b.epi.dbl;v[14]=b.epi.k!=nullptr;
            if(b.pad==731 || b.pad==732 || b.pad==733 || (b.pad>=741 && b.pad<=751))v[8]=0;}
        return v;
    }
    if(is("CtsRegenArgs")||is("CtsArgs")) {
        auto a=take<CtsArgs>(p[0]);
        Arr v={3,a.K,a.B,a.G,a.npts,a.ndig,a.nq,a.nlive,a.ptw,a.pt_prow,a.ngrp,a.nrows,a.pair_cts,a.x0!=nullptr};
        if(is("CtsRegenArgs")){auto b=take<CtsRegenArgs>(p[0]);v[14]=b.key.bits;v[15]=b.key.nregen;}
        return v;
    }
    if(is("CoeffArgs")) {auto a=take<CoeffArgs>(p[0]);return {4,a.n,a.L,a.accumulate,a.pad};}
    if(is("TensorArgs")) {auto a=take<TensorArgs>(p[0]);return {5,a.npairs,a.acc,a.n,a.K,a.dbl,a.acc_d2,a.coef!=nullptr,a.a0.base==a.b0.base};}
    if(is("EwArgs")) {auto a=take<EwArgs>(p[0]);return {6,a.rs.nq,a.rs.np,a.K,a.nparts,a.zero_p};}
    if(is("WsumArgs")) {auto a=take<WsumArgs>(p[0]);return {7,a.nsrc,a.n,a.K};}
    if(is("WsumMultiArgs")) {auto a=take<WsumMultiArgs>(p[0]);return {8,a.nout,a.nsrc,a.n[0],a.n[1],a.n[2],a.K,a.nmax};}
    if(is("RescaleArgs")) {auto a=take<RescaleArgs>(p[0]);return {9,a.top,a.nrows,a.K,a.ndrop};}
    if(is("ModRaiseArgs")) {auto a=take<ModRaiseArgs>(p[0]);return {10,a.K,a.d,a.r0,a.r1,a.nparts};}
    if(is("MulTableArgs")) {auto a=take<MulTableArgs>(p[0]);return {11,a.n,a.K};}
    if(is("SmallIntArgs")) {auto a=take<SmallIntArgs>(p[0]);return {12,a.K,a.nparts};}
    if(is("MdEpiToArgs")||is("MdEpiArgs")) {auto a=take<MdEpiArgs>(p[0]);return {13,a.n,a.K};}
    if(is("MulAddArgs")) {auto a=take<MulAddArgs>(p[0]);return {14,a.m.n,a.m.K};}
    if(is("AddConstArgs")) {auto a=take<AddConstArgs>(p[0]);return {15,a.n,a.K};}
    if(is("PtDotArgs")) {auto a=take<PtDotArgs>(p[0]);return {16,a.rs.nq,a.rs.np,a.K,a.npts,a.bstep,a.gstep,a.ptw};}
    if(is("MulAddNArgs")) {auto a=take<MulAddNArgs>(p[0]);return {17,a.n,a.K,a.nterm,a.y.base!=nullptr};}
    return {};
}
void CUPTIAPI cb(void*,CUpti_CallbackDomain domain,CUpti_CallbackId id,const CUpti_CallbackData* d) {
    if(d->callbackSite!=CUPTI_API_ENTER)return;
    Meta m{};
    m.correlation=d->correlationId;m.domain=uint32_t(domain);
    for(int i=0;i<4;i++)if(!stack[i].empty())m.ids[i]=stack[i].back();
    if(domain==CUPTI_CB_DOMAIN_RUNTIME_API) {
        void** p=nullptr;
        if(id==CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000 || id==CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000)
            p=((const cudaLaunchKernel_v7000_params*)d->functionParams)->args;
        else if(id==CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060 || id==CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060)
            p=((const cudaLaunchKernelExC_v11060_params*)d->functionParams)->args;
        m.dims=last=args(d->symbolName,p);
    } else m.dims=last;
    std::lock_guard<std::mutex> l(mu);
    dispatch.push_back(m);
}
int begin() {
    dispatch.reserve(750000);corr.reserve(350000);
    auto rc=cuptiSubscribe(&subscriber,(CUpti_CallbackFunc)cb,nullptr);
    if(rc!=CUPTI_SUCCESS)return rc;
    for(auto id:{CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
                 CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060}){
        rc=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,id);
        if(rc!=CUPTI_SUCCESS)return rc;
    }
    for(auto id:{CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                 CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz}){
        rc=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id);
        if(rc!=CUPTI_SUCCESS)return rc;
    }
    return 0;
}
int end(const char* file) {
    auto rc=cuptiUnsubscribe(subscriber);
    if(rc!=CUPTI_SUCCESS)return rc;
    std::string f(file);
    std::ofstream c(f+".corr",std::ios::binary),m(f+".meta",std::ios::binary),n(f+".ids");
    c.write((const char*)corr.data(),corr.size()*sizeof(uint32_t));
    m.write((const char*)dispatch.data(),dispatch.size()*sizeof(Meta));
    for(const auto& kv:names)n<<kv.second<<" "<<kv.first<<"\n";
    return c.good()&&m.good()&&n.good()?0:-2;
}
}
