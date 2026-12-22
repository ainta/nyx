// Optional diagnostic. Collect concurrent-kernel and transfer spans without serializing the CUDA streams.
// The Python aggregation script measures overlap explicitly and checks for dropped records.
#include <cupti.h>
#include <cuda.h>
#include <cxxabi.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "scope.hpp"
namespace {
struct Span {
    uint64_t start, end, bytes;
    uint32_t id, stream, type, detail;
};
static_assert(sizeof(Span)==40);
std::vector<Span> records;
struct Launch { uint32_t gx,gy,gz,threads,registers,smem; };
std::vector<Launch> launches;
std::map<std::string,uint32_t> intern;
std::mutex guard;
size_t dropped=0,invalid=0;
constexpr size_t capacity=8u<<20;
uint32_t key(const char* s) {
    const auto i=intern.try_emplace(s?s:"?",static_cast<uint32_t>(intern.size()));
    return i.first->second;
}
void CUPTIAPI request(uint8_t** buf,size_t* size,size_t* n) {
    *size=capacity; *n=0; *buf=static_cast<uint8_t*>(std::aligned_alloc(64,capacity));
    if (!*buf) std::abort();
}
void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t,size_t valid) {
    std::lock_guard<std::mutex> lk(guard);
    CUpti_Activity* rec=nullptr;
    CUptiResult status;
    while((status=cuptiActivityGetNextRecord(buf,valid,&rec))==CUPTI_SUCCESS) {
        uint32_t corr=0;
        Span span{};
        Launch cfg{};
        if(rec->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind==CUPTI_ACTIVITY_KIND_KERNEL) {
            auto r=reinterpret_cast<CUpti_ActivityKernel9*>(rec);
            corr=r->correlationId;
            span={r->start,r->end,0,key(r->name),r->streamId,0,0};
            cfg={uint32_t(r->gridX),uint32_t(r->gridY),uint32_t(r->gridZ),
                 uint32_t(r->blockX*r->blockY*r->blockZ),uint32_t(r->registersPerThread),
                 uint32_t(r->staticSharedMemory+r->dynamicSharedMemory)};
        } else if(rec->kind==CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto r=reinterpret_cast<CUpti_ActivityMemcpy6*>(rec);
            corr=r->correlationId;
            span={r->start,r->end,r->bytes,key("copy"),r->streamId,1,r->copyKind};
        } else if(rec->kind==CUPTI_ACTIVITY_KIND_MEMSET) {
            auto r=reinterpret_cast<CUpti_ActivityMemset4*>(rec);
            corr=r->correlationId;
            span={r->start,r->end,r->bytes,key("memset"),r->streamId,2,0};
        } else continue;
        if(span.start==0 || span.end<span.start) ++invalid;
        else { hwscope::corr.push_back(corr); records.push_back(span); launches.push_back(cfg); }
    }
    if(status!=CUPTI_ERROR_MAX_LIMIT_REACHED && valid>0) ++invalid;
    size_t n=0;
    if(cuptiActivityGetNumDroppedRecords(ctx,stream,&n)==CUPTI_SUCCESS) dropped+=n;
    else ++invalid;
    std::free(buf);
}
constexpr CUpti_ActivityKind enabled[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                       CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET};
}
extern "C" uint64_t track_now() {
    uint64_t v=0;
    return cuptiGetTimestamp(&v)==CUPTI_SUCCESS?v:0;
}
extern "C" int track_begin() {
    if(int e=hwscope::begin())return e;
    records.reserve(400000);
    launches.reserve(400000);
    CUptiResult rc=cuptiActivityRegisterCallbacks(request,complete);
    if(rc!=CUPTI_SUCCESS) return rc;
    for(auto k:enabled) {
        rc=cuptiActivityEnable(k);
        if(rc!=CUPTI_SUCCESS) return rc;
    }
    return 0;
}
extern "C" int track_end(const char* file) {
    CUptiResult rc=cuptiActivityFlushAll(0);
    if(rc!=CUPTI_SUCCESS) return rc;
    for(auto k:enabled) {
        rc=cuptiActivityDisable(k);
        if(rc!=CUPTI_SUCCESS) return rc;
    }
    std::lock_guard<std::mutex> lk(guard);
    if(int e=hwscope::end(file))return e;
    std::ofstream out(file,std::ios::out|std::ios::binary);
    out.write(reinterpret_cast<const char*>(records.data()),sizeof(Span)*records.size());
    std::ofstream geom(std::string(file)+".launch",std::ios::out|std::ios::binary);
    geom.write(reinterpret_cast<const char*>(launches.data()),sizeof(Launch)*launches.size());
    std::ofstream names(std::string(file)+".txt");
    names<<dropped<<" "<<invalid<<" "<<records.size()<<"\n";
    for(const auto& i:intern) {
        int status=-1;
        char* demangled=abi::__cxa_demangle(i.first.c_str(),nullptr,nullptr,&status);
        names<<i.second<<" "<<((status==0 && demangled)?demangled:i.first.c_str())<<"\n";
        if(demangled) std::free(demangled);
    }
    return geom.good() && out.good() && names.good()?0:-1;
}
