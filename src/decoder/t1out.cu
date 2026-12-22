#include <memory>
#include <unordered_map>
#include <string>
#include "operator.cuh"
namespace dw {
using namespace cn;
__global__ void receive(const u*base,size_t stride,const u*map,Pair*dest){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,j=map[i];
    dest[i]={base[stride+j],base[j]};
}
struct Pipeline {
    Operator op;
    Device<u>map;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t job=nullptr;
    int layer=-1,mode=0;
    int verify_mode=std::atoi(std::getenv("T1_OUT"));
    bool seen[32]={};
    struct Reserve{
        Device<int16_t>bank;Device<u>matrix;
        Device<u>mask;
        Reserve(const Operator&v):bank(v.short_w.n),matrix(v.weights.n),mask(v.mask.n){}
        void swap(Operator&v){std::swap(bank.p,v.short_w.p);std::swap(matrix.p,v.weights.p);std::swap(mask.p,v.mask.p);}
    };
    std::unique_ptr<Reserve>reserved[32];int nready=0;
    void select(int j){
        if(layer==j+1)return;
        if(layer>0)reserved[layer-1]->swap(op);
        reserved[j]->swap(op);layer=j+1;
    }

    Pipeline():map(5*N){
        auto f=file("tmp/cv/down.keys","rb");op.keyfile(f);ok(fgetc(f)==EOF,"down keys");fclose(f);
    }
    void init(const u*freq){
        vector<u>perm(5*N);
        run<5>([&](auto t){
            constexpr int h=t.value;constexpr u p=mod<(h==4?8:h)>();
            constexpr u r=power(generator<p>(),(p-1)/(2*N),p);
            std::unordered_map<u,u> index;
            for(int j=0;j<N;j++)index.emplace(freq[N*h+j]%p,N*h+j);
            ok(index.size()==N,"probe");
            l w=power(r,5,p),step=power(r,10,p);
            for(int j=0;j<N;j++){
                auto k=index.find(u(w));ok(k!=index.end(),"root");perm[h*N+j]=k->second;
                w=w*step%p;
            }
        });
        map.upload(perm);
    }
    void clear(){
        if(job)BZCHK(cudaGraphExecDestroy(job));
        if(graph)BZCHK(cudaGraphDestroy(graph));
        job=nullptr;graph=nullptr;
    }
    void load(int site,int index,int amp,int code,cudaStream_t st){
        clear();
        ok(site==index+1&&index>=0&&index<32&&code==32,"index");
        if(index<nready){select(index);return;}
        ok(index==nready,"order");
        reserved[index]=std::make_unique<Reserve>(op);
        select(index);nready++;mode=code;

        ok((mode==1||mode==16||mode==32)&&amp>=1&&amp<=64,"configuration");
        auto name="tmp/ee/o"+std::to_string(site%32)+".i16";
        auto f=file(name.c_str(),"rb");op.short_w.file_in(f);ok(fgetc(f)==EOF,"weight file");fclose(f);
        vector<u>scalar(5*N);
        run<5>([&](auto t){
            constexpr int h=t.value;constexpr u p=mod<(h==4?8:h)>();
            for(int j=0;j<N;j++)scalar[h*N+j]=mont<p>(amp);
        });
        op.mask.upload(scalar);
        ok(verify_mode==1||verify_mode==2,"mode");op.build(st);mode=1;
        BZCHK(cudaStreamSynchronize(st));
    }
    void apply(cudaStream_t st,const void*x,const void*y,size_t stride,bool capture){
        auto body=[&](){
            op.exec(st,mode,[&](int m,Pair*dst){
                receive<<<5*N/threads,threads,0,st>>>((const u*)(m?y:x),stride,map.p,dst);
            });
        };
        if(verify_mode==2&&!seen[layer-1]){
            cudaStreamCaptureStatus status;
            BZCHK(cudaStreamIsCapturing(st,&status));
            ok(status==cudaStreamCaptureStatusNone && !capture && mode==1,"unexpected capture");
            seen[layer-1]=true;
            mode=32;body();
            BZCHK(cudaStreamSynchronize(st));
            vector<Pair> before(op.out.n),after(op.out.n);
            op.out.download(before);
            mode=1;body();
            BZCHK(cudaStreamSynchronize(st));
            op.out.download(after);
            size_t bad=0;
            for(size_t j=0;j<before.size();++j)
                bad+=size_t(before[j].a!=after[j].a)+size_t(before[j].b!=after[j].b);
            fprintf(stderr,"output verified layer %d words %zu different %zu\n",layer-1,2*before.size(),bad);
            ok(!bad,"prepared output differs");
            return;
        }
        if(!capture){body();return;}
        if(!job){
            BZCHK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            body();
            BZCHK(cudaStreamEndCapture(st,&graph));
            BZCHK(cudaGraphInstantiate(&job,graph,0));
        }
        BZCHK(cudaGraphLaunch(job,st));
    }
    ~Pipeline(){clear();}
};
#define DW_END return 0;}catch(const std::exception& ex){fprintf(stderr,"DW: %s\n",ex.what());return -1;}
extern "C" int dw_begin(void**handle,const u*freq,size_t*metrics){try{
    auto p=new Pipeline;*handle=p;p->init(freq);auto& d=p->op;
    metrics[0]=d.keys();metrics[1]=d.temps()+d.partial.count()+p->map.count();
    metrics[2]=d.short_w.count();metrics[3]=d.weights.count();
    DW_END
}
extern "C" int dw_load(Pipeline*p,int site,int index,int amp,int mode,cudaStream_t s){try{
    p->load(site,index,amp,mode,s);DW_END
}
extern "C" int ed_pass(Pipeline*p,cudaStream_t st,const void*source){try{
    BZCHK(cudaMemcpyAsync(p->op.skip.p,source,p->op.skip.count(),cudaMemcpyDeviceToDevice,st));
    DW_END
}
extern "C" int dw_apply(Pipeline*p,cudaStream_t st,const void*x,const void*y,size_t stride,int graph){try{
    p->apply(st,x,y,stride,graph!=0);
    BZCHK(cudaGetLastError());DW_END
}
extern "C" void* ee_result(Pipeline*p){return p->op.out.p;}
extern "C" int dw_check(Pipeline*p,Pair*dest,size_t n,cudaStream_t st){try{
    ok(n==p->op.out.count(),"check size");BZCHK(cudaStreamSynchronize(st));
    BZCHK(cudaMemcpy(dest,p->op.out.p,n,cudaMemcpyDeviceToHost));
    DW_END
}
extern "C" int dw_end(Pipeline*p){try{delete p;DW_END}
}
