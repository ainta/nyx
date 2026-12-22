#include <memory>
#include <unordered_map>
#include "t1cn_op.cuh"
#include "energy.cuh"
// All application slots and key material in this program are public fixtures.
namespace cv {
using namespace ck32;
using std::string;
__global__ void assign_rows(const Pair*src,u*base,size_t stride){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    Pair t=src[i];base[i]=t.b;base[stride+i]=t.a;
}
__global__ void receive(const u*base,size_t stride,const u*map,Pair*dest){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,j=map[i];
    dest[i]={base[stride+j],base[j]};
}
struct Graph{
    cudaGraph_t g=nullptr;cudaGraphExec_t h=nullptr;
    void clear(){if(h)cudaGraphExecDestroy(h);if(g)cudaGraphDestroy(g);h=nullptr;g=nullptr;}
    template<class Body>void create(cudaStream_t st,Body f){
        clear();
        BZCHK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));f();
        BZCHK(cudaStreamEndCapture(st,&g));BZCHK(cudaGraphInstantiate(&h,g,0));
    }
    void run(cudaStream_t st){
        cudaStreamCaptureStatus status;
        cudaGraph_t parent=nullptr;
        const cudaGraphNode_t *frontier=nullptr;
        size_t count=0;
        BZCHK(cudaStreamGetCaptureInfo(st,&status,nullptr,&parent,&frontier,&count));
        if(status==cudaStreamCaptureStatusNone){
            BZCHK(cudaGraphLaunch(h,st));
            return;
        }
        ok(status==cudaStreamCaptureStatusActive && parent && g && parent!=g,"CV capture");
        cudaGraphNode_t child=nullptr;
        BZCHK(cudaGraphAddChildGraphNode(&child,parent,frontier,count,g));
        BZCHK(cudaStreamUpdateCaptureDependencies(st,&child,1,cudaStreamSetCaptureDependencies));
    }
    ~Graph(){clear();}
};
struct Pipeline {
    cn::Operator down;
    Grid gu,next;
    Energy energy;
    Device<Pair>out;
    Device<u>map,pressure;
    cudaStream_t worker;
    cudaEvent_t begin,finish;
    struct Reserve{
        Device<u>g,q,d,gm,qm,dm;
        Reserve(const Pipeline&v):g(v.gu.op.packW.n),q(v.next.op.packW.n),d(v.down.weights.n),
             gm(v.gu.mask.n),qm(v.next.mask.n),dm(v.down.mask.n){}
        void swap(Pipeline&v){
            std::swap(g.p,v.gu.op.packW.p);std::swap(q.p,v.next.op.packW.p);std::swap(d.p,v.down.weights.p);
            std::swap(gm.p,v.gu.mask.p);std::swap(qm.p,v.next.mask.p);std::swap(dm.p,v.down.mask.p);
        }
    };
    std::unique_ptr<Reserve>reserved[31];
    Graph first[32],second[32],front,baseline[32];
    int reuse=std::atoi(std::getenv("T1_CN"));
    bool seen[32]={};
    bool check=(reuse&4)!=0;
    Device<u> natural{3*N};
    Device<u> fmask{3*N};
    Device<u> ftable{next.op.packW.n};

    int nready=0;

    int layer=0;
    explicit Pipeline():gu(true),next(false),out(2*N),map(5*N),pressure(1<<26){
        BZCHK(cudaStreamCreateWithFlags(&worker,cudaStreamNonBlocking));
        BZCHK(cudaEventCreateWithFlags(&begin,cudaEventDisableTiming));BZCHK(cudaEventCreateWithFlags(&finish,cudaEventDisableTiming));
        auto f=file("tmp/cv/down.keys","rb");down.keyfile(f);ok(fgetc(f)==EOF,"down key");fclose(f);
        f=file("tmp/cj_cu7.keys","rb");gu.op.load(f);ok(fgetc(f)==EOF,"direct key");fclose(f);
        f=file("tmp/ck_c2.bank","rb");energy.load(f);ok(fgetc(f)==EOF,"energy");fclose(f);
        down.skip.share(gu.src);next.src.share(down.out);
        ok(gu.op.s.out()==7&&next.op.s.out()==2,"output geometry");
        next.op.into.share(gu.op.into);next.op.baby.share(gu.op.baby);
        next.op.late.share(gu.op.late);next.op.back.share(gu.op.back);
    }
    ~Pipeline(){cudaEventDestroy(begin);cudaEventDestroy(finish);cudaStreamDestroy(worker);}
    size_t work(){return down.temps()+down.short_w.count()+down.partial.count()+gu.bytes()+next.bytes()
        +energy.workspace()+map.count()+out.count()-gu.src.count()-next.src.count();}
    void init_map(const u*freq){
        // Probe X, never a user value. The 5-fold angular shift performs the required +1 slot rotation.
        // sigma_5(B) has its own section key. No materialized automorphism or extra switch.
        vector<u>perm(5*N);
        cn::run<5>([&](auto t){
            constexpr int h=t.value;constexpr u p=cn::mod<(h==4?8:h)>();
            constexpr u r=power(cn::generator<p>(),(p-1)/(2*N),p);
            std::unordered_map<u,u>location;
            for(int j=0;j<N;j++)location.emplace(freq[N*h+j]%p,N*h+j);
            ok(location.size()==N,"non-unique probe");
            l w=power(r,5,p),step=power(r,10,p);
            for(int j=0;j<N;j++){
                auto k=location.find(u(w));ok(k!=location.end(),"missing root");perm[h*N+j]=k->second;
                w=w*step%p;
            }
        });
        map.upload(perm);
        vector<u>id(3*N);
        cn::run<3>([&](auto t){
            constexpr int h=t.value;constexpr u p=cn::mod<h>();
            constexpr u r=power(cn::generator<p>(),(p-1)/(2*N),p);
            std::unordered_map<u,u>where;
            for(int i=0;i<N;i++)where[freq[N*h+i]%p]=N*h+i;
            l w=r,step=power(r,2,p);
            for(int i=0;i<N;i++){id[N*h+i]=where.at(u(w));w=w*step%p;}
        });
        natural.upload(id);
    }
    void joined(cudaStream_t st,Grid&grid){
        BZCHK(cudaEventRecord(begin,st));BZCHK(cudaStreamWaitEvent(worker,begin,0));
        grid.launch(st);energy.run(grid,worker);
        BZCHK(cudaEventRecord(finish,worker));BZCHK(cudaStreamWaitEvent(st,finish,0));
        append<<<N/threads,threads,0,st>>>(grid.dst.p,energy.output.p,out.p);
    }
    void configure(cudaStream_t st,int idx){
        ok(idx>=0&&idx<32,"index");
        layer=idx;
        if(idx<nready)return;
        ok(idx==nready,"load layers in order");
        if(idx){
            reserved[idx-1]=std::make_unique<Reserve>(*this);
            reserved[idx-1]->swap(*this);
        }
        nready++;

        string id=std::to_string(idx);
        auto build=[&](Grid&g,string fname){
            auto f=file(fname.c_str(),"rb");Device<int>w(g.op.s.wsize());
            w.file_in(f);ok(fgetc(f)==EOF,"shape");fclose(f);g.op.build(w.p,st);
        };
        build(gu,"tmp/ee/g"+id+(idx==1?"g.i32":".i32"));build(next,"tmp/ee/q"+id+".i32");
        auto f=file(("tmp/ee/d"+id+".i32").c_str(),"rb");
        {
            vector<int>w(cn::wt);read_exact(f,w.data(),w.size());ok(fgetc(f)==EOF,"D weight shape");fclose(f);
            vector<int16_t>x(cn::wt);
            for(size_t i=0;i<w.size();i++){x[i]=w[i];ok(x[i]==w[i],"overflow");}
            down.short_w.upload(x);down.build(st);
        }
        i64 p[4];
        f=file(("tmp/ee/m"+id+".map").c_str(),"rb");read_exact(f,p,4);
        gu.mask.file_in(f);down.mask.file_in(f);next.mask.file_in(f);
        ok(fgetc(f)==EOF,"mask shape");fclose(f);
        energy.gain=p[0];energy.bias=p[1];BZCHK(cudaStreamSynchronize(st));
        first[idx].create(st,[&](){joined(st,gu);});
        energy.gain=p[2];energy.bias=p[3];BZCHK(cudaStreamSynchronize(st));
        ok((reuse&3)!=0 && reuse<8,"CN mode");
        if(check)baseline[idx].create(st,[&](){down.exec(st,1);});
        second[idx].create(st,[&](){down.exec(st,1,nullptr,reuse);
            if(idx==31)next.launch(st);else joined(st,next);
        });
        if(idx==31){
            std::swap(fmask.p,next.mask.p);std::swap(ftable.p,next.op.packW.p);
            build(next,"tmp/ee/qfront.i32");
            f=file("tmp/ee/qfront.map","rb");next.mask.file_in(f);fclose(f);
            BZCHK(cudaStreamSynchronize(st));
            front.create(st,[&](){next.launch(st);});
            std::swap(fmask.p,next.mask.p);std::swap(ftable.p,next.op.packW.p);
        }
    }
};
template<class Body>int checked(Body body){
    try{body();BZCHK(cudaGetLastError());return 0;}
    catch(const std::exception&e){fprintf(stderr,"CV: %s\n",e.what());return 1;}
}
extern "C" int cv_start(Pipeline**dest,uint64_t*size,const u*freq){
    return checked([&](){
        Pipeline*p=new Pipeline;*dest=p;p->init_map(freq);
        size[0]=p->down.keys()+p->gu.op.keysize()+p->energy.keys();
        size[1]=p->work();
        size[2]=p->down.weights.count()+p->gu.op.packW.count()+p->next.op.packW.count();
        size_t f=0,c=0;BZCHK(cudaMemGetInfo(&f,&c));size[3]=f;size[4]=c;
    });
}
extern "C" void cv_destroy(Pipeline*p){delete p;}
extern "C" int cv_layer(Pipeline*p,cudaStream_t st,int i){return checked([&](){p->configure(st,i);});}
extern "C" void* ed_skip(Pipeline*p){return p->down.out.p;}
extern "C" int ee_handoff(Pipeline*p,cudaStream_t st,const void*src){return checked([&](){
    BZCHK(cudaMemcpyAsync(p->gu.src.p,src,p->gu.src.count(),cudaMemcpyDeviceToDevice,st));});}
extern "C" int ee_info(size_t*metrics){return checked([&](){BZCHK(cudaMemGetInfo(metrics,metrics+1));});}
extern "C" int cv_pollute(Pipeline*p,cudaStream_t st){return checked([&](){
    pollution<<<p->pressure.n/threads,threads,0,st>>>(p->pressure.p);});}
extern "C" int cv_run(Pipeline*p,cudaStream_t st,const void*h,uint64_t stride,void*dest){
    return checked([&](){
        ok(stride>=5*N,"row stride");
        if(!h)p->first[p->layer].run(st);
        else {
            receive<<<5*N/threads,threads,0,st>>>((const u*)h,stride,p->map.p,p->down.in.p);
            const int i=p->layer;
            const bool probe=p->check&&!p->seen[i];
            const size_t bytes=p->down.out.count();
            if(probe){
                cudaStreamCaptureStatus state;
                BZCHK(cudaStreamIsCapturing(st,&state));
                ok(state==cudaStreamCaptureStatusNone && bytes==3*N*sizeof(Pair),"cn verify eager");
                p->baseline[i].run(st);
                BZCHK(cudaMemcpyAsync(p->pressure.p,p->down.out.p,bytes,cudaMemcpyDeviceToDevice,st));
            }
            p->second[i].run(st);
            if(probe){
                BZCHK(cudaStreamSynchronize(st));
                vector<u> old(bytes/4),now(bytes/4);
                BZCHK(cudaMemcpy(old.data(),p->pressure.p,bytes,cudaMemcpyDeviceToHost));
                BZCHK(cudaMemcpy(now.data(),p->down.out.p,bytes,cudaMemcpyDeviceToHost));
                ok(old==now,"cn down projection mismatch");
                p->seen[i]=true;
                fprintf(stderr,"cn verify layer %d mode %d words %zu\n",i,p->reuse,bytes/4);
            }
        }
        assign_rows<<<2*N/threads,threads,0,st>>>(h&&p->layer==31?p->next.dst.p:p->out.p,(u*)dest,stride);
    });
}
}
namespace cv {
extern "C" int front_run(Pipeline*p,cudaStream_t st,const u*raw,const u*normed,uint64_t stride,u*dest){
    return checked([&](){
        receive<<<3*N/threads,threads,0,st>>>(raw,stride,p->natural.p,p->gu.src.p);
        receive<<<3*N/threads,threads,0,st>>>(normed,stride,p->natural.p,p->down.out.p);
        p->front.run(st);
        assign_rows<<<2*N/threads,threads,0,st>>>(p->next.dst.p,dest,stride);
    });
}
extern "C" void* front_skip(Pipeline*p){return p->gu.src.p;}
}
