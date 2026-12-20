// Standalone Linux CPU/CUDA driver for the pinned llama.cpp build. Standard streams carry only
// typed descriptors and requested logits. The file descriptors refer to in-memory GGUF files.
#include "llama.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>

static void need(bool ok,const char *label) {
    if (!ok) { fprintf(stderr,"invariant failed: %s\n",label); exit(12); }
}
static void quiet(ggml_log_level level,const char * line,void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(line,stderr);
}
static size_t size_of(int fd) {
    struct stat s{};
    need(fstat(fd,&s)==0 && s.st_size>0,"file");
    return size_t(s.st_size);
}

struct Part {
    size_t off, dest;
    int rows, cols, kind;
};
static void convert(int fd, int dst) {
    const size_t size=size_of(fd), end=size_of(dst);
    auto src=(uint8_t*)mmap(nullptr,size,PROT_READ,MAP_SHARED,fd,0);
    auto out=(uint8_t*)mmap(nullptr,end,PROT_WRITE|PROT_READ,MAP_SHARED,dst,0);
    need(src!=MAP_FAILED && out!=MAP_FAILED,"mmap");
    std::vector<Part> jobs;
    Part t;
    size_t expected=0;
    while (scanf("%zu %zu %d %d %d",&t.off,&t.dest,&t.rows,&t.cols,&t.kind)==5) {
        need(t.kind==12 || t.kind==14,"format");
        need(t.rows>0 && t.cols>0 && t.cols%256==0,"shape");
        size_t stride=t.cols/256*(t.kind==12?144:210);
        need(t.off+2ull*t.rows*t.cols<=size && t.dest==expected && t.dest+t.rows*stride<=end,"offset");
        expected+=t.rows*stride;
        for (int i=0;i<t.rows;i+=128) {
            jobs.push_back({t.off+2ull*i*t.cols,t.dest+i*stride,std::min(128,t.rows-i),t.cols,t.kind});
        }
    }
    need(expected==end,"bank coverage");
    std::atomic<size_t> cursor{0};
    std::vector<std::thread> pool;
    for (int i=0;i<8;i++) pool.emplace_back([&]{
        std::vector<float> work;
        for (;;) {
            size_t j=cursor++;
            if (j>=jobs.size()) break;
            const auto & b=jobs[j];
            work.resize(b.rows*b.cols);
            ggml_bf16_to_fp32_row((ggml_bf16_t *)(src+b.off),work.data(),work.size());
            auto count=ggml_quantize_chunk(ggml_type(b.kind),work.data(),out+b.dest,0,b.rows,b.cols,nullptr);
            need(count==work.size()/256*(b.kind==12?144:210),"quantization");
        }
    });
    for (auto & thread:pool) thread.join();
    munmap(src,size);
    munmap(out,end);
    printf("encoded %zu\n",expected);
}

int main(int argc,char **argv) {
    need(argc>=3,"arguments");
    llama_log_set(quiet,nullptr);
    // Load only hash-verified CPU variants in their own directory. GGML hardware
    // scoring picks one compatible build. There is no implicit GPU fallback.
    ggml_backend_load_all_from_path(argv[1]);
    auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    need(cpu && ggml_backend_dev_count()==1,"cpu");
    fprintf(stderr,"backend %s\n", ggml_backend_reg_name(ggml_backend_dev_backend_reg(cpu)));
    if (std::string(argv[2])=="--check") {
        float x[256]={0}; unsigned char tmp[256];
        need(ggml_quantize_chunk(GGML_TYPE_Q4_K,x,tmp,0,1,256,nullptr)==144,"q4");
        need(ggml_quantize_chunk(GGML_TYPE_Q6_K,x,tmp,0,1,256,nullptr)==210,"q6");
        printf("engine ABI OK\n");
        return 0;
    }
    if (std::string(argv[2])=="--bank") {
        need(argc==5,"bank arguments");
        convert(atoi(argv[3]),atoi(argv[4]));
        return 0;
    }
    need(argc==4,"inference arguments");
    bool use_gpu=std::string(argv[2])!="--cpu-only";
    ggml_backend_dev_t devices[]={nullptr,nullptr};
    size_t before=0,after=0,all=0;
    if(use_gpu){
        auto cuda=ggml_backend_load(argv[2]);
        need(cuda && ggml_backend_reg_dev_count(cuda)==1,"one CUDA accelerator");
        devices[0]=ggml_backend_reg_dev_get(cuda,0);
        need(devices[0] && ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"GPU");
        ggml_backend_dev_memory(devices[0],&before,&all);
    }
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=use_gpu?100:0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.load_mtp=false;
    mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[3],mp);
    need(model && llama_model_n_layer(model)==32,"OCC trunk");
    int n_vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    need(n_vocab==248320,"vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=512; cp.n_ubatch=512; cp.n_seq_max=1;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=16;
    cp.n_threads=cp.n_threads_batch=use_gpu?4:14;
    cp.offload_kqv=cp.op_offload=use_gpu;
    auto ctx=llama_init_from_model(model,cp);
    need(ctx!=nullptr,"context");
    if(use_gpu){
        ggml_backend_dev_memory(devices[0],&after,&all);
        need(before>after+1800000000,"expected device placement");
    }else{
        need(ggml_backend_dev_count()==1,"CPU only");
    }
    printf("READY %d %d %zu\n",n_vocab,llama_model_n_layer_nextn(model),before-after);
    fflush(stdout);
    int32_t n=0;
    while(fread(&n,4,1,stdin)==1 && n!=0) {
        need(n>=4 && n<=384,"prompt length");
        std::vector<int32_t> ids(n);
        need(fread(ids.data(),4,n,stdin)==size_t(n),"prompt data");
        for (auto t:ids) need(t>=0 && t<n_vocab,"token");
        std::vector<int8_t> flags(n,0);
        for (int i=1;i<=4;++i) flags[n*i/4-1]=1;
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch batch{};
        batch.token=ids.data(); batch.n_tokens=n; batch.logits=flags.data();
        need(llama_decode(ctx,batch)==0,"decode");
        for (int i=1;i<=4;++i) {
            auto logits=llama_get_logits_ith(ctx,n*i/4-1);
            need(logits && fwrite(logits,4,n_vocab,stdout)==size_t(n_vocab),"logits");
        }
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
