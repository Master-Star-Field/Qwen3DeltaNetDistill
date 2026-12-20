// CPU-only bridge against the public llama.cpp b13530 headers, Windows x64.
// A process owns a single model. Decode always starts with an empty recurrent state.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define EXTERN extern "C" __declspec(dllexport)
static llama_model * model = nullptr;
static llama_context * ctx = nullptr;
static const llama_vocab * vocab = nullptr;
static int nv = 0;

static FARPROC get(const char * name, const wchar_t * dll) {
    auto h = GetModuleHandleW(dll);
    FARPROC f = h ? GetProcAddress(h, name) : nullptr;
    if (!f) {
        fprintf(stderr, "missing symbol %s\n", name);
        abort();
    }
    return f;
}
#define L(x) reinterpret_cast<decltype(&x)>(get(#x, L"llama.dll"))
#define G(x) reinterpret_cast<decltype(&x)>(get(#x, L"ggml-base.dll"))
static void quiet(ggml_log_level level, const char * line, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(line, stderr);
}

EXTERN int startup(const char * cpu_path) {
    L(llama_log_set)(quiet, nullptr);
    auto load = reinterpret_cast<decltype(&ggml_backend_load)>(get("ggml_backend_load", L"ggml.dll"));
    if (!load(cpu_path)) return -1;
    L(llama_backend_init)();
    return 0;
}

EXTERN int load_file(const char * path, int threads, int nctx, int * layers) {
    if (model || ctx || nctx < 1 || threads < 1) return -1;
    auto mp = L(llama_model_default_params)();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.load_mtp = false;
    mp.use_extra_bufts = false;
    model = L(llama_model_load_from_file)(path, mp);
    if (!model) return -2;
    vocab = L(llama_model_get_vocab)(model);
    nv = L(llama_vocab_n_tokens)(vocab);
    layers[0] = L(llama_model_n_layer)(model);
    layers[1] = L(llama_model_n_layer_nextn)(model);
    auto cp = L(llama_context_default_params)();
    cp.n_ctx = nctx;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_seq_max = 1;
    cp.n_batch = cp.n_ubatch = nctx;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
    cp.offload_kqv = cp.op_offload = false;
    ctx = L(llama_init_from_model)(model, cp);
    return ctx ? nv : -3;
}

EXTERN void unload() {
    if (ctx) L(llama_free)(ctx);
    if (model) L(llama_model_free)(model);
    ctx = nullptr;
    model = nullptr;
    vocab = nullptr;
}

EXTERN int tokenize(const char * text, int len, int32_t * out, int cap) {
    if (!vocab) return 0;
    return L(llama_tokenize)(vocab, text, len, out, cap, false, false);
}

EXTERN int score(int32_t * tokens, int n, int32_t * rows, int nr, float * out) {
    if (!ctx || n <= 0 || nr <= 0 || nr > 16) return -1;
    std::vector<int8_t> flags(n,0);
    for (int i=0; i<nr; ++i) {
        if (rows[i]<0 || rows[i]>=n || (i>0 && rows[i]<=rows[i-1])) return -2;
        flags[rows[i]]=1;
    }
    L(llama_memory_clear)(L(llama_get_memory)(ctx), true);
    llama_batch batch{};
    batch.n_tokens=n;
    batch.token=tokens;
    batch.logits=flags.data();
    int rc=L(llama_decode)(ctx, batch);
    if (rc) return 100+rc;
    for (int i=0; i<nr; ++i) {
        const auto * p=L(llama_get_logits_ith)(ctx, rows[i]);
        if (!p) return -3;
        memcpy(out+size_t(i)*nv, p, sizeof(float)*nv);
    }
    return 0;
}

EXTERN size_t quant(int t, const float * data, void * out, int rows, int cols) {
    return G(ggml_quantize_chunk)(ggml_type(t), data, out, 0, rows, cols, nullptr);
}

EXTERN int decode_block(int t, const void * data, float * out, int64_t n) {
    auto traits = G(ggml_get_type_traits)(ggml_type(t));
    if (!traits || !traits->to_float || n%traits->blck_size) return -1;
    traits->to_float(data,out,n);
    return 0;
}
