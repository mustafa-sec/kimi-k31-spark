// Kimi K3.1 DSpark. Include once, after ds4_gpu_tensor and cuda_decode_stream().
// The elementwise cast, RMS, argmax and confidence kernels derive from the fork's ds4_k3_draft.cuh.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace k31 {
using B = __nv_bfloat16;
constexpr int H=7168, I=14336, Q=6144, KV=1024, V=163840, R=512, N=7, W=2048;
constexpr int Ring=W+256, Chain=252, Chunk=128;
constexpr int K3D_NT=5, K3D_H=H, K3D_MR=R;
inline cudaStream_t stream() { return cuda_decode_stream(); }
inline void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
inline void blas(cublasStatus_t e) { if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(e)); }
__device__ __forceinline__ float k3d_r(float x) { return __bfloat162float(__float2bfloat16(x)); }   /* round through bf16 */

__global__ static void k3d_rows_to_bf16_kernel(__nv_bfloat16 *stage, const float *cur, uint32_t T, uint32_t n, uint32_t ci) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * n) return;
    const uint32_t t = (uint32_t)(i / n), c = (uint32_t)(i % n);
    stage[((size_t)t * K3D_NT + ci) * n + c] = __float2bfloat16(cur[i]);
}
__global__ static void k3d_f32_to_bf16_kernel(__nv_bfloat16 *out, const float *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}
__global__ static void k3d_bf16_to_f32_kernel(float *out, const __nv_bfloat16 *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}
__global__ static void k3d_add16_kernel(__nv_bfloat16 *out, const __nv_bfloat16 *a, const __nv_bfloat16 *b, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}
/* RMS norm per row: the input row is fp32 (rounded through bf16 first) or bf16; one block per row.
   out[r][i] = bf16(bf16(x_i * rsqrt(mean(x^2) + eps)) * w_i) */
__global__ static void k3d_rms_kernel(__nv_bfloat16 *out, const float *in32, const __nv_bfloat16 *in16, uint32_t in_stride,
                                      const __nv_bfloat16 *w, uint32_t n, float eps) {
    __shared__ float red[32];
    const uint32_t r = blockIdx.x;
    const float *x32 = in32 ? in32 + (size_t)r * in_stride : nullptr;
    const __nv_bfloat16 *x16 = in16 ? in16 + (size_t)r * in_stride : nullptr;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) { const float v = x32 ? k3d_r(x32[i]) : __bfloat162float(x16[i]); ss += v * v; }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5u] = ss;
    __syncthreads();
    if (threadIdx.x == 0u) { float s = 0.0f; for (uint32_t k = 0; k < (blockDim.x >> 5u); k++) s += red[k]; red[0] = s; }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x32 ? k3d_r(x32[i]) : __bfloat162float(x16[i]);
        out[(size_t)r * n + i] = __float2bfloat16(k3d_r(v * inv) * __bfloat162float(w[i]));
    }
}
/* argmax of one row (lowest index on ties): one block of 1024 threads */
__global__ static void k3d_argmax_kernel(int *out, const float *row, uint32_t n) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best = -3.4e38f; int bidx = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) { const float v = row[i]; if (v > best || (v == best && (int)i < bidx)) { best = v; bidx = (int)i; } }
    bv[threadIdx.x] = best; bi[threadIdx.x] = bidx;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) {
            const float v2 = bv[threadIdx.x + s]; const int i2 = bi[threadIdx.x + s];
            if (v2 > bv[threadIdx.x] || (v2 == bv[threadIdx.x] && i2 < bi[threadIdx.x])) { bv[threadIdx.x] = v2; bi[threadIdx.x] = i2; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) *out = bi[0];
}
/* confidence logit per row: dot(scored[r], w[0..H)) + dot(embs[r], w[H..H+MR)) + b */
__global__ static void k3d_conf_kernel(float *out, const __nv_bfloat16 *scored, const __nv_bfloat16 *embs, const __nv_bfloat16 *w, float b) {
    __shared__ float red[32];
    const uint32_t r = blockIdx.x;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < K3D_H; i += blockDim.x) s += __bfloat162float(scored[(size_t)r * K3D_H + i]) * __bfloat162float(w[i]);
    for (uint32_t i = threadIdx.x; i < K3D_MR; i += blockDim.x) s += __bfloat162float(embs[(size_t)r * K3D_MR + i]) * __bfloat162float(w[K3D_H + i]);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5u] = s;
    __syncthreads();
    if (threadIdx.x == 0u) { float t = 0.0f; for (uint32_t k = 0; k < (blockDim.x >> 5u); k++) t += red[k]; out[r] = k3d_r(t + b); }
}

__global__ void rotate(B *x,int heads,int pos) {
    int j=threadIdx.x, row=blockIdx.x/heads;
    B *p=x+blockIdx.x*64;
    float phase=(pos+row)*(1.f/powf(10000.f,j/32.f));
    B c=__float2bfloat16(cosf(phase)), s=__float2bfloat16(sinf(phase));
    B a=p[j], b=p[j+32];
    p[j]=__hsub(__hmul_rn(a,c),__hmul_rn(b,s));
    p[j+32]=__hadd(__hmul_rn(b,c),__hmul_rn(a,s));
}
__global__ void silu(B *a,const B *b,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { float x=float(a[i]); a[i]=__hmul(__float2bfloat16(x/(1.f+expf(-x))),b[i]); }
}
__global__ void add_bias(float *out,const B *bias) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<V) out[i]+=float(bias[i]);
}
__global__ void attend(B *out,const B *q,const B *keys,const B *values,int verified,int extra) {
    __shared__ float scores[W], reduce[128];
    int row=blockIdx.x/96, head=blockIdx.x%96, lane=threadIdx.x;
    int end=verified+extra+row, begin=max(0,end-W+1), count=end-begin+1;
    const B *query=q+blockIdx.x*64;
    float largest=-INFINITY;
    for(int j=lane;j<count;j+=128) {
        int pos=begin+j, slot=pos<verified ? pos%Ring : Ring+pos-verified;
        const B *k=keys+slot*KV+(head/6)*64;
        float dot=0;
        for(int d=0;d<64;d++) dot=fmaf(float(query[d]),float(k[d]),dot);
        scores[j]=dot*0.125f;
        largest=fmaxf(largest,scores[j]);
    }
    reduce[lane]=largest; __syncthreads();
    for(int s=64;s;s/=2) { if(lane<s) reduce[lane]=fmaxf(reduce[lane],reduce[lane+s]); __syncthreads(); }
    largest=reduce[0]; __syncthreads();
    float sum=0;
    for(int j=lane;j<count;j+=128) { scores[j]=expf(scores[j]-largest); sum+=scores[j]; }
    reduce[lane]=sum; __syncthreads();
    for(int s=64;s;s/=2) { if(lane<s) reduce[lane]+=reduce[lane+s]; __syncthreads(); }
    if(lane<64) {
        float result=0;
        for(int j=0;j<count;j++) {
            int pos=begin+j, slot=pos<verified ? pos%Ring : Ring+pos-verified;
            result=fmaf(scores[j],float(values[slot*KV+(head/6)*64+lane]),result);
        }
        out[blockIdx.x*64+lane]=__float2bfloat16(result/reduce[0]);
    }
}

struct Layer { B *in,*post,*q,*k,*v,*o,*qn,*kn,*gate,*up,*down,*keys,*values; };
struct State {
    std::vector<void*> allocations;
    cublasHandle_t handle=nullptr;
    size_t bytes=0;
    int len=0, peak=0, extra=0, captured[5]={}, capacity=0, stage_rows=0;
    bool proposed=false, finished=false, poisoned=false;
    B *stage=nullptr,*ctx,*normed,*q,*k,*v,*att,*x,*tmp,*gate,*up,*hidden,*bias,*embs;
    B *fc,*hn,*fn,*w1,*w2,*cw;
    float cb,*conf;
    int *ids;
    Layer l[5]{};
    ~State() { if(handle) cublasDestroy(handle); for(auto p:allocations) cudaFree(p); cudaFree(stage); }
    template<class T> T *alloc(size_t n) {
        T *p; check(cudaMalloc(&p,n*sizeof(T))); allocations.push_back(p); bytes+=n*sizeof(T); return p;
    }
    void gemm(const B *w,const B *x,B *out,int n,int rows,int k) {
        float a=1,b=0;
        blas(cublasSetStream(handle,stream()));
        blas(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,rows,k,&a,w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&b,out,CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
};
static std::unique_ptr<State> model;
inline State &state() { if(!model || model->poisoned) throw std::runtime_error("drafter unavailable"); return *model; }
inline void require(bool pass,const char *msg) { if(!pass) throw std::runtime_error(msg); }
#define K31_TRY try
#define K31_END catch(const std::exception &e) { fprintf(stderr,"K3.1 DSpark: %s\n",e.what()); return 0; }
struct Reader {
    std::ifstream file;
    uint64_t start;
    std::string header;
    std::vector<char> buf;
    Reader(const char *dir):file(std::string(dir)+"/model.safetensors",std::ios::binary),buf(8<<20) {
        uint64_t n=0; file.read((char*)&n,8); require(file && n && n<(1u<<22),"bad safetensors header");
        header.resize(n); file.read(&header[0],n); start=n+8;
    }
    B *read(State &m,std::string name,int rows,int cols=0) {
        size_t at=header.find("\""+name+"\""); require(at!=std::string::npos,name.c_str());
        std::string obj=header.substr(at,header.find('}',at)-at);
        std::string shape="\"shape\":["+std::to_string(rows)+(cols?","+std::to_string(cols):"")+"]";
        require(obj.find(shape)!=std::string::npos && obj.find("\"dtype\":\"BF16\"")!=std::string::npos,name.c_str());
        auto p=obj.find("\"data_offsets\""); unsigned long long lo,hi;
        size_t n=size_t(rows)*(cols?cols:1);
        require(p!=std::string::npos && sscanf(obj.c_str()+p,"\"data_offsets\":[%llu,%llu]",&lo,&hi)==2 && hi>=lo && hi-lo==2*n,name.c_str());
        B *dest=m.alloc<B>(n); file.seekg(start+lo);
        for(size_t off=0;off<2*n;) {
            size_t len=std::min(buf.size(),2*n-off); file.read(buf.data(),len);
            require(bool(file),name.c_str()); check(cudaMemcpy((char*)dest+off,buf.data(),len,cudaMemcpyHostToDevice)); off+=len;
        }
        return dest;
    }
};
inline void norm(B *dst,B *src,B *w,int rows,int n) {
    k3d_rms_kernel<<<rows,256,0,stream()>>>(dst,nullptr,src,n,w,n,1e-5f);
}
inline void kv(State &m, Layer &l,B *x,int rows,int pos,B *k,B *v) {
    m.gemm(l.k,x,k,KV,rows,H); norm(k,k,l.kn,rows*16,64);
    rotate<<<rows*16,32,0,stream()>>>(k,16,pos);
    m.gemm(l.v,x,v,KV,rows,H);
}
} // namespace k31

extern "C" int ds4_gpu_k3_draft_load(const char *dir,uint32_t cap) K31_TRY {
    using namespace k31;
    require(dir && cap && cap<=1048576,"invalid session capacity");
    if(model) return !model->poisoned && cap==uint32_t(model->capacity);
    auto next=std::make_unique<State>(); auto &m=*next; Reader r(dir);
    m.capacity=cap; blas(cublasCreate(&m.handle));
    blas(cublasSetMathMode(m.handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    m.fc=r.read(m,"fc.weight",H,5*H); m.hn=r.read(m,"hidden_norm.weight",H); m.fn=r.read(m,"norm.weight",H);
    m.w1=r.read(m,"markov_head.markov_w1.weight",V,R); m.w2=r.read(m,"markov_head.markov_w2.weight",V,R);
    m.cw=r.read(m,"confidence_head.proj.weight",1,H+R);
    auto cb=r.read(m,"confidence_head.proj.bias",1); B bias; check(cudaMemcpy(&bias,cb,2,cudaMemcpyDeviceToHost)); m.cb=float(bias);
    for(int i=0;i<5;i++) {
        auto &l=m.l[i]; auto read=[&](const char *s,int a,int b=0) {return r.read(m,"layers."+std::to_string(i)+"."+s+".weight",a,b);};
        l.in=read("input_layernorm",H); l.post=read("post_attention_layernorm",H);
        l.q=read("self_attn.q_proj",Q,H); l.k=read("self_attn.k_proj",KV,H); l.v=read("self_attn.v_proj",KV,H);
        l.o=read("self_attn.o_proj",H,Q); l.qn=read("self_attn.q_norm",64); l.kn=read("self_attn.k_norm",64);
        l.gate=read("mlp.gate_proj",I,H); l.up=read("mlp.up_proj",I,H); l.down=read("mlp.down_proj",H,I);
        l.keys=m.alloc<B>((Ring+Chain)*KV); l.values=m.alloc<B>((Ring+Chain)*KV);
    }
    m.ctx=m.alloc<B>(Chunk*H); m.k=m.alloc<B>(Chunk*KV); m.v=m.alloc<B>(Chunk*KV);
    m.normed=m.alloc<B>(N*H); m.q=m.alloc<B>(N*Q); m.att=m.alloc<B>(N*Q); m.x=m.alloc<B>(N*H);
    m.tmp=m.alloc<B>(N*H); m.gate=m.alloc<B>(N*I); m.up=m.alloc<B>(N*I); m.hidden=m.alloc<B>(N*H);
    m.bias=m.alloc<B>(V); m.embs=m.alloc<B>(N*R); m.ids=m.alloc<int>(N); m.conf=m.alloc<float>(N);
    model=std::move(next); return 1;
} K31_END
extern "C" double ds4_gpu_k3_draft_gpu_bytes() { return k31::model ? k31::model->bytes+size_t(k31::model->stage_rows)*5*k31::H*2 : 0; }
extern "C" uint32_t ds4_gpu_k3_draft_len() {return k31::model?k31::model->len:0;}
extern "C" void ds4_gpu_k31_draft_unload() { k31::model.reset(); }
extern "C" int ds4_gpu_k3_draft_capture(int ci,const ds4_gpu_tensor *cur,uint32_t t) K31_TRY {
    using namespace k31; auto &m=state();
    require(ci>=0 && ci<5 && cur && cur->ptr && t && t<=uint32_t(m.capacity),"invalid capture");
    if(int(t)>m.stage_rows) {
        B *next; check(cudaMalloc(&next,size_t(t)*5*H*2)); check(cudaFree(m.stage)); m.stage=next; m.stage_rows=t;
        std::fill_n(m.captured,5,0);
    }
    k3d_rows_to_bf16_kernel<<<(t*H+255)/256,256,0,stream()>>>(m.stage,(const float*)cur->ptr,t,H,ci);
    check(cudaGetLastError()); m.captured[ci]=t; return 1;
} K31_END
extern "C" int ds4_gpu_k3_draft_commit(uint32_t pos,uint32_t t) K31_TRY {
    using namespace k31; auto &m=state();
    require(pos==uint32_t(m.len) && t && t<=uint32_t(m.capacity)-pos && *std::min_element(m.captured,m.captured+5)>=int(t),"missing capture or invalid commit");
    m.poisoned=true;
    for(int off=0;off<int(t);) {
        int slot=(pos+off)%Ring, rows=std::min({Chunk,int(t)-off,Ring-slot});
        m.gemm(m.fc,m.stage+size_t(off)*5*H,m.ctx,H,rows,5*H); norm(m.ctx,m.ctx,m.hn,rows,H);
        for(auto &l:m.l) kv(m,l,m.ctx,rows,pos+off,l.keys+slot*KV,l.values+slot*KV);
        off+=rows;
    }
    check(cudaGetLastError()); m.len+=t; m.peak=std::max(m.peak,m.len); m.extra=0; m.proposed=m.finished=false;
    std::fill_n(m.captured,5,0); m.poisoned=false; return 1;
} K31_END
extern "C" int ds4_gpu_k3_draft_truncate(uint32_t len) K31_TRY {
    using namespace k31; auto &m=state();
    require(len<=uint32_t(m.len) && (!len || std::max(0,int(len)-W+1)>=std::max(0,m.peak-Ring)),"rollback exceeds retained history");
    if(!len) m.peak=0; m.len=len; m.extra=0; m.proposed=m.finished=false; std::fill_n(m.captured,5,0); return 1;
} K31_END
extern "C" int ds4_gpu_k3_draft_backbone(const ds4_gpu_tensor *embed,uint32_t pos,ds4_gpu_tensor *hidden) K31_TRY {
    using namespace k31; auto &m=state();
    require(embed && hidden && embed->ptr && hidden->ptr && pos==uint32_t(m.len+m.extra) && pos+N<=uint32_t(m.capacity) && m.extra+N<=Chain,"invalid proposal position");
    m.proposed=m.finished=false;
    k3d_f32_to_bf16_kernel<<<N*H/256,256,0,stream()>>>(m.x,(float*)embed->ptr,N*H);
    for(auto &l:m.l) {
        norm(m.normed,m.x,l.in,N,H);
#ifdef K31_TRACE_STAGE
        if(&l==m.l) K31_TRACE_STAGE(0,m.normed,N*H);
#endif
 m.gemm(l.q,m.normed,m.q,Q,N,H); norm(m.q,m.q,l.qn,N*96,64);
        rotate<<<N*96,32,0,stream()>>>(m.q,96,pos);
#ifdef K31_TRACE_STAGE
        if(&l==m.l) K31_TRACE_STAGE(1,m.q,N*Q);
#endif

        kv(m,l,m.normed,N,pos,l.keys+(Ring+m.extra)*KV,l.values+(Ring+m.extra)*KV);
        attend<<<N*96,128,0,stream()>>>(m.att,m.q,l.keys,l.values,m.len,m.extra);
#ifdef K31_TRACE_STAGE
        if(&l==m.l) K31_TRACE_STAGE(2,m.att,N*Q);
#endif

        m.gemm(l.o,m.att,m.tmp,H,N,Q);
#ifdef K31_TRACE_STAGE
        if(&l==m.l) K31_TRACE_STAGE(3,m.tmp,N*H);
#endif

        k3d_add16_kernel<<<N*H/256,256,0,stream()>>>(m.x,m.x,m.tmp,N*H);
        norm(m.normed,m.x,l.post,N,H); m.gemm(l.gate,m.normed,m.gate,I,N,H); m.gemm(l.up,m.normed,m.up,I,N,H);
        silu<<<N*I/256,256,0,stream()>>>(m.gate,m.up,N*I);
#ifdef K31_TRACE_STAGE
        if(&l==m.l) K31_TRACE_STAGE(4,m.gate,N*I);
#endif
 m.gemm(l.down,m.gate,m.tmp,H,N,I);
        k3d_add16_kernel<<<N*H/256,256,0,stream()>>>(m.x,m.x,m.tmp,N*H);
#ifdef K31_TRACE_LAYER
        K31_TRACE_LAYER(int(&l-m.l),m.x);
#endif
    }
    norm(m.hidden,m.x,m.fn,N,H);
    k3d_bf16_to_f32_kernel<<<N*H/256,256,0,stream()>>>((float*)hidden->ptr,m.hidden,N*H);
    check(cudaGetLastError()); m.proposed=true; return 1;
} K31_END
extern "C" int ds4_gpu_k3_draft_finish(ds4_gpu_tensor *lg,int anchor,int ids[7],float conf[7]) K31_TRY {
    using namespace k31; auto &m=state();
    require(m.proposed && lg && lg->ptr && anchor>=0 && anchor<V && ids && conf,"invalid finish");
    int prev=anchor; float *logits=(float*)lg->ptr;
    for(int r=0;r<N;r++) {
        B *e=m.w1+size_t(prev)*R;
        check(cudaMemcpyAsync(m.embs+r*R,e,R*sizeof(B),cudaMemcpyDeviceToDevice,stream()));
        m.gemm(m.w2,e,m.bias,V,1,R); add_bias<<<V/256,256,0,stream()>>>(logits+r*V,m.bias);
        k3d_argmax_kernel<<<1,1024,0,stream()>>>(m.ids+r,logits+r*V,V);
        check(cudaMemcpyAsync(ids+r,m.ids+r,sizeof(int),cudaMemcpyDeviceToHost,stream()));
        check(cudaStreamSynchronize(stream())); prev=ids[r];
    }
    k3d_conf_kernel<<<N,256,0,stream()>>>(m.conf,m.hidden,m.embs,m.cw,m.cb);
    check(cudaMemcpyAsync(conf,m.conf,N*sizeof(float),cudaMemcpyDeviceToHost,stream())); check(cudaStreamSynchronize(stream()));
    for(int i=0;i<N;i++) conf[i]=1.f/(1.f+expf(-conf[i]));
    m.proposed=false; m.finished=true; return 1;
} K31_END
extern "C" int ds4_gpu_k31_draft_depth(const float conf[7],float threshold,int limit) {
    int n=0; if(conf) while(n<std::min(7,limit) && conf[n]>=threshold) ++n; return n;
}
extern "C" int ds4_gpu_k31_draft_chain_next() K31_TRY {
    using namespace k31; auto &m=state(); require(m.finished && m.extra+2*N<=Chain,"chain unavailable");
    m.extra+=N; m.finished=false; return 1;
} K31_END
extern "C" void ds4_gpu_k31_draft_chain_reset() {
    if(k31::model) { k31::model->extra=0; k31::model->finished=k31::model->proposed=false; }
}
#undef K31_TRY
#undef K31_END
