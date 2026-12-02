// Standalone C-ABI test adapter used by verify_k31.py. No engine or libtorch linkage.
#include <cuda_runtime.h>
struct ds4_gpu_tensor { void *ptr; };
static cudaStream_t cuda_decode_stream() {return 0;}
static void *trace;
extern "C" void k31_trace(void *ptr) { trace=ptr; }
#define K31_TRACE_LAYER(layer,x) do { if(trace) k31::check(cudaMemcpyAsync((char*)trace+(layer)*7*7168*2,x,7*7168*2,cudaMemcpyDeviceToDevice,k31::stream())); } while(0)
static void *stages;
extern "C" void k31_stages(void *ptr) { stages=ptr; }
#define K31_TRACE_STAGE(i,x,n) do { if(stages) k31::check(cudaMemcpyAsync((char*)stages+(i)*7*14336*2,x,(n)*2,cudaMemcpyDeviceToDevice,k31::stream())); } while(0)
#include "ds4_k31_draft.cuh"
extern "C" int k31_read_kv(void *dest,int i,int values,int row,int count) {
    auto &m=k31::state(); auto &l=m.l[i];
    auto *src=values?l.values:l.keys;
    for(int n=0;n<count;n++) {
        int pos=row+n,slot=pos<m.len?pos%k31::Ring:k31::Ring+pos-m.len;
        cudaError_t rc=cudaMemcpyAsync((char*)dest+n*k31::KV*2,src+slot*k31::KV,k31::KV*2,cudaMemcpyDeviceToDevice,k31::stream());
        if(rc!=cudaSuccess) return 0;
    }
    return 1;
}
