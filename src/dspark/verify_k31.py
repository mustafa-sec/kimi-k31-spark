"""Native vs independent eager reference, ring wrap, disposable chain and synchronized wall time."""
import argparse
import ctypes as C
import json
from pathlib import Path
import statistics
import time
import torch
from dspark_k31_ref import DSpark, H, N, V, W


def ptr(t):
    assert t.is_cuda and t.is_contiguous() and t.dtype == torch.float32
    return C.byref(C.c_void_p(t.data_ptr()))


@torch.inference_mode()
def run(args):
    torch.manual_seed(153)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    lib = C.CDLL(str(Path(args.library).resolve()))
    api = lambda name: getattr(lib,"ds4_gpu_k3_draft_"+name)
    torch.backends.cuda.preferred_blas_library("cublas")
    ref = DSpark(args.model)
    assert api("load")(str(args.model).encode(),8192)
    api("gpu_bytes").restype = C.c_double
    def rand(*shape):
        return torch.randn(*shape,device="cuda",dtype=torch.bfloat16)
    # Reduced-rank deterministic target-head fixture exercises every vocabulary column.
    # Float32 matmuls keep the parity metric sensitive to small differences in hidden rows.
    compress = rand(H,128).float()/H**0.5
    expand = rand(128,V).float()/128**0.5
    def head(h):
        return h.float() @ compress @ expand
    mask_embed = rand(1,H)
    def embedding(anchor):
        generator=torch.Generator(device="cuda").manual_seed(98+int(anchor))
        anc=torch.randn(1,H,dtype=torch.bfloat16,device="cuda",generator=generator)
        return torch.cat([anc,mask_embed.expand(6,-1)]).float()
    ids,conf=(C.c_int*N)(),(C.c_float*N)()
    def block(embed, pos, anchor):
        hidden=torch.empty_like(embed)
        assert api("backbone")(ptr(embed),pos,ptr(hidden))
        logits=head(hidden)
        assert api("finish")(ptr(logits),anchor,ids,conf)
        return hidden,logits
    for target in (19,2311):
        while ref.length < target:
            n=min(128,target-ref.length)
            taps=rand(n,5,H)
            for i in range(5):
                tap=taps[:,i].float().contiguous()
                assert api("capture")(i,ptr(tap),n)
            assert api("commit")(ref.length,n)
            ref.commit(taps)
        anchor=453
        embed=embedding(anchor)
        chain=[]
        for j in range(2):
            pos=target+j*N
            ref.trace=[]
            buf=torch.empty((5,N,H),device="cuda",dtype=torch.bfloat16)
            lib.k31_trace(C.c_void_p(buf.data_ptr()))
            stages=torch.empty((5,N*14336),device="cuda",dtype=torch.bfloat16)
            lib.k31_stages(C.c_void_p(stages.data_ptr()))
            h,kv=ref.backbone(embed,chain)
            expected,selection,scores=ref.finish(h,head(h),anchor)
            h2,actual=block(embed,pos,anchor)
            if j==0:
                for pair in range(2):
                    expected_kv=torch.cat([ref.cache[0][pair],kv[0][pair]])
                    native_kv=torch.empty_like(expected_kv)
                    assert lib.k31_read_kv(C.c_void_p(native_kv.data_ptr()),0,pair,target+N-len(native_kv),len(native_kv))
                    print("K/V differences",pair, [float((x.float()-y).norm()/x.float().norm()) for x,y in zip((expected_kv[:-N],expected_kv[-N:]),(native_kv[:-N],native_kv[-N:]))])
            lib.k31_trace(C.c_void_p())
            lib.k31_stages(C.c_void_p())
            print("first layer stage L2", [float((v.flatten().float()-stages[k,:v.numel()]).norm()/v.float().norm()) for k,v in enumerate(ref.stages)])
            print("per-layer relative L2",[(float((a.float()-b).norm()/a.float().norm())) for a,b in zip(ref.trace,buf)],flush=True)
            kl=(expected.log_softmax(-1).exp()*(expected.log_softmax(-1)-actual.log_softmax(-1))).sum(-1)
            ratio=float((h.float()-h2).norm()/h.float().norm())
            error=float((scores.cpu()-torch.tensor(list(conf))).abs().max())
            agree=(selection.tolist()==list(ids))
            print(json.dumps(dict(context=target,block=j,hidden_rel_l2=ratio,max_kl=float(kl.max()),confidence_max_abs=error,ids=list(ids),ids_equal=agree)),flush=True)
            assert ratio<0.022 and kl.max()<0.0005 and error<0.015 and agree
            cut=lib.ds4_gpu_k31_draft_depth(conf,C.c_float(0.5),7)
            assert cut==next((i for i,c in enumerate(conf) if c<0.5),7)
            if j==0:
                first=h2.clone()
                assert lib.ds4_gpu_k31_draft_chain_next()
                chain.append(kv)
                anchor=ids[-1]
                embed=embedding(anchor)
        lib.ds4_gpu_k31_draft_chain_reset()
        anchor=453
        embed=embedding(anchor)
        restored,_=block(embed,target,anchor)
        assert torch.equal(restored,first) and api("len")()==target
        samples=[]
        for i in range(8):
            torch.cuda.synchronize()
            t=time.perf_counter()
            block(embed,target,anchor)
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-t)*1000)
        print(json.dumps(dict(context=target,time_ms=samples,median_ms=statistics.median(samples),native_allocated_bytes=api("gpu_bytes")())),flush=True)
    assert not api("truncate")(1) and api("truncate")(2306)
    assert api("truncate")(0) and api("len")()==0
    lib.ds4_gpu_k31_draft_unload()
    print("PASS",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("--library",default="./libk31.so")
    run(parser.parse_args())
