"""Single-sequence, layer-streamed Kimi K3.1 text oracle. FP32 evaluation of checkpoint values.

Processes a complete causal sequence layer first, keeping only one layer's working tensors
and one selected expert's three planes on device. Pass --through to stop after a block.
"""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

BASE="language_model.model."


class Checkpoint:
    def __init__(self,src,device):
        self.src=Path(src)
        self.device=device
        self.files=json.loads((self.src/"model.safetensors.index.json").read_text())["weight_map"]
        self.cfg=json.loads((self.src/"config.json").read_text())["text_config"]

    def get(self,name,indices=None):
        with safe_open(self.src/self.files[name],framework="pt",device="cpu") as f:
            if indices is None: value=f.get_tensor(name)
            else: value=torch.stack([f.get_slice(name)[int(i)] for i in indices])
            return value.to(self.device)


def norm(x,w,eps):
    return x*(x.square().mean(-1,keepdim=True)+eps).rsqrt()*w


def residual(anchors,x,w,p,eps):
    if not anchors: return x
    values=torch.stack([*anchors,x])
    scores=F.linear(norm(values,w,eps),p)
    return (scores.softmax(0)*values).sum(0)


def situ(g,u,c):
    a,b=c["activation_situ_beta"],c["activation_situ_linear_beta"]
    return (a*torch.tanh(g/a)*g.sigmoid())*(b*torch.tanh(u/b))


def dequant(packed,scale):
    if packed.dtype!=torch.uint8 or scale.dtype!=torch.uint8 or packed.shape!=(scale.shape[0],scale.shape[1]*16):
        raise ValueError("invalid HF MXFP4 planes")
    if torch.any(scale==255): raise ValueError("NaN E8M0 scale")
    lut=packed.new_tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
    idx=torch.stack((packed&15,packed>>4),-1).reshape(*scale.shape,32).long()
    return (lut[idx]*torch.exp2(scale.float()-127)[...,None]).flatten(1)


def kda(x,get,c,axis):
    a=c["linear_attn_config"]; h,d=a["num_heads"],a["head_dim"]
    n=len(x)
    def proj(name,z=x): return F.linear(z,get(name+".weight"))
    def conv(name):
        z=proj(name+"_proj").T[None]
        kernel=get(name+"_conv1d.weight")
        z=F.conv1d(F.pad(z,(kernel.shape[-1]-1,0)),kernel,groups=h*d)
        return F.silu(z[0].T).reshape(n,h,d)
    q,k,v=map(conv,("q","k","v"))
    def l2(z): return z*(z.square().sum(-1,keepdim=True)+1e-6).rsqrt()
    q,k=l2(q)*d**-0.5,l2(k)
    a_log=get("A_log").flatten()
    if axis=="channel":
        if len(a_log)!=d: raise ValueError("channel A_log size")
        a_log=a_log.view(1,1,d)
    else:
        # Pinned vLLM a_log_weight_loader narrows the official 128 values to 96 heads.
        if len(a_log)<h: raise ValueError("head A_log size")
        a_log=a_log[:h].view(1,h,1)
    raw=proj("f_b_proj",proj("f_a_proj"))+get("dt_bias")
    decay=(a["gate_lower_bound"]*(a_log.exp()*raw.reshape(n,h,d)).sigmoid()).exp()
    beta=proj("b_proj").sigmoid()
    state=x.new_zeros(h,d,d)
    ys=[]
    for t in range(n):
        state=state*decay[t,:,:,None]
        delta=(v[t]-torch.einsum("hi,hij->hj",k[t],state))*beta[t,:,None]
        state=state+k[t,:,:,None]*delta[:,None,:]
        ys.append(torch.einsum("hi,hij->hj",q[t],state))
    y=norm(torch.stack(ys),get("o_norm.weight"),c["rms_norm_eps"]).flatten(1)
    return proj("o_proj",y*proj("g_proj").sigmoid())


def dsa_selection(q,keys,weights,topk):
    """One position. Prefix keys include the current position. Stable earliest-key ties."""
    if len(keys)<=topk: return torch.arange(len(keys),device=keys.device)
    score=(F.relu(q@keys.T)*weights[:,None]).sum(0)*(q.numel()**-0.5)
    return torch.argsort(score,descending=True,stable=True)[:topk].sort().values


def mla(x,get,c,hook=None):
    h=c["num_attention_heads"]; d=c["qk_nope_head_dim"]; r=c["qk_rope_head_dim"]; vdim=c["v_head_dim"]
    eps=c["rms_norm_eps"]; ds=c["dsa_config"]
    if ds["index_rope_dim"]!=0: raise ValueError("unsupported index RoPE")
    def proj(name,z=x): return F.linear(z,get(name+".weight"))
    qr=norm(proj("q_a_proj"),get("q_a_layernorm.weight"),eps)
    q=proj("q_b_proj",qr).reshape(-1,h,d+r)
    raw,tail=proj("kv_a_proj_with_mqa").split([c["kv_lora_rank"],r],dim=-1)
    expanded=proj("kv_b_proj",norm(raw,get("kv_a_layernorm.weight"),eps)).reshape(-1,h,d+vdim)
    kn,v=expanded.split([d,vdim],dim=-1)
    keys=torch.cat([kn,tail[:,None].expand(-1,h,-1)],-1)
    topk=ds["index_topk"]
    if len(x)>topk:
        dq=proj("indexer.wq_b",qr).reshape(-1,ds["index_num_heads"],ds["index_head_dim"])
        dk=F.layer_norm(proj("indexer.wk"),(ds["index_head_dim"],), get("indexer.k_norm.weight"),get("indexer.k_norm.bias"),1e-6)
        dw=proj("indexer.weights_proj")
    heads=[]
    for t in range(len(x)):
        if t>=topk:
            idx=dsa_selection(dq[t],dk[:t+1],dw[t],topk)
            if hook is not None: hook(t,idx)
            ksel,vsel=keys[idx],v[idx]
        else:
            ksel,vsel=keys[:t+1],v[:t+1]
        score=torch.einsum("hd,shd->hs",q[t],ksel)*(d+r)**-0.5
        heads.append(torch.einsum("hs,shd->hd",score.softmax(-1),vsel))
    return proj("o_proj",torch.stack(heads).flatten(1)*proj("g_proj").sigmoid())


def route(x,w,b,k):
    probs=F.linear(x,w).sigmoid()
    scores=probs+b
    best=scores.argsort(dim=-1,descending=True,stable=True)[:,:k]
    weights=probs.gather(1,best)
    return best,weights/weights.sum(-1,keepdim=True),scores


def mlp(x,get,c):
    def proj(name,z=x): return F.linear(z,get(name+"_proj.weight"))
    return proj("down",situ(proj("gate"),proj("up"),c))


def moe(x,get,c):
    k=c["num_experts_per_token"]
    ids,weights,scores=route(x,get("gate.weight"),get("gate.e_score_correction_bias"),k)
    if not c["moe_renormalize"]: raise ValueError("expected normalized routing")
    z=F.linear(x,get("routed_expert_down_proj.weight")); out=torch.zeros_like(z)
    for e in ids.unique().tolist():
        rows,slots=torch.where(ids==e)
        inp=z[rows]
        def apply(name,y):
            p=f"experts.{e}.{name}."
            return F.linear(y,dequant(get(p+"weight_packed"),get(p+"weight_scale")))
        y=apply("w2",situ(apply("w1",inp),apply("w3",inp),c))
        # Each expert appears at most once per token; iteration order is fixed by expert ID.
        out[rows]+=y*weights[rows,slots,None]
    out=norm(out*c["routed_scaling_factor"],get("routed_expert_norm.weight"),c["rms_norm_eps"])
    shared=mlp(x,lambda n:get("shared_experts."+n),c)
    return shared+F.linear(out,get("routed_expert_up_proj.weight")),ids,scores


@torch.inference_mode()
def forward(ckpt,ids,through=None,axis="channel",capture=(),dsa_hook=None):
    c=ckpt.cfg; total=c["num_hidden_layers"]; end=total-1 if through is None else through
    if not 0<=end<total: raise ValueError("invalid --through")
    if not len(ids) or min(ids)<0 or max(ids)>=c["vocab_size"]: raise ValueError("invalid token IDs")
    cur=ckpt.get(BASE+"embed_tokens.weight",ids).float()
    eps=c["rms_norm_eps"]; anchors=[]; routes={}; choices={}; hidden={}
    for layer in range(end+1):
        prefix=f"{BASE}layers.{layer}."
        def get(name):
            w=ckpt.get(prefix+name)
            return w if w.dtype==torch.uint8 else w.float()
        def mix(name,value):
            return residual(anchors,value,get(name+"_res_norm.weight"),get(name+"_res_proj.weight"),eps)
        attin=norm(mix("self_attention",cur),get("input_layernorm.weight"),eps)
        boundary=layer%c["attn_res_block_size"]==0
        if boundary: anchors.append(cur)
        att=lambda n:get("self_attn."+n)
        if (layer+1) in c["linear_attn_config"]["full_attn_layers"]:
            y=mla(attin,att,c,None if dsa_hook is None else lambda t,idx:dsa_hook(layer,t,idx))
        else: y=kda(attin,att,c,axis)
        prefix_sum=y if boundary else cur+y
        z=norm(mix("mlp",prefix_sum),get("post_attention_layernorm.weight"),eps)
        if layer<c["first_k_dense_replace"]: y=mlp(z,lambda n:get("mlp."+n),c)
        else:
            y,ix,scores=moe(z,lambda n:get("block_sparse_moe."+n),c)
            routes[layer]=ix.cpu(); choices[layer]=scores.cpu()
        cur=prefix_sum+y
        if layer in capture: hidden[layer]=cur.cpu()
    final=residual(anchors,cur,ckpt.get(BASE+"output_attn_res_norm.weight").float(),ckpt.get(BASE+"output_attn_res_proj.weight").float(),eps)
    final=norm(final,ckpt.get(BASE+"norm.weight").float(),eps)
    logits=F.linear(final,ckpt.get("language_model.lm_head.weight").float())
    return dict(tokens=torch.tensor(ids),through=end,model_layers=total,logits=logits.cpu(),hidden=hidden,routes=routes,scores=choices,a_log_axis=axis)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path); p.add_argument("--tokens",required=True,help="comma-separated integer IDs or whitespace-separated text file")
    p.add_argument("--out",type=Path,required=True); p.add_argument("--through",type=int)
    p.add_argument("--capture",default="",help="comma-separated zero-based blocks")
    p.add_argument("--a-log-axis",choices=["channel","vllm-head"],default="channel")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if "," not in a.tokens and not a.tokens.isdecimal(): ids=[int(s) for s in Path(a.tokens).read_text().split()]
    else: ids=[int(s) for s in a.tokens.split(",")]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    result=forward(Checkpoint(a.model,a.device),ids,a.through,a.a_log_axis,[int(s) for s in a.capture.split(",") if s])
    torch.save(result,a.out)
    print(f"wrote {a.out} through layer {result['through']}, logits {tuple(result['logits'].shape)}")

if __name__=="__main__": main()
