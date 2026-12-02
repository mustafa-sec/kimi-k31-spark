"""Eager BF16 DSpark reference. Absolute positions count committed verifier tokens."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

H, I, V, R, N, W = 7168, 14336, 163840, 512, 7, 2048
TAPS = (76, 80, 84, 88, 92)


def rms(x, w):
    y = x.float()
    return (y * (y.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).to(x.dtype) * w


def rope(x, positions):
    inv = 1 / (10000 ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    angle = positions.float()[:, None, None] * inv
    c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*c - b*s, b*c + a*s), dim=-1)


class DSpark:
    def __init__(self, directory, device="cuda"):
        d = Path(directory)
        cfg = json.loads((d/"config.json").read_text())
        assert tuple(cfg["aux_hidden_state_layer_ids"]) == TAPS
        assert cfg["sample_from_anchor"] and cfg["mask_token_id"] == V-1
        self.w = load_file(str(d/"model.safetensors"), device=device)
        assert len(self.w) == 62
        self.device = device
        self.cache = [None] * 5
        self.length = 0

    def kv(self, x, pos, i):
        p = f"layers.{i}.self_attn."
        k, v = (F.linear(x, self.w[p+n+"_proj.weight"]).reshape(-1,16,64) for n in ("k","v"))
        return rope(rms(k,self.w[p+"k_norm.weight"]),pos), v

    def commit(self, taps):
        """taps [tokens,5,7168], including verifier positions < next anchor."""
        ctx = rms(F.linear(taps.to(torch.bfloat16).reshape(-1,5*H), self.w["fc.weight"]), self.w["hidden_norm.weight"])
        pos = torch.arange(self.length,self.length+len(ctx),device=self.device)
        for i in range(5):
            pair = self.kv(ctx,pos,i)
            if self.cache[i] is not None:
                pair = tuple(torch.cat((old,new)) for old,new in zip(self.cache[i],pair))
            self.cache[i] = tuple(t[-W:].contiguous() for t in pair)
        self.length += len(ctx)

    def backbone(self, embed, chain=()):
        """chain is a list of disposable per-block KV tuples, never verified context."""
        x = embed.to(torch.bfloat16)
        start = self.length + len(chain)*N
        pos = torch.arange(start,start+N,device=self.device)
        current = []
        for i in range(5):
            p = f"layers.{i}."
            w = lambda name: self.w[p+name+".weight"]
            z = rms(x,w("input_layernorm"))
            q = rope(rms(F.linear(z,w("self_attn.q_proj")).reshape(N,96,64),w("self_attn.q_norm")),pos)
            block = self.kv(z,pos,i)
            current.append(block)
            kv = ([self.cache[i]] if self.cache[i] is not None else []) + [b[i] for b in chain] + [block]
            k,v = (torch.cat(parts)[-(W+N):].repeat_interleave(6,dim=1) for parts in zip(*kv))
            keypos = torch.arange(start+N-len(k),start+N,device=self.device)
            valid = (keypos <= pos[:,None]) & (keypos > pos[:,None]-W)
            scores = torch.einsum("thd,shd->ths",q.float(),k.float()) / 8
            att = torch.einsum("ths,shd->thd",scores.masked_fill(~valid[:,None],-torch.inf).softmax(-1),v.float())
            att=att.to(z.dtype).reshape(N,-1)
            projected=F.linear(att,w("self_attn.o_proj"))
            if i==0: self.stages=[z,q,att,projected]
            x = x + projected
            z = rms(x,w("post_attention_layernorm"))
            mid = F.silu(F.linear(z,w("mlp.gate_proj"))) * F.linear(z,w("mlp.up_proj"))
            if i==0: self.stages.append(mid)
            x = x + F.linear(mid,w("mlp.down_proj"))
            if hasattr(self,"trace"): self.trace.append(x)
        return rms(x,self.w["norm.weight"]),current

    def finish(self, hidden, base_logits, anchor):
        logits, ids, conf = [], [], []
        prev = anchor
        for h,row in zip(hidden,base_logits):
            e = self.w["markov_head.markov_w1.weight"][prev]
            row = row.float() + F.linear(e,self.w["markov_head.markov_w2.weight"]).float()
            score = F.linear(torch.cat((h,e)), self.w["confidence_head.proj.weight"],self.w["confidence_head.proj.bias"])
            prev = row.argmax()
            ids.append(prev)
            logits.append(row)
            conf.append(score.float().sigmoid().squeeze())
        return torch.stack(logits),torch.stack(ids),torch.stack(conf)
