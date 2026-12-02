"""Direct HF shard converter. GGUF names, layout and tokenizer serialization adapted from the fork k3_spine_to_gguf.py."""
from pathlib import Path
from collections import defaultdict
import tempfile
import hashlib
import argparse, base64, json, os, struct, sys, time
import numpy as np

GGUF_MAGIC = 0x46554747
T_UINT32, T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64 = 4, 6, 7, 8, 9, 10
GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16, GGML_MXFP4 = 0, 1, 8, 30, 39
ALIGN = 32

def w_str(f, s):
    b = s if isinstance(s, (bytes, bytearray)) else s.encode("utf-8")
    f.write(struct.pack("<Q", len(b))); f.write(b)

def w_kv(f, key, vtype, value):
    w_str(f, key); f.write(struct.pack("<I", vtype))
    if vtype == T_UINT32: f.write(struct.pack("<I", value))
    elif vtype == T_UINT64: f.write(struct.pack("<Q", value))
    elif vtype == T_FLOAT32: f.write(struct.pack("<f", value))
    elif vtype == T_BOOL: f.write(struct.pack("<B", 1 if value else 0))
    elif vtype == T_STRING: w_str(f, value)
    else: raise ValueError(vtype)

def w_kv_array(f, key, elem_type, values):
    w_str(f, key); f.write(struct.pack("<I", T_ARRAY)); f.write(struct.pack("<I", elem_type)); f.write(struct.pack("<Q", len(values)))
    if elem_type == T_UINT32: f.write(np.asarray(values, dtype="<u4").tobytes())
    elif elem_type == T_STRING:
        for v in values: w_str(f, v)
    else: raise ValueError(elem_type)

def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)

def q8_0_bytes(x: np.ndarray) -> bytes:
    """x: float32 [rows, cols], cols % 32 == 0 -> Q8_0 blocks (f16 d, 32 x int8) row-major."""
    blocks = x.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.rint(blocks * inv[:, None]).clip(-128, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

class Tensor:
    def __init__(self, name, src, shape, dtype_src, out_type, transform=None):
        self.name, self.src, self.shape, self.dtype_src, self.out_type, self.transform = name, src, tuple(shape), dtype_src, out_type, transform
        n = int(np.prod(self.shape))
        if out_type == GGML_Q8_0:
            assert self.shape[-1] % 32 == 0, (name, shape)
            self.nbytes = n // 32 * 34
        elif out_type == GGML_F32: self.nbytes = n * 4
        elif out_type == GGML_BF16: self.nbytes = n * 2
        elif out_type == GGML_MXFP4:
            assert self.shape[-1] % 32 == 0, (name, shape); self.nbytes = n // 32 * 17
        elif out_type == 12:
            assert self.shape[-1] % 256 == 0
            self.nbytes = n // 256 * 144
        else: raise ValueError(out_type)
        self.virtual = src is None

def build_tensor_list(cfg, inv, src_dir):
    t = cfg["text_config"]; L = t["num_hidden_layers"]
    full = set(i - 1 for i in t["linear_attn_config"]["full_attn_layers"])  # 1-indexed in config
    hf = "language_model.model."
    tensors = []
    def add(gname, hname, out_type, transform=None):
        meta = inv[hname]
        shape = meta["shape"]
        if hname.endswith("_res_proj.weight") or hname.endswith("res_proj.weight"):
            shape = [shape[-1]]  # [1, 7168] -> [7168]
        tensors.append(Tensor(gname, os.path.join(src_dir, hname), shape, meta["dtype"], out_type, transform))
    add("token_embd.weight", hf + "embed_tokens.weight", GGML_Q8_0)
    add("output_norm.weight", hf + "norm.weight", GGML_F32)
    add("output_res_norm.weight", hf + "output_attn_res_norm.weight", GGML_F32)
    add("output_res_proj.weight", hf + "output_attn_res_proj.weight", GGML_F32)
    add("output.weight", "language_model.lm_head.weight", GGML_Q8_0)
    layer_types = []
    for l in range(L):
        p = f"{hf}layers.{l}."; b = f"blk.{l}."
        add(b + "attn_norm.weight", p + "input_layernorm.weight", GGML_F32)
        add(b + "ffn_norm.weight", p + "post_attention_layernorm.weight", GGML_F32)
        add(b + "res_attn_norm.weight", p + "self_attention_res_norm.weight", GGML_F32)
        add(b + "res_attn_proj.weight", p + "self_attention_res_proj.weight", GGML_F32)
        add(b + "res_ffn_norm.weight", p + "mlp_res_norm.weight", GGML_F32)
        add(b + "res_ffn_proj.weight", p + "mlp_res_proj.weight", GGML_F32)
        if l in full:
            layer_types.append(1)
            add(b + "attn_q_a.weight", p + "self_attn.q_a_proj.weight", GGML_Q8_0)
            add(b + "attn_q_a_norm.weight", p + "self_attn.q_a_layernorm.weight", GGML_F32)
            add(b + "attn_q_b.weight", p + "self_attn.q_b_proj.weight", GGML_Q8_0)
            add(b + "attn_kv_a_mqa.weight", p + "self_attn.kv_a_proj_with_mqa.weight", GGML_Q8_0)
            add(b + "attn_kv_a_norm.weight", p + "self_attn.kv_a_layernorm.weight", GGML_F32)
            add(b + "attn_kv_b.weight", p + "self_attn.kv_b_proj.weight", GGML_Q8_0)   # [96*(128+128), 512], head-major
            add(b + "attn_gate.weight", p + "self_attn.g_proj.weight", GGML_Q8_0)
            add(b + "attn_output.weight", p + "self_attn.o_proj.weight", GGML_Q8_0)
        else:
            layer_types.append(0)
            add(b + "kda_q.weight", p + "self_attn.q_proj.weight", GGML_Q8_0)
            add(b + "kda_k.weight", p + "self_attn.k_proj.weight", GGML_Q8_0)
            add(b + "kda_v.weight", p + "self_attn.v_proj.weight", GGML_Q8_0)
            add(b + "kda_q_conv.weight", p + "self_attn.q_conv1d.weight", GGML_F32)
            add(b + "kda_k_conv.weight", p + "self_attn.k_conv1d.weight", GGML_F32)
            add(b + "kda_v_conv.weight", p + "self_attn.v_conv1d.weight", GGML_F32)
            add(b + "kda_f_a.weight", p + "self_attn.f_a_proj.weight", GGML_Q8_0)
            add(b + "kda_f_b.weight", p + "self_attn.f_b_proj.weight", GGML_Q8_0)
            add(b + "kda_beta.weight", p + "self_attn.b_proj.weight", GGML_Q8_0)
            add(b + "kda_gate.weight", p + "self_attn.g_proj.weight", GGML_Q8_0)
            add(b + "kda_a_log.weight", p + "self_attn.A_log", GGML_F32)
            add(b + "kda_dt_bias.weight", p + "self_attn.dt_bias", GGML_F32)
            add(b + "kda_o_norm.weight", p + "self_attn.o_norm.weight", GGML_F32)
            add(b + "kda_output.weight", p + "self_attn.o_proj.weight", GGML_Q8_0)
        if l < t["first_k_dense_replace"]:
            add(b + "ffn_gate.weight", p + "mlp.gate_proj.weight", GGML_Q8_0)
            add(b + "ffn_up.weight", p + "mlp.up_proj.weight", GGML_Q8_0)
            add(b + "ffn_down.weight", p + "mlp.down_proj.weight", GGML_Q8_0)
        else:
            m = p + "block_sparse_moe."
            add(b + "ffn_gate_inp.weight", m + "gate.weight", GGML_F32)   # ds4 router kernels read F32
            add(b + "exp_probs_b.bias", m + "gate.e_score_correction_bias", GGML_F32)
            add(b + "moe_latent_down.weight", m + "routed_expert_down_proj.weight", GGML_Q8_0)
            add(b + "moe_latent_norm.weight", m + "routed_expert_norm.weight", GGML_F32)
            add(b + "moe_latent_up.weight", m + "routed_expert_up_proj.weight", GGML_Q8_0)
            add(b + "ffn_gate_shexp.weight", m + "shared_experts.gate_proj.weight", GGML_Q8_0)
            add(b + "ffn_up_shexp.weight", m + "shared_experts.up_proj.weight", GGML_Q8_0)
            add(b + "ffn_down_shexp.weight", m + "shared_experts.down_proj.weight", GGML_Q8_0)
    # Routed experts: declared in GGUF block_mxfp4 layout ([experts, rows, cols], 17 bytes per 32) but with no data in
    # the file; ds4's K3 expert source serves these offsets from the deltafin raw-v1 files (planes -> blocks on the fly).
    E, FF, LAT = t["num_experts"], t["moe_intermediate_size"], t["routed_expert_hidden_size"]
    for l in range(t["first_k_dense_replace"], L):
        b = f"blk.{l}."
        tensors.append(Tensor(b + "ffn_gate_exps.weight", None, (E, FF, LAT), None, GGML_MXFP4))
        tensors.append(Tensor(b + "ffn_up_exps.weight", None, (E, FF, LAT), None, GGML_MXFP4))
        tensors.append(Tensor(b + "ffn_down_exps.weight", None, (E, LAT, FF), None, GGML_MXFP4))
    return tensors, layer_types

def load_vocab(meta_dir):
    toks = {}
    with open(os.path.join(meta_dir, "tiktoken.model"), "rb") as f:
        for line in f:
            if not line.strip(): continue
            b64, rank = line.split(); toks[int(rank)] = base64.b64decode(b64)
    base = len(toks); assert base == 163584 and set(toks) == set(range(base))
    cfg = json.load(open(os.path.join(meta_dir, "tokenizer_config.json")))
    added = {int(k): v["content"] for k, v in cfg.get("added_tokens_decoder", {}).items()}
    vocab = [toks[i] for i in range(base)]
    for i in range(base, base + 256):
        vocab.append(added.get(i, f"<|reserved_token_{i}|>").encode("utf-8"))
    return vocab

def write_header(f,cfg,tensors,layer_types,vocab,profile,src):
    t=cfg["text_config"]
    kv = [
        ("general.architecture", T_STRING, "kimi-k3"), ("general.name", T_STRING, "Kimi K3.1 Pro "+profile),
        ("general.file_type", T_UINT32, 7 if profile=="q8" else 1024),
        ("kimi-k3.block_count", T_UINT32, t["num_hidden_layers"]),
        ("kimi-k3.context_length", T_UINT64, t["max_position_embeddings"]),
        ("kimi-k3.embedding_length", T_UINT32, t["hidden_size"]),
        ("kimi-k3.vocab_size", T_UINT32, t["vocab_size"] if "vocab_size" in t else 163840),
        ("kimi-k3.feed_forward_length", T_UINT32, t["intermediate_size"]),
        ("kimi-k3.expert_feed_forward_length", T_UINT32, t["moe_intermediate_size"]),
        ("kimi-k3.expert_count", T_UINT32, t["num_experts"]),
        ("kimi-k3.expert_used_count", T_UINT32, t["num_experts_per_token"]),
        ("kimi-k3.expert_shared_count", T_UINT32, t["num_shared_experts"]),
        ("kimi-k3.expert_shared_feed_forward_length", T_UINT32, 6144),
        ("kimi-k3.routed_latent_length", T_UINT32, t["routed_expert_hidden_size"]),
        ("kimi-k3.leading_dense_block_count", T_UINT32, t["first_k_dense_replace"]),
        ("kimi-k3.expert_weights_scale", T_FLOAT32, float(t["routed_scaling_factor"])),
        ("kimi-k3.expert_weights_norm", T_BOOL, bool(t["moe_renormalize"])),
        ("kimi-k3.attention.head_count", T_UINT32, t["num_attention_heads"]),
        ("kimi-k3.attention.key_length", T_UINT32, t["qk_nope_head_dim"] + t["qk_rope_head_dim"]),
        ("kimi-k3.attention.value_length", T_UINT32, 128),
        ("kimi-k3.attention.nope_dimension_count", T_UINT32, t["qk_nope_head_dim"]),
        ("kimi-k3.attention.rope_dimension_count", T_UINT32, t["qk_rope_head_dim"]),
        ("kimi-k3.attention.rope_applied", T_BOOL, False),
        ("kimi-k3.attention.q_lora_rank", T_UINT32, t["q_lora_rank"]),
        ("kimi-k3.attention.kv_lora_rank", T_UINT32, t["kv_lora_rank"]),
        ("kimi-k3.attention.layer_norm_rms_epsilon", T_FLOAT32, float(t["rms_norm_eps"])),
        ("kimi-k3.linear_attention.head_count", T_UINT32, t["num_attention_heads"]),
        ("kimi-k3.linear_attention.head_dimension", T_UINT32, t["linear_attn_config"]["head_dim"]),
        ("kimi-k3.linear_attention.conv_kernel", T_UINT32, 4),
        ("kimi-k3.linear_attention.gate_lower_bound", T_FLOAT32, float(t["linear_attn_config"]["gate_lower_bound"])),
        ("kimi-k3.residual.block_size", T_UINT32, t["attn_res_block_size"]),
        ("kimi-k3.activation.situ_beta", T_FLOAT32, float(t["activation_situ_beta"])),
        ("kimi-k3.activation.situ_linear_beta", T_FLOAT32, float(t["activation_situ_linear_beta"])),
        ("kimi-k3.experts.source", T_STRING, "deltafin-raw-v1"),
        ("kimi-k3.experts.primary_dir", T_STRING, str(src)),
        ("kimi-k3.experts.dir_b", T_STRING, ""),
        ("kimi-k3.experts.file_bytes", T_UINT64, 17547264),
        ("tokenizer.ggml.model", T_STRING, "kimi-k3-tiktoken"),
        ("tokenizer.ggml.bos_token_id", T_UINT32, cfg["bos_token_id"]),
        ("tokenizer.ggml.eos_token_id", T_UINT32, cfg["eos_token_id"]),
        ("tokenizer.ggml.padding_token_id", T_UINT32, cfg["pad_token_id"]),
    ]

    f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kv) + 2))
    for key, vt, val in kv: w_kv(f, key, vt, val)
    w_kv_array(f, "kimi-k3.layer_types", T_UINT32, layer_types)
    w_kv_array(f, "tokenizer.ggml.tokens", T_STRING, vocab)
    offset = 0
    for x in tensors:
        w_str(f, x.name); dims = list(reversed(x.shape))
        f.write(struct.pack("<I", len(dims)))
        for d in dims: f.write(struct.pack("<Q", d))
        f.write(struct.pack("<I", x.out_type)); f.write(struct.pack("<Q", offset))
        offset += (x.nbytes + ALIGN - 1) // ALIGN * ALIGN
    pos = f.tell(); pad = (ALIGN - pos % ALIGN) % ALIGN; f.write(b"\0" * pad)
    data_start = f.tell()
    return data_start, offset

def mixed_type(x, fit):
    if x.virtual or x.out_type==GGML_F32:
        return x.out_type
    suffix=x.name.split(".")[-2]
    if x.name in ("token_embd.weight","output.weight") or suffix in {"kda_f_a","kda_f_b","kda_beta"} or (not fit and suffix in {"kda_gate","attn_gate"}):
        return GGML_Q8_0
    # Use affine Q4_K for the dense FFN and MXFP4 for the remaining large matrices.
    return 12 if suffix in ("ffn_gate","ffn_up","ffn_down") else GGML_MXFP4


def inventory(src, headers=None):
    index=json.loads((src/"model.safetensors.index.json").read_text())["weight_map"]
    shards=defaultdict(set)
    for name,shard in index.items():
        if name.startswith("language_model.") and ".experts." not in name:
            shards[shard].add(name)
    inv={}
    for shard,names in shards.items():
        if headers:
            hdr=json.loads((headers/("b-"+shard+".json")).read_text())
            offset=0
        else:
            with (src/shard).open("rb") as f:
                length=struct.unpack("<Q",f.read(8))[0]
                if length>64<<20: raise ValueError(shard)
                hdr=json.loads(f.read(length))
                offset=length+8
        for name in names:
            v=hdr[name]
            a,b=v["data_offsets"]
            itemsize={"BF16":2,"F32":4}[v["dtype"]]
            if b-a!=int(np.prod(v["shape"]))*itemsize: raise ValueError(name)
            inv[name]=dict(v,path=src/shard,start=offset+a,nbytes=b-a)
    return inv


def plan(cfg,inv,profile,fit=False):
    entries,layers=build_tensor_list(cfg,inv,"")
    if profile=="mxfp4-mixed":
        entries=[Tensor(x.name,x.src,x.shape,x.dtype_src,mixed_type(x,fit)) for x in entries]
    return entries,layers


def quantize(x,kind):
    if kind==GGML_F32: return x.astype("<f4",copy=False).tobytes()
    if kind==GGML_Q8_0: return q8_0_bytes(x)
    if kind==GGML_MXFP4:
        b=x.reshape(-1,32)
        a=np.abs(b)
        # Standard E2M1 values, GGML half-block nibble ordering.
        exp=np.clip(np.floor(np.log2(np.maximum(a.max(1),np.finfo("f").tiny)))-2,-127,127).astype("i2")
        norm=np.ldexp(a,-exp[:,None])
        levels=np.searchsorted([.25,.75,1.25,1.75,2.5,3.5,5.],norm).astype("u1")
        levels |= np.signbit(b).astype("u1")<<3
        return np.column_stack(((exp+127).astype("u1"),levels[:,:16] | (levels[:,16:]<<4))).tobytes()
    if kind!=12: raise ValueError(kind)
    # Affine min/max within each 32, six-bit scales and minima in each 256.
    b=x.reshape(-1,8,32)
    mins=np.maximum(0,-b.min(-1))
    scales=(np.maximum(0,b.max(-1))+mins)/15
    d=(scales.max(1)/63).astype("<f2")
    m=(mins.max(1)/63).astype("<f2")
    def codes(v,unit):
        return np.rint(v/np.where(unit>0,unit,1)[:,None]).clip(0,63).astype("u1")
    sc,mi=codes(scales,d),codes(mins,m)
    ds=sc*d.astype("f")[:,None]
    q=np.rint((b+(mi*m.astype("f")[:,None])[:,:,None])/np.where(ds>0,ds,1)[:,:,None]).clip(0,15).astype("u1")
    hdr=np.concatenate((sc[:,:4]|((sc[:,4:]>>4)<<6),mi[:,:4]|((mi[:,4:]>>4)<<6),(sc[:,4:]&15)|((mi[:,4:]&15)<<4)),axis=1)
    packed=(q[:,::2]|(q[:,1::2]<<4)).reshape(-1,128)
    return np.column_stack((d.view("u1").reshape(-1,2),m.view("u1").reshape(-1,2),hdr,packed)).tobytes()


def chunks(meta,size):
    with meta["path"].open("rb") as f:
        f.seek(meta["start"])
        left=meta["nbytes"]
        while left:
            n=min(size,left)
            raw=f.read(n)
            if len(raw)!=n: raise IOError(f"short shard read at {f.tell()} in {f.name}")
            yield raw
            left-=n


def write_plane(f,x,meta):
    width=2 if x.dtype_src=="BF16" else 4
    offset=f.tell()
    for raw in chunks(meta,1<<22):
        vals=bf16_to_f32(np.frombuffer(raw,"<u2")) if width==2 else np.frombuffer(raw,"<f4")
        f.write(quantize(vals,x.out_type))
    if f.tell()-offset!=x.nbytes: raise ValueError(x.name)
    f.write(bytes(-f.tell()%ALIGN))


def index_layers(inv):
    grouped=defaultdict(list)
    for name in inv:
        if ".indexer." in name:
            layer=int(name.split(".layers.")[1].split(".")[0])
            grouped[layer].append((name.split(".indexer.")[1],name))
    return grouped


def write_indexer(f,inv,grouped):
    f.write(b"K3IX"+struct.pack("<II",1,len(grouped)))
    for layer,planes in sorted(grouped.items()):
        f.write(struct.pack("<II",layer,len(planes)))
        for suffix,name in sorted(planes):
            m=inv[name]; label=suffix.encode(); shape=m["shape"]
            f.write(struct.pack("<I",len(label))+label+struct.pack("<II",{"F32":0,"BF16":1}[m["dtype"]],len(shape)))
            f.write(struct.pack("<"+"Q"*len(shape),*shape)+struct.pack("<Q",m["nbytes"]))
            for raw in chunks(m,1<<22): f.write(raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src",type=Path,required=True)
    p.add_argument("--out",type=Path,help="new GGUF path; sibling .k3ix.bin holds the index")
    p.add_argument("--profile",choices=["q8","mxfp4-mixed"],required=True)
    p.add_argument("--budget-only",action="store_true")
    p.add_argument("--headers",type=Path,help="budget only, b-<shard>.json header snapshots")
    p.add_argument("--fit-32",action="store_true",help="also quantize the large attention output gates; retains small gates and F32 routers")
    a=p.parse_args()
    if a.fit_32 and a.profile!="mxfp4-mixed": p.error("--fit-32 requires mxfp4-mixed")
    if a.headers and not a.budget_only: p.error("--headers requires --budget-only")
    cfg=json.loads((a.src/"config.json").read_text())
    inv=inventory(a.src,a.headers)
    ts,layers=plan(cfg,inv,a.profile,a.fit_32)
    group=index_layers(inv)
    expected={i-1 for i in cfg["text_config"]["dsa_config"]["dsa_layers"]}
    if set(group)!=expected or any(len(v)!=5 for v in group.values()): raise ValueError("incomplete DSA index")
    total=sum(x.nbytes for x in ts if not x.virtual)
    idx=sum(inv[n]["nbytes"] for v in group.values() for _,n in v)
    print(json.dumps(dict(profile=a.profile,fit_32=a.fit_32,spine_payload=total,index_payload=idx,combined_GiB=(total+idx)/2**30,
                          tensor_count=len(ts),virtual_count=sum(x.virtual for x in ts))),flush=True)
    if a.budget_only: return
    if not a.out: p.error("--out required")
    idx_path=a.out.with_suffix(".k3ix.bin")
    if a.out.exists() or idx_path.exists(): raise FileExistsError("choose new output paths")
    vocab=load_vocab(a.src)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        gguf=Path(tmp)/"model"; side=Path(tmp)/"index"
        with gguf.open("wb") as f:
            start,end=write_header(f,cfg,ts,layers,vocab,a.profile,a.src)
            for x in ts:
                if not x.virtual: write_plane(f,x,inv[x.src])
            real=f.tell()
            f.truncate(start+end)
        with side.open("wb") as f: write_indexer(f,inv,group)
        # Publish the sidecar first; the GGUF is the completion marker.
        os.replace(side,idx_path); os.replace(gguf,a.out)
        print(json.dumps(dict(gguf_resident_file_bytes=real,k3ix_file_bytes=idx_path.stat().st_size,sparse_logical_bytes=start+end)))


if __name__=="__main__": main()
