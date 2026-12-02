"""Build a real K3-shape single-plane GGUF and independently dequantize with gguf-py."""
import argparse
import io
import json
import tempfile
from pathlib import Path
import numpy as np
import gguf
from k31_spine_direct_to_gguf import Tensor, quantize, write_header, write_plane, write_indexer, bf16_to_f32


def main():
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path); a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    rng=np.random.default_rng(34)
    shape=(3584,7168)  # full routed-expert down-projection in the resident spine
    src=rng.normal(0,.03,shape).astype("f")
    vec=rng.normal(size=shape[1]).astype("f")
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        shard=directory/"fixture.safetensors"
        name="language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight"
        raw=((src.view("u4")+32767+((src.view("u4")>>16)&1))>>16).astype("<u2")
        indexname="language_model.model.layers.3.self_attn.indexer.k_norm.bias"
        indexraw=np.arange(128,dtype="<f4")
        names={name:dict(dtype="BF16",shape=shape,data_offsets=[0,raw.nbytes]),indexname:dict(dtype="F32",shape=[128],data_offsets=[raw.nbytes,raw.nbytes+512])}
        header=json.dumps(names).encode(); header+=b" "*(-len(header)%8)
        with shard.open("wb") as f:
            f.write(len(header).to_bytes(8,"little")+header); raw.tofile(f); indexraw.tofile(f)
        from k31_spine_direct_to_gguf import inventory
        (directory/"model.safetensors.index.json").write_text(json.dumps({"weight_map":dict.fromkeys(names,shard.name)}))
        inv=inventory(directory)
        buf=io.BytesIO(); write_indexer(buf,inv,{3:[("k_norm.bias",indexname)]})
        import struct
        kname=b"k_norm.bias"
        assert buf.getvalue()==b"K3IX"+struct.pack("<IIIII",1,1,3,1,len(kname))+kname+struct.pack("<IIQQ",0,1,128,512)+indexraw.tobytes()
        source=bf16_to_f32(raw)
        for kind in (30,8,12,39):
            if kind==30: recovered=source
            else:
                x=Tensor("blk.1.moe_latent_down.weight",name,shape,"BF16",kind)
                path=directory/"test.gguf"
                with path.open("wb") as f:
                    origin,extent=write_header(f,cfg,[x],[0],["fixture"],"test",directory)
                    write_plane(f,x,inv[name])
                    assert f.tell()==origin+extent
                reader=gguf.GGUFReader(str(path))
                t=reader.tensors[0]
                assert list(t.shape)==list(reversed(shape)) and t.n_bytes==x.nbytes and t.tensor_type==kind
                recovered=gguf.dequantize(t.data,t.tensor_type).reshape(shape)
            def rel(x,y): return float(np.linalg.norm(x-y)/np.linalg.norm(x))
            ratio=rel(src,recovered)
            mv_error=rel(src@vec,recovered@vec)
            print(json.dumps(dict(type=kind,shape=shape,sqnr_db=-20*np.log10(ratio),matvec_relative_l2=mv_error)),flush=True)
            bound={30:.003,8:.009,12:.14,39:.20}[kind]
            assert ratio<bound and mv_error<bound
        assert quantize(np.zeros(256,dtype="f"),39)[1:17]==bytes(16)
        print("PASS")
if __name__=="__main__": main()
