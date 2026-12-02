#!/usr/bin/env python3
"""Low-KL Q4_K-mixed Spine Builder for Kimi-K3.1-Pro (~36 GiB).

Imports GGUF serialization and quantization primitives from k31_spine_direct_to_gguf.py
without modifying it.

Key precision upgrades over uncalibrated RTN MXFP4-mixed (which measured KL=0.135 vs Q8):
  - Keeps token_embd, output, kda_f_a/f_b/beta, attn_kv_b (+160 MB, unlocks fast step-107
    Q8_0 latent replay at 8K+ context!), and moe_latent_down/moe_latent_up (critical MoE
    bottleneck projections) in near-lossless Q8_0.
  - Uses affine Q4_K (4.5 bpw, 6-bit scale + 6-bit min per 32 weights) instead of power-of-2
    RTN MXFP4 for all large attention & shared/dense FFN projections.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k31_spine_direct_to_gguf as base

GGML_Q4_K = 12


def q4k_mixed_type(x: base.Tensor, keep_gates_q8: bool = False) -> int:
    if x.virtual or x.out_type == base.GGML_F32:
        return x.out_type
    suffix = x.name.split(".")[-2]
    q8_suffixes = {
        "kda_f_a", "kda_f_b", "kda_beta",
        "attn_kv_b",          # +160 MB total: preserves fast Q8_0 8K+ latent replay kernel
        "moe_latent_down",    # critical MoE input bottleneck
        "moe_latent_up",      # critical MoE output projection back to residual stream
    }
    if keep_gates_q8:
        q8_suffixes |= {"kda_gate", "attn_gate"}
    if x.name in ("token_embd.weight", "output.weight") or suffix in q8_suffixes:
        return base.GGML_Q8_0
    return GGML_Q4_K


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--keep-gates-q8", action="store_true")
    p.add_argument("--budget-only", action="store_true")
    a = p.parse_args()

    cfg = json.loads((a.src / "config.json").read_text())
    inv = base.inventory(a.src)
    entries, layers = base.build_tensor_list(cfg, inv, "")
    ts = [base.Tensor(x.name, x.src, x.shape, x.dtype_src, q4k_mixed_type(x, a.keep_gates_q8)) for x in entries]
    group = base.index_layers(inv)
    expected = {i - 1 for i in cfg["text_config"]["dsa_config"]["dsa_layers"]}
    if set(group) != expected or any(len(v) != 5 for v in group.values()):
        raise ValueError("incomplete DSA index")

    total = sum(x.nbytes for x in ts if not x.virtual)
    idx = sum(inv[n]["nbytes"] for v in group.values() for _, n in v)
    print(json.dumps(dict(
        profile="q4k-mixed", keep_gates_q8=a.keep_gates_q8,
        spine_payload=total, index_payload=idx,
        combined_GiB=(total + idx) / 2**30,
        tensor_count=len(ts), virtual_count=sum(x.virtual for x in ts),
    )), flush=True)
    if a.budget_only:
        return
    if not a.out:
        p.error("--out required")
    idx_path = a.out.with_suffix(".k3ix.bin")
    if a.out.exists() or idx_path.exists():
        raise FileExistsError("choose new output paths")
    vocab = base.load_vocab(a.src)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        gguf = Path(tmp) / "model"
        side = Path(tmp) / "index"
        with gguf.open("wb") as f:
            start, end = base.write_header(f, cfg, ts, layers, vocab, "q4k-mixed", a.src)
            for x in ts:
                if not x.virtual:
                    base.write_plane(f, x, inv[x.src])
            real = f.tell()
            f.truncate(start + end)
        with side.open("wb") as f:
            base.write_indexer(f, inv, group)
        os.replace(side, idx_path)
        os.replace(gguf, a.out)
        print(json.dumps(dict(
            gguf_resident_file_bytes=real,
            k3ix_file_bytes=idx_path.stat().st_size,
            sparse_logical_bytes=start + end,
        )), flush=True)


if __name__ == "__main__":
    main()
