#!/usr/bin/env python3
"""Evaluate quantized FK3Q-v2 shards against exact MXFP4 dequant on strictly held-out real K3.1 activations.

Uses tokens where (idx % holdout_mod == 0) from calib_latents/L{layer}_x.f32 (strictly disjoint from
quantize_k31_to_fk3q.py calibration tokens where idx % holdout_mod != 0).
"""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F

from fk3q_core import (
    CODEBOOKS, FF, LATENT, MXFP4_EXP_BYTES,
    apply_block_hadamard_cols, apply_block_hadamard_rows, dequant_mxfp4,
    hadamard_matrix, situ_activation,
)
from pack_and_verify_fk3q import FK3Q_BYTES

NUM_EXPERTS = 896
GROUP_SIZE = 32


@torch.no_grad()
def unpack_2bit_v4(buf: bytes, rows: int, cols: int, device: str) -> torch.Tensor:
    words = torch.frombuffer(bytearray(buf), dtype=torch.int32).to(device).to(torch.int64).reshape(-1, 1)
    shifts = torch.arange(0, 32, 2, device=device, dtype=torch.int64).view(1, 16)
    return ((words >> shifts) & 3).reshape(rows, cols)


@torch.no_grad()
def unpack_3bit_v4(buf: bytes, rows: int, cols: int, device: str) -> torch.Tensor:
    nhg = cols // 32
    planes = torch.frombuffer(bytearray(buf), dtype=torch.int32).to(device).to(torch.int64) & 0xFFFFFFFF
    planes = planes.reshape(rows, 3, nhg)
    u0, u1, u2 = planes[:, 0, :], planes[:, 1, :], planes[:, 2, :]
    c0 = u0 & 0xFFFFFF
    c1 = (u0 >> 24) | ((u1 & 0xFFFF) << 8)
    c2 = (u1 >> 16) | ((u2 & 0xFF) << 16)
    c3 = u2 >> 8
    ch = torch.stack([c0, c1, c2, c3], dim=-1).unsqueeze(-1)  # [rows, nhg, 4, 1]
    shifts = torch.arange(0, 24, 3, device=device, dtype=torch.int64).view(1, 1, 1, 8)
    return ((ch >> shifts) & 7).reshape(rows, cols)


@torch.no_grad()
def decode_ue4m4(codes_u8: torch.Tensor) -> torch.Tensor:
    e_d = (codes_u8.to(torch.int32) >> 4)
    m_d = (codes_u8.to(torch.int32) & 15)
    val_sub = m_d.float() * 3.814697265625e-6
    val_norm = torch.exp2((e_d - 15).float()) * (1.0 + m_d.float() * 0.0625)
    return torch.where(e_d == 0, val_sub, val_norm)


@torch.no_grad()
def unpack_fk3q_v2_expert(blob: bytes, cb4: torch.Tensor, cb8: torch.Tensor, device: str):
    """Unpack 10,665,984 B FK3Q-v2 blob -> (w1_h, w3_h, w2_h) in rotated/permuted basis."""
    assert len(blob) == FK3Q_BYTES
    # Layout:
    # w1_2bit: FF * LATENT // 4 = 2,752,512; w1_sc: FF * (LATENT // 32) = 344,064
    # w3_2bit: 2,752,512; w3_sc: 344,064
    # w2_3bit: LATENT * FF * 3 // 8 = 4,128,768; w2_sc: LATENT * (FF // 32) = 344,064
    o = 0
    w1_p = blob[o : o + 2752512]; o += 2752512
    w1_s = blob[o : o + 344064];  o += 344064
    w3_p = blob[o : o + 2752512]; o += 2752512
    w3_s = blob[o : o + 344064];  o += 344064
    w2_p = blob[o : o + 4128768]; o += 4128768
    w2_s = blob[o : o + 344064];  o += 344064
    assert o == FK3Q_BYTES

    i1 = unpack_2bit_v4(w1_p, FF, LATENT, device)
    s1 = decode_ue4m4(torch.frombuffer(bytearray(w1_s), dtype=torch.uint8).to(device).view(FF, LATENT // GROUP_SIZE))
    w1_h = cb4[i1.long()] * s1.repeat_interleave(GROUP_SIZE, dim=1)

    i3 = unpack_2bit_v4(w3_p, FF, LATENT, device)
    s3 = decode_ue4m4(torch.frombuffer(bytearray(w3_s), dtype=torch.uint8).to(device).view(FF, LATENT // GROUP_SIZE))
    w3_h = cb4[i3.long()] * s3.repeat_interleave(GROUP_SIZE, dim=1)

    i2 = unpack_3bit_v4(w2_p, LATENT, FF, device)
    s2 = decode_ue4m4(torch.frombuffer(bytearray(w2_s), dtype=torch.uint8).to(device).view(LATENT, FF // GROUP_SIZE))
    w2_h = cb8[i2.long()] * s2.repeat_interleave(GROUP_SIZE, dim=1)
    return w1_h, w3_h, w2_h


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--latent-dir", default="/work/runs/k31/calib_latents")
    ap.add_argument("--fk3q-dir", default="/work/runs/k31/fk3q")
    ap.add_argument("--layers", default="1,23,45,92")
    ap.add_argument("--experts-per-layer", type=int, default=64)
    ap.add_argument("--holdout-mod", type=int, default=10)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    device = "cuda"
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    H128 = hadamard_matrix(128, device)
    cb4 = torch.tensor(CODEBOOKS["lloyd4"], device=device)
    cb8 = torch.tensor(CODEBOOKS["lloyd8"], device=device)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    summary = {"layers": {}}

    for L in layers:
        x_path = os.path.join(args.latent_dir, f"L{L}_x.f32")
        arr = np.fromfile(x_path, dtype=np.float32).reshape(-1, LATENT)
        val_arr = arr[(np.arange(arr.shape[0]) % args.holdout_mod) == 0]
        if val_arr.shape[0] > 1024:
            val_arr = val_arr[:1024]
        X_val = torch.from_numpy(val_arr.copy()).to(device)
        X_val_h = apply_block_hadamard_cols(X_val, H128)

        fk3q_shard = os.path.join(args.fk3q_dir, f"layer_{L:02d}.fk3q")
        step = max(1, NUM_EXPERTS // args.experts_per_layer)
        e_list = list(range(0, NUM_EXPERTS, step))[: args.experts_per_layer]

        hdr_cache = {}
        cos_list, sqnr_list, rel_list = [], [], []
        with open(fk3q_shard, "rb") as qf:
            for e in e_list:
                prefix = f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
                k0 = prefix + "w1.weight_packed"
                sh = wm[k0]
                if sh not in hdr_cache:
                    f = open(os.path.join(args.model_dir, sh), "rb")
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                    hdr_cache[sh] = (f, 8 + hlen, hdr)
                f, base, hdr = hdr_cache[sh]
                f.seek(base + hdr[k0]["data_offsets"][0])
                mblob = f.read(MXFP4_EXP_BYTES)
                def sl(a, b): return torch.frombuffer(bytearray(mblob[a:b]), dtype=torch.uint8)
                w1 = dequant_mxfp4(sl(0, 5505024), sl(5505024, 5849088), FF, LATENT, device)
                w2 = dequant_mxfp4(sl(5849088, 11354112), sl(11354112, 11698176), LATENT, FF, device)
                w3 = dequant_mxfp4(sl(11698176, 17203200), sl(17203200, 17547264), FF, LATENT, device)
                y_ref = F.linear(situ_activation(F.linear(X_val, w1), F.linear(X_val, w3)), w2)

                qf.seek(e * FK3Q_BYTES)
                qblob = qf.read(FK3Q_BYTES)
                w1_h, w3_h, w2_h = unpack_fk3q_v2_expert(qblob, cb4, cb8, device)
                y_q_h = F.linear(situ_activation(F.linear(X_val_h, w1_h), F.linear(X_val_h, w3_h)), w2_h)
                # Inverse FWHT-128 on output rows (H128 is symmetric orthogonal -> same apply_block_hadamard_cols!)
                y_q = apply_block_hadamard_cols(y_q_h, H128)

                diff = y_ref - y_q
                rel = (diff.norm() / y_ref.norm().clamp(min=1e-12)).item()
                sqnr = -20.0 * math.log10(max(rel, 1e-12))
                cos = F.cosine_similarity(y_ref.reshape(-1), y_q.reshape(-1), dim=0).item()
                cos_list.append(cos)
                sqnr_list.append(sqnr)
                rel_list.append(rel * 100.0)
        for f, _, _ in hdr_cache.values():
            f.close()

        rec = {
            "n_val_tokens": int(X_val.shape[0]),
            "n_experts_eval": len(e_list),
            "cos_mean": float(np.mean(cos_list)),
            "cos_min": float(np.min(cos_list)),
            "sqnr_db_mean": float(np.mean(sqnr_list)),
            "sqnr_db_min": float(np.min(sqnr_list)),
            "rel_err_pct_mean": float(np.mean(rel_list)),
        }
        summary["layers"][f"L{L}"] = rec
        print(
            f"[L{L:02d}] N_val={rec['n_val_tokens']} ({rec['n_experts_eval']} exp): "
            f"Cos={rec['cos_mean']:.5f} (min {rec['cos_min']:.5f}) | "
            f"SQNR={rec['sqnr_db_mean']:.2f} dB (min {rec['sqnr_db_min']:.2f} dB) | "
            f"RelErr={rec['rel_err_pct_mean']:.2f}%",
            flush=True,
        )

    all_cos = [v["cos_mean"] for v in summary["layers"].values()]
    all_sqnr = [v["sqnr_db_mean"] for v in summary["layers"].values()]
    summary["overall_cos_mean"] = float(np.mean(all_cos))
    summary["overall_sqnr_db_mean"] = float(np.mean(all_sqnr))
    print(f"=== OVERALL ({len(layers)} layers): Cos={summary['overall_cos_mean']:.5f}, SQNR={summary['overall_sqnr_db_mean']:.2f} dB ===", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
