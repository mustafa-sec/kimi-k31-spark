#!/usr/bin/env python3
"""Research Study — FK3Q-v3 Layer-Adaptive Bit-Allocation Pareto Frontier.

Tests exact asymmetric bit-width configurations on real Kimi-K3.1-Pro experts across depth
(L12, L23, L45, L92) using strictly disjoint held-out real routed activations (N_val=1024):
  - FK3Q-v2  (2/2/3-bit, g=32 UE4M4 + neuron-perm): 10.67 MB/exp (2.58 bpw, 1.65x vs MXFP4)
  - FK3Q-222 (2/2/2-bit, g=32 UE4M4 + neuron-perm):  9.29 MB/exp (2.25 bpw, 1.89x vs MXFP4)
  - FK3Q-153 (1.58/1.58/3-bit ternary + 3-bit w2):   9.52 MB/exp (2.30 bpw, 1.84x vs MXFP4)
  - FK3Q-333 (3/3/3-bit, g=32 UE4M4 + neuron-perm): 13.42 MB/exp (3.25 bpw, 1.31x vs MXFP4)
  - Plus optional quantized-prefix latent comparison (--alt-latent-dir).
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
from quantize_k31_to_fk3q import (
    cholesky_hinv, cholesky_hinv_batched, gptq_batched_precomputed_hinv,
    gptq_bmm_per_expert, load_layer_latents,
)

# Exact Gaussian-optimal 3-level symmetric ternary & 16-level (4-bit) Lloyd-Max codebooks (unit variance)
CB_TERNARY = [-1.2247449, 0.0, 1.2247449]
CB_LLOYD16 = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326,
]

CONFIGS = [
    ("FK3Q-222 (2/2/2b, 9.29 MB)",  "lloyd4",  "lloyd4",   9_289_728, 2.250),
    ("FK3Q-153 (1.6/1.6/3b, 9.57 MB)", "ternary", "lloyd8", 9_568_256, 2.317),
    ("FK3Q-v2  (2/2/3b, 10.67 MB)", "lloyd4",  "lloyd8",  10_665_984, 2.583),
    ("FK3Q-224 (2/2/4b, 12.04 MB)", "lloyd4",  "lloyd16", 12_042_240, 2.917),
    ("FK3Q-333 (3/3/3b, 13.42 MB)", "lloyd8",  "lloyd8",  13_418_496, 3.250),
]


@torch.no_grad()
def eval_config_on_experts(w1s, w3s, w2s, X_cal_h, Hinv_in, X_val, X_val_h, H128, cb13, cb2, percdamp=0.05):
    B = len(w1s)
    w13_stack = torch.cat(
        [apply_block_hadamard_cols(w, H128) for w in w1s]
        + [apply_block_hadamard_cols(w, H128) for w in w3s],
        dim=0,
    )
    Q13, _, _ = gptq_batched_precomputed_hinv(w13_stack, Hinv_in, cb13, groupsize=32)
    N = X_cal_h.shape[0]
    H_mid_all = torch.empty((B, FF, FF), dtype=torch.float32, device=X_cal_h.device)
    w2_stack = torch.empty((B, LATENT, FF), dtype=torch.float32, device=X_cal_h.device)
    perms = []
    for b in range(B):
        q1 = Q13[b * FF : (b + 1) * FF]
        q3 = Q13[(B + b) * FF : (B + b + 1) * FF]
        M_q = situ_activation(F.linear(X_cal_h, q1), F.linear(X_cal_h, q3))
        H_mid = (2.0 / N) * (M_q.t() @ M_q)
        perm = torch.argsort(torch.diag(H_mid), descending=True)
        perms.append(perm)
        H_mid_all[b] = H_mid[perm][:, perm]
        w2_stack[b] = apply_block_hadamard_rows(w2s[b], H128)[:, perm]

    Hinv_mid_all = cholesky_hinv_batched(H_mid_all, percdamp=percdamp)
    I2_all, S2_all = gptq_bmm_per_expert(w2_stack, Hinv_mid_all, cb2, groupsize=32)

    # Decode UE4M4 scales for w2
    e_d = S2_all.to(torch.int32) >> 4
    m_d = S2_all.to(torch.int32) & 15
    s2_f32 = torch.where(e_d == 0, m_d.float() * 3.814697265625e-6, torch.exp2((e_d - 15).float()) * (1.0 + m_d.float() * 0.0625))

    cos_l, sqnr_l, rel_l = [], [], []
    for b in range(B):
        perm = perms[b]
        q1 = Q13[b * FF : (b + 1) * FF][perm]
        q3 = Q13[(B + b) * FF : (B + b + 1) * FF][perm]
        q2 = cb2[I2_all[b].long()] * s2_f32[b].repeat_interleave(32, dim=1)
        y_ref = F.linear(situ_activation(F.linear(X_val, w1s[b]), F.linear(X_val, w3s[b])), w2s[b])
        y_qh = F.linear(situ_activation(F.linear(X_val_h, q1), F.linear(X_val_h, q3)), q2)
        y_q = apply_block_hadamard_cols(y_qh, H128)
        rel = ((y_ref - y_q).norm() / y_ref.norm().clamp(min=1e-12)).item()
        sqnr = -20.0 * math.log10(max(rel, 1e-12))
        cos = F.cosine_similarity(y_ref.reshape(-1), y_q.reshape(-1), dim=0).item()
        cos_l.append(cos); sqnr_l.append(sqnr); rel_l.append(rel * 100.0)
    return float(np.mean(cos_l)), float(np.mean(sqnr_l)), float(np.mean(rel_l))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--latent-dir", default="/work/runs/k31/calib_latents")
    ap.add_argument("--cal-latent-dir", default="", help="Optional separate calibration latent dir (e.g. quantized-prefix self-calibration)")
    ap.add_argument("--layers", default="12,23,45,92")
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--json-out", default="/work/runs/k31/final_fk3q/fk3q_v3_pareto.json")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    H128 = hadamard_matrix(128, device)
    cbs = {
        "ternary": torch.tensor(CB_TERNARY, device=device),
        "lloyd4":  torch.tensor(CODEBOOKS["lloyd4"], device=device),
        "lloyd8":  torch.tensor(CODEBOOKS["lloyd8"], device=device),
        "lloyd16": torch.tensor(CB_LLOYD16, device=device),
    }

    layers = [int(x) for x in args.layers.split(",")]
    cal_dir = args.cal_latent_dir if args.cal_latent_dir else args.latent_dir
    out = {"val_latent_dir": args.latent_dir, "cal_latent_dir": cal_dir, "layers": {}}

    for L in layers:
        arr = np.fromfile(os.path.join(args.latent_dir, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
        val_arr = arr[(np.arange(arr.shape[0]) % 10) == 0][:1024]
        X_val = torch.from_numpy(val_arr.copy()).to(device)
        X_val_h = apply_block_hadamard_cols(X_val, H128)
        X_cal = load_layer_latents(cal_dir, L, 12288, device, holdout_mod=10)
        X_cal_h = apply_block_hadamard_cols(X_cal, H128)
        Hinv_in = cholesky_hinv((2.0 / X_cal_h.shape[0]) * (X_cal_h.t() @ X_cal_h), percdamp=0.05)

        w1s, w3s, w2s = [], [], []
        hdr_cache = {}
        e_list = [int(e) for e in np.linspace(0, 895, args.n_experts, dtype=int)]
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
            blob = f.read(MXFP4_EXP_BYTES)
            def sl(a, b): return torch.frombuffer(bytearray(blob[a:b]), dtype=torch.uint8)
            w1s.append(dequant_mxfp4(sl(0, 5505024), sl(5505024, 5849088), FF, LATENT, device))
            w2s.append(dequant_mxfp4(sl(5849088, 11354112), sl(11354112, 11698176), LATENT, FF, device))
            w3s.append(dequant_mxfp4(sl(11698176, 17203200), sl(17203200, 17547264), FF, LATENT, device))
        for f, _, _ in hdr_cache.values():
            f.close()

        out["layers"][f"L{L}"] = {}
        print(f"\n=== Layer L{L:02d} ({args.n_experts} experts, N_val={X_val.shape[0]}) ===", flush=True)
        for name, k13, k2, nbytes, bpw in CONFIGS:
            cos, sqnr, rel = eval_config_on_experts(w1s, w3s, w2s, X_cal_h, Hinv_in, X_val, X_val_h, H128, cbs[k13], cbs[k2])
            out["layers"][f"L{L}"][name] = {"bytes": nbytes, "bpw": bpw, "cos": round(cos, 5), "sqnr_db": round(sqnr, 2), "rel_err_pct": round(rel, 2)}
            print(f"  {name:34s} | Cos={cos:.5f} | SQNR={sqnr:5.2f} dB | RelErr={rel:5.2f}%", flush=True)

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Pareto study -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
