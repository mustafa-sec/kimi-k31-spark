#!/usr/bin/env python3
"""Ruthless Routed-Token Truth Test for Deep Expert Homogenization (Phantom-MoE).

Unlike unconditional probes, this evaluates ONLY the ACTUALLY ROUTED top-16 experts
on real prompt tokens (paired X_3584 from DS4_K3_DUMP_LATENT + exact routes from DS4_K3_TRACE_ROUTES):
  1. Measures exact pairwise cosine among the 16 ACTUALLY ROUTED experts for each token t.
  2. Fits a tiny RAM-resident Layer Phantom Surrogate P_L(x) = x @ W_phantom_L (rank-64 = 0.9 MB/layer!)
     strictly offline on DISJOINT calib_latents (16 random experts' mean output -> zero data leakage!).
  3. Evaluates true MoE sum Y_true(t) = sum_{j=0..15} w_j E_{e_j}(x_t) vs:
       - k=0 Phantom-Only (ZERO SSD reads! 0/16 experts)
       - k=1, 2, 4, 8 Renorm-Skip (drop 16-k experts, renormalize surviving weights)
       - k=1, 2, 4, 8 Phantom-Sub (keep k exact experts + substitute (1 - sum w_kept) * P_L(x_t))
"""
import argparse
import json
import math
import os
import re
import struct

import numpy as np
import torch
import torch.nn.functional as F

from fk3q_core import FF, LATENT, MXFP4_EXP_BYTES, dequant_mxfp4, situ_activation
from probe_92L_anatomy import fast_lowrank_proj, load_experts

ROUTE_RE = re.compile(r"^route layer (\d+) pos (\d+):(.*)$")


def parse_routes(path):
    by_layer = {}
    with open(path) as f:
        for line in f:
            m = ROUTE_RE.match(line.strip())
            if not m:
                continue
            L, pos = int(m.group(1)), int(m.group(2))
            ids, wts = [], []
            for tok in m.group(3).strip().split():
                e, w = tok.split(":")
                ids.append(int(e))
                wts.append(float(w))
            by_layer.setdefault(L, {})[pos] = (ids, wts)
    return by_layer


def eval_sum(Y_true, Y_hat):
    # Per-token cosine (mean & median) + global SQNR
    pt_c = F.cosine_similarity(Y_true, Y_hat, dim=-1)
    diff = Y_true - Y_hat
    rel = (diff.norm() / Y_true.norm().clamp(min=1e-12)).item()
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    return pt_c.median().item(), pt_c.mean().item(), sqnr


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--calib-dir", default="/work/runs/k31/calib_latents")
    ap.add_argument("--probe-dir", default="/tmp/routed_probe")
    ap.add_argument("--layers", default="12,45,52,56,60,68,72,80,84,88,92")
    ap.add_argument("--max-pos", type=int, default=64)
    ap.add_argument("--json-out", default="/work/runs/k31/final_fk3q/routed_phantom_truth.json")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    routes = parse_routes(os.path.join(args.probe_dir, "routes.log"))

    out = {"layers": {}}
    print(f"{'Layer':>5s} | {'Routed PairCos':>14s} | {'k=0 Phntm':>12s} | {'k=2 Skip / Phntm':>20s} | {'k=4 Skip / Phntm':>20s} | {'k=8 Skip / Phntm':>20s}", flush=True)
    print("-" * 108, flush=True)

    for L in [int(x) for x in args.layers.split(",")]:
        arr = np.fromfile(os.path.join(args.probe_dir, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
        r_map = routes.get(L, {})
        positions = sorted(p for p in r_map if p < arr.shape[0])[:args.max_pos]
        # Skip pos=0 (BOS) to test strictly normal tokens
        positions = [p for p in positions if p > 0]
        T = len(positions)
        X_tok = torch.from_numpy(arr[positions].copy()).to(device)  # [T, 3584]

        # 1) Fit strictly offline Layer Phantom Surrogate P_L(x) = x @ U @ (S*Vh) (rank-64) on DISJOINT calib_latents!
        cal_arr = np.fromfile(os.path.join(args.calib_dir, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
        X_cal = torch.from_numpy(cal_arr[::4][:2048].copy()).to(device)
        e_cal = [int(e) for e in np.linspace(0, 895, 24, dtype=int)]
        w1c, w2c, w3c = load_experts(args.model_dir, wm, L, e_cal, device)
        Y_mean_cal = torch.zeros_like(X_cal)
        for b in range(len(e_cal)):
            Y_mean_cal += F.linear(situ_activation(F.linear(X_cal, w1c[b]), F.linear(X_cal, w3c[b])), w2c[b])
        Y_mean_cal /= len(e_cal)
        del w1c, w2c, w3c

        XtX = X_cal.t() @ X_cal
        lam = 0.05 * torch.mean(torch.diag(XtX))
        W_ph = torch.linalg.solve(XtX + lam * torch.eye(LATENT, device=device), X_cal.t() @ Y_mean_cal)
        Up, Sp, Vhp = fast_lowrank_proj(W_ph, 64)
        P_tok = (X_tok @ Up) @ (Sp[:, None] * Vhp)  # [T, 3584] ZERO SSD reads!

        # 2) Load ONLY the unique experts actually routed across these T tokens
        uniq_e = sorted({e for p in positions for e in r_map[p][0]})
        e2idx = {e: i for i, e in enumerate(uniq_e)}
        w1u, w2u, w3u = load_experts(args.model_dir, wm, L, uniq_e, device)

        # Evaluate each routed expert ONLY on the tokens that routed to it!
        E_out = torch.zeros((T, 16, LATENT), device=device)
        W_out = torch.zeros((T, 16), device=device)
        tok_e_map = {}
        for ti, p in enumerate(positions):
            ids, wts = r_map[p]
            # Sort descending by router weight!
            order = sorted(range(16), key=lambda j: wts[j], reverse=True)
            for rank_j, orig_j in enumerate(order):
                eid = ids[orig_j]
                W_out[ti, rank_j] = wts[orig_j]
                tok_e_map.setdefault(eid, []).append((ti, rank_j))

        for eid, pairs in tok_e_map.items():
            ui = e2idx[eid]
            t_idx = torch.tensor([t for t, _ in pairs], device=device, dtype=torch.long)
            xt = X_tok[t_idx]
            yt = F.linear(situ_activation(F.linear(xt, w1u[ui]), F.linear(xt, w3u[ui])), w2u[ui])
            for k_i, (ti, rj) in enumerate(pairs):
                E_out[ti, rj] = yt[k_i]
        del w1u, w2u, w3u

        # Normalize router weights per token to sum to 1 (matching ds4)
        W_norm = W_out / W_out.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        Y_true = (E_out * W_norm.unsqueeze(-1)).sum(dim=1)  # [T, 3584]

        # Exact pairwise cosine among the 16 ACTUALLY ROUTED experts per token!
        En = F.normalize(E_out, dim=-1)  # [T, 16, 3584]
        sim = torch.bmm(En, En.transpose(1, 2))  # [T, 16, 16]
        mask_off = ~torch.eye(16, dtype=torch.bool, device=device)
        pair_cos_med = sim[:, mask_off].median().item()
        pair_cos_mean = sim[:, mask_off].mean().item()

        # Fit optimal scalar alpha for P_tok scale (on calib? use 1.0! strictly zero-tuning!)
        # Actually check norm ratio of P_tok vs Y_true!
        res_L = {"T": T, "uniq_experts": len(uniq_e), "routed_pair_cos_med": round(pair_cos_med, 4), "routed_pair_cos_mean": round(pair_cos_mean, 4)}
        c0_med, _, s0 = eval_sum(Y_true, P_tok)
        res_L["k0_phantom"] = {"cos_med": round(c0_med, 4), "sqnr_db": round(s0, 2)}

        for k in (1, 2, 4, 8):
            w_keep = W_norm[:, :k]
            w_keep_sum = w_keep.sum(dim=-1, keepdim=True)  # [T, 1]
            y_keep_raw = (E_out[:, :k] * w_keep.unsqueeze(-1)).sum(dim=1)
            # Baseline: Renormalize surviving k experts
            y_skip = y_keep_raw / w_keep_sum.clamp(min=1e-8)
            # Phantom substitution: keep exact weighted k experts + substitute (1 - w_keep_sum) * P_tok
            y_ph = y_keep_raw + (1.0 - w_keep_sum) * P_tok
            cs, _, ss = eval_sum(Y_true, y_skip)
            cp, _, sp = eval_sum(Y_true, y_ph)
            res_L[f"k{k}_skip"] = {"cos_med": round(cs, 4), "sqnr_db": round(ss, 2)}
            res_L[f"k{k}_phantom"] = {"cos_med": round(cp, 4), "sqnr_db": round(sp, 2)}

        out["layers"][f"L{L}"] = res_L
        print(
            f"  L{L:02d} | {pair_cos_med:.4f} ({pair_cos_mean:.4f}) | "
            f"{c0_med:.4f}/{s0:4.1f}dB | "
            f"{res_L['k2_skip']['cos_med']:.3f}/{res_L['k2_skip']['sqnr_db']:4.1f} vs {res_L['k2_phantom']['cos_med']:.3f}/{res_L['k2_phantom']['sqnr_db']:4.1f} | "
            f"{res_L['k4_skip']['cos_med']:.3f}/{res_L['k4_skip']['sqnr_db']:4.1f} vs {res_L['k4_phantom']['cos_med']:.3f}/{res_L['k4_phantom']['sqnr_db']:4.1f} | "
            f"{res_L['k8_skip']['cos_med']:.3f}/{res_L['k8_skip']['sqnr_db']:4.1f} vs {res_L['k8_phantom']['cos_med']:.3f}/{res_L['k8_phantom']['sqnr_db']:4.1f}",
            flush=True,
        )
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved routed truth test -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
