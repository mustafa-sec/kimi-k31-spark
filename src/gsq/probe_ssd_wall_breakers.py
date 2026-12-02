#!/usr/bin/env python3
"""Empirical Physics Probe: Breaking the Single-SSD Wall on 2.8T Kimi-K3.1-Pro.

Measures FOUR fundamental structural properties on REAL Kimi-K3.1-Pro experts & REAL 13,919
routed activations (strictly disjoint held-out validation N_val=1024):
  1. Matryoshka Neuron Concentration (SiTU beta=4.0): per-token sparsity & output SQNR/Cos
     when retaining only the top-K H_mid-sorted neurons (K = 64, 128, 256, 512, 768, 1024, 1536 / 3072)
  2. Low-Rank Linear Functional Shadow (E_e(x) ~ x @ A_e @ B_e, rank r = 16, 32, 64, 128):
     how much of a nonlinear SiTU expert's action is captured by a tiny RAM-resident low-rank map?
  3. Cross-Expert Basis Reconstruction (E_e(x) ~ sum_{k in B} alpha_{e,k} E_k(x) + x @ C_e):
     how replaceable are cold experts by a 64-expert RAM-resident anchor basis?
  4. Real Router Zipf / Top-K Mass Concentration (using exact K3.1 router gate weights on real latents):
     what fraction of router weight mass sits in top-64 experts & top-1..8 vs top-9..16?
"""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F

from fk3q_core import FF, LATENT, MXFP4_EXP_BYTES, dequant_mxfp4, situ_activation


def load_expert_weights(model_dir, wm, L, e_list, device):
    w1s, w2s, w3s = [], [], []
    hdr_cache = {}
    for e in e_list:
        prefix = f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
        k0 = prefix + "w1.weight_packed"
        sh = wm[k0]
        if sh not in hdr_cache:
            f = open(os.path.join(model_dir, sh), "rb")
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
    return w1s, w2s, w3s


def load_tensor_bf16_or_f32(model_dir, wm, key, device):
    sh = wm[key]
    with open(os.path.join(model_dir, sh), "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[key]
        a, b = info["data_offsets"]
        f.seek(8 + hlen + a)
        raw = f.read(b - a)
    dt = info["dtype"]
    shape = info["shape"]
    if dt == "BF16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).to(device).float()
    elif dt == "F32":
        t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).to(device)
    elif dt == "F16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(shape).to(device).float()
    else:
        raise ValueError(f"Unsupported dtype {dt} for {key}")
    return t


def metrics(y_ref, y_hat):
    diff = y_ref - y_hat
    rel = (diff.norm() / y_ref.norm().clamp(min=1e-12)).item()
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    cos = F.cosine_similarity(y_ref.reshape(-1), y_hat.reshape(-1), dim=0).item()
    r2 = 1.0 - (diff.pow(2).sum() / y_ref.pow(2).sum().clamp(min=1e-12)).item()
    return cos, sqnr, r2 * 100.0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--latent-dir", default="/work/runs/k31/calib_latents")
    ap.add_argument("--layers", default="12,45,68,92")
    ap.add_argument("--n-test", type=int, default=16)
    ap.add_argument("--n-basis", type=int, default=64)
    ap.add_argument("--json-out", default="/work/runs/k31/final_fk3q/ssd_wall_probes.json")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    out = {"layers": {}}

    for L in [int(x) for x in args.layers.split(",")]:
        print(f"\n==================== LAYER L{L:02d} ====================", flush=True)
        arr = np.fromfile(os.path.join(args.latent_dir, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
        idx = np.arange(arr.shape[0])
        X_val = torch.from_numpy(arr[idx % 10 == 0][:1024].copy()).to(device)
        X_cal = torch.from_numpy(arr[idx % 10 != 0][:4096].copy()).to(device)

        # ---- PROBE 4: Real Router Zipf & Weight Mass Distribution ----
        # Find router gate key in weight_map
        gate_key = None
        for cand in [
            f"language_model.model.layers.{L}.block_sparse_moe.gate.weight",
            f"language_model.model.layers.{L}.block_sparse_moe.router.weight",
        ]:
            if cand in wm:
                gate_key = cand
                break
        router_stats = {}
        top_basis_ids = list(range(args.n_basis))
        if gate_key:
            # Note: router operates on full 7168 or latent 3584? Check gate_w shape!
            gw = load_tensor_bf16_or_f32(args.model_dir, wm, gate_key, device)
            print(f"  Router key={gate_key} shape={tuple(gw.shape)}", flush=True)
            router_stats["gate_shape"] = list(gw.shape)
            if gw.shape[1] == LATENT:
                logits = F.linear(X_cal, gw)
                probs = torch.sigmoid(logits)
                bias_key = gate_key.replace(".weight", ".e_score_correction_bias")
                if bias_key in wm:
                    sb = load_tensor_bf16_or_f32(args.model_dir, wm, bias_key, device)
                    sel_scores = probs + sb
                else:
                    sel_scores = probs
                _, top16 = torch.topk(sel_scores, 16, dim=-1)
                w16 = torch.gather(probs, 1, top16)
                w16 = w16 / w16.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                counts = torch.bincount(top16.reshape(-1), minlength=896).float()
                mass_per_exp = torch.zeros(896, device=device)
                mass_per_exp.scatter_add_(0, top16.reshape(-1), w16.reshape(-1))
                sorted_mass, order = torch.sort(mass_per_exp, descending=True)
                top_basis_ids = order[:args.n_basis].cpu().tolist()
                tot_m = sorted_mass.sum().item()
                for K in (32, 64, 128, 256):
                    router_stats[f"top{K}_mass_pct"] = round(100.0 * sorted_mass[:K].sum().item() / tot_m, 2)
                # Rank mass breakdown (top-1..k out of 16)
                w16_sorted, _ = torch.sort(w16, dim=-1, descending=True)
                for k in (1, 2, 4, 8, 12):
                    router_stats[f"rank1_{k}_mass_pct"] = round(100.0 * w16_sorted[:, :k].sum(dim=-1).mean().item(), 2)
                print(f"  Router Zipf mass: top32={router_stats['top32_mass_pct']}% | top64={router_stats['top64_mass_pct']}% | top128={router_stats['top128_mass_pct']}% | top256={router_stats['top256_mass_pct']}%", flush=True)
                print(f"  Per-token top-k/16 mass: k=1:{router_stats['rank1_1_mass_pct']}% k=4:{router_stats['rank1_4_mass_pct']}% k=8:{router_stats['rank1_8_mass_pct']}% k=12:{router_stats['rank1_12_mass_pct']}%", flush=True)

        # Pick 16 test experts NOT in basis
        basis_set = set(top_basis_ids)
        test_ids = [e for e in range(0, 896, 56) if e not in basis_set][:args.n_test]
        while len(test_ids) < args.n_test:
            cand = (test_ids[-1] + 1) % 896
            if cand not in basis_set and cand not in test_ids:
                test_ids.append(cand)

        w1_t, w2_t, w3_t = load_expert_weights(args.model_dir, wm, L, test_ids, device)

        # ---- PROBE 1: Matryoshka SiTU Neuron Concentration & Per-Token Sparsity ----
        matryoshka_K = [64, 128, 256, 512, 768, 1024, 1536]
        m_res = {K: [] for K in matryoshka_K}
        dyn_res = {K: [] for K in [128, 256, 512, 768]}
        sp_01, sp_05 = [], []
        # ---- PROBE 2: Low-Rank Linear Functional Shadow (E_e(X) ~ X @ W_lr) ----
        # Precompute ridge pseudoinverse of X_cal once: (X^T X + lam I)^-1 X^T
        XtX = X_cal.t() @ X_cal
        lam = 0.05 * torch.mean(torch.diag(XtX))
        X_pinv = torch.linalg.solve(XtX + lam * torch.eye(LATENT, device=device), X_cal.t())  # [3584, N_cal]
        lr_ranks = [16, 32, 64, 128, 512]
        lr_res = {r: [] for r in lr_ranks}

        Y_cal_tests, Y_val_tests = [], []
        for b in range(len(test_ids)):
            M_cal = situ_activation(F.linear(X_cal, w1_t[b]), F.linear(X_cal, w3_t[b]))
            M_val = situ_activation(F.linear(X_val, w1_t[b]), F.linear(X_val, w3_t[b]))
            Y_cal = F.linear(M_cal, w2_t[b])
            Y_val = F.linear(M_val, w2_t[b])
            Y_cal_tests.append(Y_cal)
            Y_val_tests.append(Y_val)

            # Per-token SiTU sparsity
            mx = M_val.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sp_01.append((M_val.abs() < 0.01 * mx).float().mean().item() * 100.0)
            sp_05.append((M_val.abs() < 0.05 * mx).float().mean().item() * 100.0)

            # Static Matryoshka (sorted by cal activation energy * w2 col norm^2!)
            col_e = (M_cal.pow(2).mean(dim=0)) * (w2_t[b].pow(2).sum(dim=0))
            perm = torch.argsort(col_e, descending=True)
            for K in matryoshka_K:
                idx_k = perm[:K]
                y_hat = F.linear(M_val[:, idx_k], w2_t[b][:, idx_k])
                m_res[K].append(metrics(Y_val, y_hat))

            # Oracle dynamic per-token top-K neurons (upper bound of dynamic neuron pruning!)
            w2_n = w2_t[b].norm(dim=0)
            score_tok = M_val.abs() * w2_n.unsqueeze(0)
            for K in dyn_res:
                _, tk = torch.topk(score_tok, K, dim=-1)
                mask = torch.zeros_like(M_val)
                mask.scatter_(1, tk, 1.0)
                y_hat = F.linear(M_val * mask, w2_t[b])
                dyn_res[K].append(metrics(Y_val, y_hat))

            # Low-rank linear shadow: W_lin = X_pinv @ Y_cal  [3584, 3584]
            W_lin = X_pinv @ Y_cal
            # Full linear + SVD truncated ranks
            U, S, Vh = torch.linalg.svd(W_lin, full_matrices=False)
            for r in lr_ranks:
                y_hat = (X_val @ U[:, :r]) @ (S[:r, None] * Vh[:r, :])
                lr_res[r].append(metrics(Y_val, y_hat))

        print(f"  [Probe 1] Per-token SiTU(beta=4) sparsity: <1%max={np.mean(sp_01):.1f}%, <5%max={np.mean(sp_05):.1f}%", flush=True)
        mat_summary = {}
        for K in matryoshka_K:
            c = np.mean([x[0] for x in m_res[K]])
            s = np.mean([x[1] for x in m_res[K]])
            r2 = np.mean([x[2] for x in m_res[K]])
            ram_gb = (K / FF) * 818.8
            mat_summary[K] = {"cos": round(c, 4), "sqnr_db": round(s, 2), "r2_pct": round(r2, 2), "all_82k_ram_gb": round(ram_gb, 1)}
            print(f"    Static Matryoshka K={K:4d}/3072 ({ram_gb:5.1f} GB all 82K) | Cos={c:.4f} | SQNR={s:5.2f} dB | R2={r2:5.1f}%", flush=True)
        dyn_summary = {}
        for K in dyn_res:
            c = np.mean([x[0] for x in dyn_res[K]])
            s = np.mean([x[1] for x in dyn_res[K]])
            r2 = np.mean([x[2] for x in dyn_res[K]])
            dyn_summary[K] = {"cos": round(c, 4), "sqnr_db": round(s, 2), "r2_pct": round(r2, 2)}
            print(f"    Dynamic Oracle   K={K:4d}/3072                         | Cos={c:.4f} | SQNR={s:5.2f} dB | R2={r2:5.1f}%", flush=True)

        print("  [Probe 2] Low-Rank Linear Functional Shadow (E_e(x) ~ x @ A @ B):", flush=True)
        lr_summary = {}
        for r in lr_ranks:
            c = np.mean([x[0] for x in lr_res[r]])
            s = np.mean([x[1] for x in lr_res[r]])
            r2 = np.mean([x[2] for x in lr_res[r]])
            # Size at 4-bit: 2 * 3584 * r * 0.5 bytes * 82432 / 1e9
            gb4 = (2 * LATENT * r * 0.5625 * 82432) / (1024**3)
            lr_summary[r] = {"cos": round(c, 4), "sqnr_db": round(s, 2), "r2_pct": round(r2, 2), "all_82k_4bit_gb": round(gb4, 1)}
            print(f"    Linear Rank r={r:3d} ({gb4:5.1f} GB @ 4b all 82K)       | Cos={c:.4f} | SQNR={s:5.2f} dB | R2={r2:5.1f}%", flush=True)

        # ---- PROBE 3: Cross-Expert 64-Anchor RAM-Basis Reconstruction ----
        # Compute basis outputs on subsampled cal (N=1024) and val (N=1024)
        N_sub = 1024
        X_sub = X_cal[:N_sub]
        w1_b, w2_b, w3_b = load_expert_weights(args.model_dir, wm, L, top_basis_ids, device)
        # Flatten each basis expert output [N_sub * 3584] -> Gram matrix [K, K]
        K_b = len(top_basis_ids)
        G_cal = torch.zeros((K_b, K_b), device=device)
        B_cal_flat = []  # stream Gram to stay low memory
        # Actually K_b=64, N_sub=512 -> 64 x (512*3584) fp16 is only 234 MB!
        N_sub = 512
        X_sub = X_cal[:N_sub]
        X_vsub = X_val[:N_sub]
        B_cal = torch.empty((K_b, N_sub * LATENT), dtype=torch.float16, device=device)
        B_val = torch.empty((K_b, N_sub * LATENT), dtype=torch.float16, device=device)
        for k in range(K_b):
            yc = F.linear(situ_activation(F.linear(X_sub, w1_b[k]), F.linear(X_sub, w3_b[k])), w2_b[k])
            yv = F.linear(situ_activation(F.linear(X_vsub, w1_b[k]), F.linear(X_vsub, w3_b[k])), w2_b[k])
            B_cal[k] = yc.reshape(-1).half()
            B_val[k] = yv.reshape(-1).half()
        del w1_b, w2_b, w3_b
        G = (B_cal.float() @ B_cal.float().t())
        G_reg = G + (0.01 * torch.mean(torch.diag(G))) * torch.eye(K_b, device=device)
        basis_res, pair_max_cos = [], []
        for b in range(len(test_ids)):
            yc = Y_cal_tests[b][:N_sub].reshape(-1)
            yv = Y_val_tests[b][:N_sub].reshape(-1)
            rhs = B_cal.float() @ yc
            alpha = torch.linalg.solve(G_reg, rhs)
            yv_hat = alpha @ B_val.float()
            basis_res.append(metrics(yv, yv_hat))
            # Best single basis expert cosine
            b_norms = B_val.float().norm(dim=1).clamp(min=1e-8)
            cos_each = (B_val.float() @ yv) / (b_norms * yv.norm().clamp(min=1e-8))
            pair_max_cos.append(cos_each.max().item())
        bc = float(np.mean([x[0] for x in basis_res]))
        bs = float(np.mean([x[1] for x in basis_res]))
        br2 = float(np.mean([x[2] for x in basis_res]))
        pm = float(np.mean(pair_max_cos))
        print(f"  [Probe 3] 64-Anchor RAM-Basis Reconstruction          | Cos={bc:.4f} | SQNR={bs:5.2f} dB | R2={br2:5.1f}% | BestSingleCos={pm:.4f}", flush=True)

        out["layers"][f"L{L}"] = {
            "router": router_stats,
            "situ_sparsity_1pct": round(float(np.mean(sp_01)), 2),
            "situ_sparsity_5pct": round(float(np.mean(sp_05)), 2),
            "matryoshka_static": mat_summary,
            "matryoshka_dynamic_oracle": dyn_summary,
            "linear_lowrank_shadow": lr_summary,
            "basis_64_reconstruction": {"cos": round(bc, 4), "sqnr_db": round(bs, 2), "r2_pct": round(br2, 2), "best_single_cos": round(pm, 4)},
        }
        del B_cal, B_val, w1_t, w2_t, w3_t, Y_cal_tests, Y_val_tests
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all 4 SSD-wall probes -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
