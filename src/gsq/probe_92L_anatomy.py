#!/usr/bin/env python3
"""Full 92-Layer Structural Anatomy of 2.8T Kimi-K3.1-Pro Experts.

Scans 24 layers across L01..L92 in ~90 seconds to measure:
  1. Per-token SiTU(beta=4) neuron sparsity
  2. Layer-Mean "Hidden Shared Expert" component: E_bar_L(x) = mean_e E_e(x)
     -> How much of each cold expert is ALREADY a common layer-wide function (0 extra SSD I/O!)?
  3. Residual (expert-specific) Rank-16 Linear Shadow on E_e(x) - E_bar_L(x) (5.0 GB all 82K experts)
  4. Total Reconstruction: E_bar_L(x) + Rank-16 Shadow vs E_e(x) (Cos, SQNR, R2)
  5. Static Top-64 Matryoshka Core (222 KB/exp = 48x smaller than FK3Q-v2)
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

from fk3q_core import FF, LATENT, MXFP4_EXP_BYTES, dequant_mxfp4, situ_activation


def load_experts(model_dir, wm, L, e_list, device):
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


def fast_lowrank_proj(W, r):
    """Randomized SVD rank-r approximation of W [D, D] in ~3 ms on GPU."""
    D = W.shape[0]
    Omega = torch.randn((D, r + 16), device=W.device, dtype=W.dtype)
    Y = W @ Omega
    Q, _ = torch.linalg.qr(Y)
    B = Q.t() @ W  # [r+16, D]
    Ub, S, Vh = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :r]
    return U, S[:r], Vh[:r, :]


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
    ap.add_argument("--n-exp", type=int, default=24)
    ap.add_argument("--json-out", default="/work/runs/k31/final_fk3q/anatomy_92L.json")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    layers = [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92]
    e_ids = [int(e) for e in np.linspace(0, 895, args.n_exp, dtype=int)]

    print(f"{'Layer':>5s} | {'SiTU<5%':>7s} | {'MeanExp Cos/R2':>15s} | {'Rank16 Cos/R2':>15s} | {'Mean+R16 Cos/R2':>16s} | {'Top64 Cos/R2':>14s} | {'Centered R16 R2':>15s}", flush=True)
    print("-" * 102, flush=True)

    rows = []
    t0 = time.time()
    for L in layers:
        arr = np.fromfile(os.path.join(args.latent_dir, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
        idx = np.arange(arr.shape[0])
        X_val = torch.from_numpy(arr[idx % 10 == 0][:1024].copy()).to(device)
        X_cal = torch.from_numpy(arr[idx % 10 != 0][:3072].copy()).to(device)

        XtX = X_cal.t() @ X_cal
        lam = 0.05 * torch.mean(torch.diag(XtX))
        X_pinv = torch.linalg.solve(XtX + lam * torch.eye(LATENT, device=device), X_cal.t())

        w1s, w2s, w3s = load_experts(args.model_dir, wm, L, e_ids, device)
        B = len(e_ids)
        Y_cal = []
        Y_val = []
        sp5 = []
        top64_m = []
        for b in range(B):
            mc = situ_activation(F.linear(X_cal, w1s[b]), F.linear(X_cal, w3s[b]))
            mv = situ_activation(F.linear(X_val, w1s[b]), F.linear(X_val, w3s[b]))
            yc = F.linear(mc, w2s[b])
            yv = F.linear(mv, w2s[b])
            Y_cal.append(yc)
            Y_val.append(yv)
            mx = mv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sp5.append((mv.abs() < 0.05 * mx).float().mean().item() * 100.0)
            col_e = (mc.pow(2).mean(dim=0)) * (w2s[b].pow(2).sum(dim=0))
            p64 = torch.topk(col_e, 64).indices
            top64_m.append(metrics(yv, F.linear(mv[:, p64], w2s[b][:, p64])))

        # Leave-one-out layer mean expert output! (Strictly unbiased)
        sum_cal = sum(Y_cal)
        sum_val = sum(Y_val)
        mean_m, r16_m, mean_r16_m, cent_r16_m = [], [], [], []
        for b in range(B):
            yc, yv = Y_cal[b], Y_val[b]
            m_cal = (sum_cal - yc) / (B - 1)
            m_val = (sum_val - yv) / (B - 1)
            # Optimal scalar beta for layer-mean expert
            beta = ((yc * m_cal).sum() / m_cal.pow(2).sum().clamp(min=1e-12)).item()
            mean_m.append(metrics(yv, beta * m_val))

            # Direct Rank-16 linear shadow
            W16 = X_pinv @ yc
            U, S, Vh = fast_lowrank_proj(W16, 16)
            y_r16 = (X_val @ U) @ (S[:, None] * Vh)
            r16_m.append(metrics(yv, y_r16))

            # Residual after subtracting beta * m_cal: rank-16 linear shadow on residual!
            res_cal = yc - beta * m_cal
            res_val = yv - beta * m_val
            Wr = X_pinv @ res_cal
            Ur, Sr, Vhr = fast_lowrank_proj(Wr, 16)
            y_res_hat = (X_val @ Ur) @ (Sr[:, None] * Vhr)
            mean_r16_m.append(metrics(yv, beta * m_val + y_res_hat))
            cent_r16_m.append(metrics(res_val, y_res_hat))

        row = {
            "layer": L,
            "situ_sp5_pct": round(float(np.mean(sp5)), 1),
            "mean_cos": round(float(np.mean([x[0] for x in mean_m])), 4),
            "mean_r2": round(float(np.mean([x[2] for x in mean_m])), 1),
            "r16_cos": round(float(np.mean([x[0] for x in r16_m])), 4),
            "r16_r2": round(float(np.mean([x[2] for x in r16_m])), 1),
            "mean_r16_cos": round(float(np.mean([x[0] for x in mean_r16_m])), 4),
            "mean_r16_r2": round(float(np.mean([x[2] for x in mean_r16_m])), 1),
            "top64_cos": round(float(np.mean([x[0] for x in top64_m])), 4),
            "top64_r2": round(float(np.mean([x[2] for x in top64_m])), 1),
            "centered_r16_r2": round(float(np.mean([x[2] for x in cent_r16_m])), 1),
        }
        rows.append(row)
        print(
            f"  L{L:02d} | {row['situ_sp5_pct']:6.1f}% | "
            f"{row['mean_cos']:.4f} / {row['mean_r2']:5.1f}% | "
            f"{row['r16_cos']:.4f} / {row['r16_r2']:5.1f}% | "
            f"{row['mean_r16_cos']:.4f} / {row['mean_r16_r2']:5.1f}% | "
            f"{row['top64_cos']:.4f} / {row['top64_r2']:4.1f}% | "
            f"{row['centered_r16_r2']:6.1f}%",
            flush=True,
        )
        del w1s, w2s, w3s, Y_cal, Y_val
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump({"elapsed_s": round(time.time() - t0, 1), "layers": rows}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
