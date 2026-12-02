#!/usr/bin/env python3
"""PHANTOM-MoE Surrogate Bake-Off & 92-Layer Binary Builder (`phantom_92L.fph`).

Uses paired real routed activations (X_3584) + exact Kimi-K3.1-Pro top-16 routes from `phantom_calib`
to compute true routed MoE sums Y_true(t) = sum_{j=0..15} w_j E_{e_j}(x_t) (strictly contiguous 80/20
train/val split — zero leakage!), then trains & evaluates RAM-resident Phantom Surrogates P_L(x):
  - lin128 : P_L(x) = (x @ A_L) @ B_L        (rank-128 FP16 = 1.83 MB/L, 169 MB all 92L)
  - lin256 : P_L(x) = (x @ A_L) @ B_L        (rank-256 FP16 = 3.67 MB/L, 338 MB all 92L)
  - situ256: P_L(x) = W2 @ SiTU(W1 x, W3 x)  (FF=256   FP16 = 5.50 MB/L, 506 MB all 92L)
  - hybrid : lin128(x) + situ256_residual(x) (7.33 MB/L, 675 MB all 92L)

Binary format `FPH1` (for --train-all):
  Header (32 B): magic b"FPH1\x00\x00\x00\x00", n_layers (u32), arch (u32: 1=lin, 2=situ, 3=hybrid),
                 dim (u32=3584), rank (u32), ff_p (u32), reserved (2*u32)
  Per-layer metadata (92 x 32 B): layer_id (u32), k0_cos (f32), k0_sqnr (f32), k2_sqnr (f32),
                 k4_sqnr (f32), k8_sqnr (f32), rec_keep_min (u32), rec_wmin (f32)
  Per-layer weights (FP16 contiguous):
    - arch 1 (lin):    A [rank, 3584] + B [3584, rank]  (row-major: y = B @ (A @ x))
    - arch 2 (situ):   W1 [ff_p, 3584] + W3 [ff_p, 3584] + W2 [3584, ff_p]
    - arch 3 (hybrid): A [rank, 3584] + B [3584, rank] + W1 [ff_p, 3584] + W3 [ff_p, 3584] + W2 [3584, ff_p]
"""
import argparse
import json
import math
import os
import re
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fk3q_core import FF, LATENT, MXFP4_EXP_BYTES, dequant_mxfp4, situ_activation
from probe_92L_anatomy import fast_lowrank_proj

ROUTE_RE = re.compile(r"^route layer (\d+) pos (\d+):(.*)$")


def parse_all_routes(path: str) -> dict[int, dict[int, tuple[list[int], list[float]]]]:
    by_layer: dict[int, dict[int, tuple[list[int], list[float]]]] = {}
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


@torch.no_grad()
def compute_layer_routed_outputs(model_dir, wm, L, X_all, route_list, device):
    """Compute exact FP32 routed outputs for all unique routed experts across route_list [(ids, wts), ...].
    Returns:
      Y_true [T, 3584] — exact normalized top-16 weighted MoE sum
      Y_raw dict[k -> Y_raw_k [T,3584]], W_sum dict[k -> w_sum_k [T,1]] for k in (1,2,4,8)
      n_uniq int
    Streamed shard-by-shard in file-offset order so VRAM stays tiny (~1 GB)!
    """
    T = len(route_list)
    Y_true = torch.zeros((T, LATENT), dtype=torch.float32, device=device)
    ks = (1, 2, 4, 8)
    Y_raw = {k: torch.zeros((T, LATENT), dtype=torch.float32, device=device) for k in ks}
    W_sum = {k: torch.zeros((T, 1), dtype=torch.float32, device=device) for k in ks}

    # Build map expert_id -> list of (ti, rank_j, norm_w)
    exp_tasks: dict[int, list[tuple[int, int, float]]] = {}
    for ti, (ids, wts) in enumerate(route_list):
        order = sorted(range(16), key=lambda j: wts[j], reverse=True)
        ws = sum(wts[j] for j in order)
        inv_ws = 1.0 / max(ws, 1e-8)
        for rank_j, orig_j in enumerate(order):
            nw = wts[orig_j] * inv_ws
            exp_tasks.setdefault(ids[orig_j], []).append((ti, rank_j, nw))
            for k in ks:
                if rank_j < k:
                    W_sum[k][ti, 0] += nw

    # Stream unique experts from safetensors shard-by-shard (sequential disk reads!)
    # Group experts by shard file for fast sequential read
    shard_groups: dict[str, list[int]] = {}
    for eid in exp_tasks:
        k0 = f"language_model.model.layers.{L}.block_sparse_moe.experts.{eid}.w1.weight_packed"
        shard_groups.setdefault(wm[k0], []).append(eid)

    for sh, eids in shard_groups.items():
        with open(os.path.join(model_dir, sh), "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            # Sort by file offset for sequential NVMe access
            eids.sort(key=lambda e: hdr[f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}.w1.weight_packed"]["data_offsets"][0])
            for eid in eids:
                k0 = f"language_model.model.layers.{L}.block_sparse_moe.experts.{eid}.w1.weight_packed"
                f.seek(base + hdr[k0]["data_offsets"][0])
                blob = f.read(MXFP4_EXP_BYTES)
                def sl(a, b): return torch.frombuffer(bytearray(blob[a:b]), dtype=torch.uint8)
                w1 = dequant_mxfp4(sl(0, 5505024), sl(5505024, 5849088), FF, LATENT, device)
                w2 = dequant_mxfp4(sl(5849088, 11354112), sl(11354112, 11698176), LATENT, FF, device)
                w3 = dequant_mxfp4(sl(11698176, 17203200), sl(17203200, 17547264), FF, LATENT, device)
                tasks = exp_tasks[eid]
                t_idx = torch.tensor([t for t, _, _ in tasks], device=device, dtype=torch.long)
                w_vec = torch.tensor([w for _, _, w in tasks], device=device, dtype=torch.float32).unsqueeze(-1)
                xt = X_all[t_idx]
                yt = F.linear(situ_activation(F.linear(xt, w1), F.linear(xt, w3)), w2)
                wy = yt * w_vec
                Y_true.index_add_(0, t_idx, wy)
                for k in ks:
                    sel = [i for i, (_, rj, _) in enumerate(tasks) if rj < k]
                    if sel:
                        sel_t = torch.tensor([tasks[i][0] for i in sel], device=device, dtype=torch.long)
                        sel_i = torch.tensor(sel, device=device, dtype=torch.long)
                        Y_raw[k].index_add_(0, sel_t, wy[sel_i])
    return Y_true, Y_raw, W_sum, len(exp_tasks)


@torch.no_grad()
def fit_linear_phantom(X_tr, Y_tr, rank: int, ridge_frac: float = 0.05):
    """Closed-form Ridge Regression + randomized SVD rank-r factor:
       returns A [rank, 3584], B [3584, rank] so y_hat = (x @ A.T) @ B.T
    """
    XtX = X_tr.t() @ X_tr
    lam = ridge_frac * torch.mean(torch.diag(XtX))
    W = torch.linalg.solve(XtX + lam * torch.eye(LATENT, device=X_tr.device), X_tr.t() @ Y_tr)  # [3584, 3584]
    U, S, Vh = fast_lowrank_proj(W, rank)
    s_half = S.clamp(min=0.0).sqrt()
    # W ~ (U * s_half) @ (s_half[:, None] * Vh) -> A = (U * s_half).T [r, D], B = (s_half[:,None]*Vh).T [D, r]
    A = (U * s_half.unsqueeze(0)).t().contiguous()
    B = (s_half.unsqueeze(1) * Vh).t().contiguous()
    return A, B


def train_situ_phantom(X_tr, Y_tr, X_va, Y_va, ff_p: int = 256, steps: int = 300, lr: float = 3e-3, wd: float = 1e-2):
    """Train a compact nonlinear SiTU(beta=4) Phantom MLP directly on RMS-normalized routed targets."""
    device = X_tr.device
    y_rms = Y_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    Y_tr_n = Y_tr / y_rms
    Y_va_n = Y_va / y_rms
    x_rms = X_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    X_tr_n = X_tr / x_rms
    X_va_n = X_va / x_rms

    w1 = nn.Parameter(torch.empty((ff_p, LATENT), device=device))
    w3 = nn.Parameter(torch.empty((ff_p, LATENT), device=device))
    w2 = nn.Parameter(torch.empty((LATENT, ff_p), device=device))
    nn.init.kaiming_uniform_(w1, a=math.sqrt(5))
    nn.init.kaiming_uniform_(w3, a=math.sqrt(5))
    nn.init.zeros_(w2)
    opt = torch.optim.AdamW([w1, w3, w2], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr_n.shape[0]
    bs = min(512, N)
    best_loss = 1e30
    best_w = None
    for st in range(steps):
        perm = torch.randint(0, N, (bs,), device=device)
        xb, yb = X_tr_n[perm], Y_tr_n[perm]
        opt.zero_grad(set_to_none=True)
        pred = F.linear(situ_activation(F.linear(xb, w1), F.linear(xb, w3)), w2)
        loss = F.mse_loss(pred, yb)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % 50 == 0 or st == steps - 1:
            with torch.no_grad():
                pv = F.linear(situ_activation(F.linear(X_va_n, w1), F.linear(X_va_n, w3)), w2)
                vl = F.mse_loss(pv, Y_va_n).item()
                if vl < best_loss:
                    best_loss = vl
                    # Fold input scaling into w1/w3 and target scaling into w2 so inference takes raw X!
                    best_w = (
                        (w1.detach() / x_rms).clone(),
                        (w3.detach() / x_rms).clone(),
                        (w2.detach() * y_rms).clone(),
                    )
    return best_w


@torch.no_grad()
def eval_metrics(Y_ref, Y_hat):
    c_med = F.cosine_similarity(Y_ref, Y_hat, dim=-1).median().item()
    rel = ((Y_ref - Y_hat).norm() / Y_ref.norm().clamp(min=1e-12)).item()
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    return c_med, sqnr


@torch.no_grad()
def eval_all_ks(Y_val, Y_raw_val, W_sum_val, P_val):
    res = {}
    c0, s0 = eval_metrics(Y_val, P_val)
    res["k0"] = (c0, s0)
    for k in (1, 2, 4, 8):
        y_skip = Y_raw_val[k] / W_sum_val[k].clamp(min=1e-8)
        y_ph = Y_raw_val[k] + (1.0 - W_sum_val[k]) * P_val
        res[f"k{k}_skip"] = eval_metrics(Y_val, y_skip)
        res[f"k{k}_ph"] = eval_metrics(Y_val, y_ph)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--calib-dir", default="/work/runs/k31/phantom_calib")
    ap.add_argument("--subdirs", default="c0,c1,c2,c3", help="Comma-separated subdirs inside --calib-dir (empty = single dir)")
    ap.add_argument("--mode", choices=["bakeoff", "train_all"], default="bakeoff")
    ap.add_argument("--arch", choices=["lin128", "lin256", "situ256", "hybrid"], default="hybrid")
    ap.add_argument("--layers", default="12,32,45,52,60,72,84,92")
    ap.add_argument("--max-per-sub", type=int, default=2048)
    ap.add_argument("--out-bin", default="/work/runs/k31/final_fk3q/phantom_92L.fph")
    ap.add_argument("--out-json", default="/work/runs/k31/final_fk3q/phantom_bakeoff.json")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    dirs = [os.path.join(args.calib_dir, s) for s in args.subdirs.split(",") if s] if args.subdirs else [args.calib_dir]
    print(f"Parsing routes from {len(dirs)} domain dirs: {dirs}", flush=True)
    routes_per_dir = [parse_all_routes(os.path.join(d, "routes.log")) for d in dirs]

    layers = list(range(1, 93)) if args.mode == "train_all" else [int(x) for x in args.layers.split(",")]
    report = {"mode": args.mode, "arch": args.arch, "dirs": dirs, "layers": {}}

    # For train_all, prepare output binary storage
    meta_records = []
    weight_blobs = []
    t0 = time.time()

    for L in layers:
        xs_list, r_list, tr_idx, va_idx = [], [], [], []
        offset = 0
        for d_i, d in enumerate(dirs):
            arr = np.fromfile(os.path.join(d, f"L{L}_x.f32"), dtype=np.float32).reshape(-1, LATENT)
            r_map = routes_per_dir[d_i].get(L, {})
            pos_d = sorted(p for p in r_map if 0 < p < arr.shape[0])[: args.max_per_sub]
            n_d = len(pos_d)
            n_tr_d = int(n_d * 0.8)
            xs_list.append(arr[pos_d])
            for p in pos_d:
                r_list.append(r_map[p])
            tr_idx.extend(range(offset, offset + n_tr_d))
            va_idx.extend(range(offset + n_tr_d, offset + n_d))
            offset += n_d
        T = offset
        n_tr = len(tr_idx)
        X_all = torch.from_numpy(np.concatenate(xs_list, axis=0).copy()).to(device)
        Y_true, Y_raw, W_sum, n_uniq = compute_layer_routed_outputs(args.model_dir, wm, L, X_all, r_list, device)

        tr_t = torch.tensor(tr_idx, device=device, dtype=torch.long)
        va_t = torch.tensor(va_idx, device=device, dtype=torch.long)
        X_tr, Y_tr = X_all[tr_t], Y_true[tr_t]
        X_va, Y_va = X_all[va_t], Y_true[va_t]
        Yr_va = {k: Y_raw[k][va_t] for k in Y_raw}
        Ws_va = {k: W_sum[k][va_t] for k in W_sum}

        if args.mode == "bakeoff":
            A128, B128 = fit_linear_phantom(X_tr, Y_tr, 128)
            P_l128 = (X_va @ A128.t()) @ B128.t()
            m_l128 = eval_all_ks(Y_va, Yr_va, Ws_va, P_l128)

            A256, B256 = fit_linear_phantom(X_tr, Y_tr, 256)
            P_l256 = (X_va @ A256.t()) @ B256.t()
            m_l256 = eval_all_ks(Y_va, Yr_va, Ws_va, P_l256)

            w1s, w3s, w2s = train_situ_phantom(X_tr, Y_tr, X_va, Y_va, ff_p=256, steps=250)
            with torch.no_grad():
                P_situ = F.linear(situ_activation(F.linear(X_va, w1s), F.linear(X_va, w3s)), w2s)
            m_situ = eval_all_ks(Y_va, Yr_va, Ws_va, P_situ)

            # Hybrid: linear-128 + SiTU-256 on residual!
            with torch.no_grad():
                P_l128_tr = (X_tr @ A128.t()) @ B128.t()
            w1h, w3h, w2h = train_situ_phantom(X_tr, Y_tr - P_l128_tr, X_va, Y_va - P_l128, ff_p=256, steps=200)
            with torch.no_grad():
                P_hyb = P_l128 + F.linear(situ_activation(F.linear(X_va, w1h), F.linear(X_va, w3h)), w2h)
            m_hyb = eval_all_ks(Y_va, Yr_va, Ws_va, P_hyb)

            print(f"\n=== Layer L{L:02d} (T={T}, tr={n_tr}, val={T-n_tr}, uniq_exp={n_uniq}) ===", flush=True)
            print(f"  Skip Renorm  : k=2 {m_l128['k2_skip'][0]:.3f}/{m_l128['k2_skip'][1]:5.1f}dB | k=4 {m_l128['k4_skip'][0]:.3f}/{m_l128['k4_skip'][1]:5.1f}dB | k=8 {m_l128['k8_skip'][0]:.3f}/{m_l128['k8_skip'][1]:5.1f}dB", flush=True)
            for tag, md in [("Lin-128 (169M)", m_l128), ("Lin-256 (338M)", m_l256), ("SiTU-256(506M)", m_situ), ("Hybrid  (675M)", m_hyb)]:
                print(f"  {tag}: k=0 {md['k0'][0]:.4f}/{md['k0'][1]:5.2f}dB | k=2 {md['k2_ph'][0]:.4f}/{md['k2_ph'][1]:5.2f}dB | k=4 {md['k4_ph'][0]:.4f}/{md['k4_ph'][1]:5.2f}dB | k=8 {md['k8_ph'][0]:.4f}/{md['k8_ph'][1]:5.2f}dB", flush=True)
            report["layers"][f"L{L}"] = {
                "T": T, "uniq_exp": n_uniq,
                "skip": {k: [round(v[0], 4), round(v[1], 2)] for k, v in m_l128.items() if "skip" in k},
                "lin128": {k: [round(v[0], 4), round(v[1], 2)] for k, v in m_l128.items() if "skip" not in k},
                "lin256": {k: [round(v[0], 4), round(v[1], 2)] for k, v in m_l256.items() if "skip" not in k},
                "situ256": {k: [round(v[0], 4), round(v[1], 2)] for k, v in m_situ.items() if "skip" not in k},
                "hybrid": {k: [round(v[0], 4), round(v[1], 2)] for k, v in m_hyb.items() if "skip" not in k},
            }
        else:
            # Train winning arch on all 92 layers!
            if args.arch in ("lin128", "lin256"):
                rk = 128 if args.arch == "lin128" else 256
                A, B = fit_linear_phantom(X_tr, Y_tr, rk)
                P_va = (X_va @ A.t()) @ B.t()
                # Re-fit on 100% of tokens for final checkpoint after recording strictly held-out val metrics
                md = eval_all_ks(Y_va, Yr_va, Ws_va, P_va)
                Af, Bf = fit_linear_phantom(X_all, Y_true, rk)
                blob = Af.half().cpu().numpy().tobytes() + Bf.half().cpu().numpy().tobytes()
            elif args.arch == "situ256":
                w1, w3, w2 = train_situ_phantom(X_tr, Y_tr, X_va, Y_va, ff_p=256, steps=250)
                with torch.no_grad():
                    P_va = F.linear(situ_activation(F.linear(X_va, w1), F.linear(X_va, w3)), w2)
                md = eval_all_ks(Y_va, Yr_va, Ws_va, P_va)
                blob = (w1.half().cpu().numpy().tobytes() + w3.half().cpu().numpy().tobytes() + w2.half().cpu().numpy().tobytes())
            else:  # hybrid
                A, B = fit_linear_phantom(X_tr, Y_tr, 128)
                with torch.no_grad():
                    Pl_tr = (X_tr @ A.t()) @ B.t()
                    Pl_va = (X_va @ A.t()) @ B.t()
                w1, w3, w2 = train_situ_phantom(X_tr, Y_tr - Pl_tr, X_va, Y_va - Pl_va, ff_p=256, steps=200)
                with torch.no_grad():
                    P_va = Pl_va + F.linear(situ_activation(F.linear(X_va, w1), F.linear(X_va, w3)), w2)
                md = eval_all_ks(Y_va, Yr_va, Ws_va, P_va)
                blob = (A.half().cpu().numpy().tobytes() + B.half().cpu().numpy().tobytes()
                        + w1.half().cpu().numpy().tobytes() + w3.half().cpu().numpy().tobytes() + w2.half().cpu().numpy().tobytes())

            k0c, k0s = md["k0"]
            k2s, k4s, k8s = md["k2_ph"][1], md["k4_ph"][1], md["k8_ph"][1]
            # Auto-derive depth-adaptive policy strictly from measured held-out SQNR!
            if k0s >= 9.0:
                rec_km, rec_wm = 0, 1.00
            elif k2s >= 9.0:
                rec_km, rec_wm = 2, 0.25
            elif k4s >= 8.5:
                rec_km, rec_wm = 4, 0.12
            else:
                rec_km, rec_wm = 6, 0.08
            meta_records.append((L, k0c, k0s, k2s, k4s, k8s, rec_km, rec_wm))
            weight_blobs.append(blob)
            report["layers"][f"L{L}"] = {
                "k0_cos": round(k0c, 4), "k0_sqnr": round(k0s, 2),
                "k2_sqnr": round(k2s, 2), "k4_sqnr": round(k4s, 2), "k8_sqnr": round(k8s, 2),
                "rec_keep_min": rec_km, "rec_wmin": rec_wm,
            }
            print(f"L{L:02d}: k0={k0c:.4f}/{k0s:5.2f}dB | k2={k2s:5.2f}dB | k4={k4s:5.2f}dB | k8={k8s:5.2f}dB -> keep_min={rec_km}, wmin={rec_wm:.2f} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    if args.mode == "train_all":
        arch_id = {"lin128": 1, "lin256": 1, "situ256": 2, "hybrid": 3}[args.arch]
        rank = 128 if args.arch in ("lin128", "hybrid") else (256 if args.arch == "lin256" else 0)
        ff_p = 256 if args.arch in ("situ256", "hybrid") else 0
        os.makedirs(os.path.dirname(args.out_bin), exist_ok=True)
        with open(args.out_bin, "wb") as f:
            f.write(struct.pack("<8sIIIIIII", b"FPH1\x00\x00\x00\x00", len(meta_records), arch_id, LATENT, rank, ff_p, 0, 0))
            for rec in meta_records:
                f.write(struct.pack("<IfffffIf", *rec))
            for blob in weight_blobs:
                f.write(blob)
        print(f"Wrote {args.out_bin} ({os.path.getsize(args.out_bin)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
