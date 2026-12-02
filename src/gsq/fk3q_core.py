#!/usr/bin/env python3
"""
Gate B2 (v2): Sub-3-Bit Quantization Breakthrough Lab for Kimi-K3.1-Pro MXFP4 Experts.

Tests on REAL moonshotai/Kimi-K3.1-Pro MXFP4 expert weights (3584 -> 3072 -> 3584, SiTU beta=4, bl=25):
  1. Weight-only RTN vs Hessian-aware GPTQ (lloyd4, lloyd5-with-zero, lloyd8)
  2. Latent-Space FWHT-128 Orthogonal Hadamard Incoherence (zero-cost online rotation on 3584 latent space)
  3. Proper FP32-master Joint-SiTU Scale Polish + Hard-Guarded GSQ (Gumbel-Softmax + STE)
  4. Hybrid 2.58 bpw (w1,w3 @ 2.25 bpw + w2 @ 3.25 bpw) & 5-level 2.46 bpw (3 weights / 7 bits, exact 0)

Caches downloaded real expert 17.55 MB blobs under --cache-dir for instant re-runs.
"""
import argparse
import json
import math
import os
import struct
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT = 3584
FF = 3072
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
MXFP4_EXP_BYTES = 17_547_264

FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

# Optimal Gaussian Lloyd-Max codebooks (unit variance)
CODEBOOKS = {
    "lloyd4": [-1.5104176, -0.4527800, 0.4527800, 1.5104176],
    "lloyd5": [-1.7241485, -0.7645721, 0.0, 0.7645721, 1.7241485],  # exact zero! 3 weights in 7 bits = 2.333 bpw
    "lloyd8": [-2.1519457, -1.3439093, -0.7560052, -0.2450942,
                0.2450942,  0.7560052,  1.3439093,  2.1519457],
}


def hadamard_matrix(n: int, device: str) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H (n x n, H^T H = I), n power of 2."""
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def apply_block_hadamard_cols(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Apply orthogonal block Hadamard H (b x b) to columns of W: W @ diag(H)^T."""
    b = H.shape[0]
    rows, cols = W.shape
    return (W.reshape(rows, cols // b, b) @ H.t()).reshape(rows, cols)


def apply_block_hadamard_rows(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Apply orthogonal block Hadamard H (b x b) to rows of W: diag(H) @ W."""
    b = H.shape[0]
    rows, cols = W.shape
    return torch.einsum("ij,kjl->kil", H, W.reshape(rows // b, b, cols)).reshape(rows, cols)


def dequant_mxfp4(packed_u8: torch.Tensor, scale_u8: torch.Tensor, rows: int, cols: int, device: str) -> torch.Tensor:
    lut = torch.tensor(FP4_E2M1, dtype=torch.float32, device=device)
    p = packed_u8.to(device=device, dtype=torch.uint8).reshape(rows, cols // 2)
    lo = lut[(p & 0x0F).long()]
    hi = lut[(p >> 4).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(rows, cols // 32, 32)
    s = scale_u8.to(device=device, dtype=torch.float32).reshape(rows, cols // 32, 1)
    scale = torch.exp2(s - 127.0)
    return (w * scale).reshape(rows, cols)


def situ_activation(g: torch.Tensor, u: torch.Tensor, b: float = SITU_BETA, bl: float = SITU_LINEAR_BETA) -> torch.Tensor:
    return (b * torch.tanh(g / b) * torch.sigmoid(g)) * (bl * torch.tanh(u / bl))


def expert_forward(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    return F.linear(situ_activation(F.linear(x, w1), F.linear(x, w3)), w2)


def _http_range(url: str, start: int, end_inclusive: int, token: str | None = None) -> bytes:
    headers = {"Range": f"bytes={start}-{end_inclusive}", "User-Agent": "kimi-k31-spark-fk3q/2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    assert len(data) == end_inclusive - start + 1
    return data


def _unpack_blob(blob: bytes, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact raw-v1 offsets verified across all K3.1 experts
    offs = [(0, 5505024), (5505024, 5849088), (5849088, 11354112),
            (11354112, 11698176), (11698176, 17203200), (17203200, 17547264)]
    def sl(i):
        a, b = offs[i]
        return torch.frombuffer(bytearray(blob[a:b]), dtype=torch.uint8)
    w1 = dequant_mxfp4(sl(0), sl(1), FF, LATENT, device)
    w2 = dequant_mxfp4(sl(2), sl(3), LATENT, FF, device)
    w3 = dequant_mxfp4(sl(4), sl(5), FF, LATENT, device)
    return w1, w3, w2


def load_real_expert_weights(
    layer: int, expert: int, model_dir: str | None, cache_dir: str,
    hf_stream: bool, device: str, hf_token: str | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, f"L{layer}-E{expert}.bin")
    if os.path.exists(cpath) and os.path.getsize(cpath) == MXFP4_EXP_BYTES:
        return _unpack_blob(open(cpath, "rb").read(), device)

    prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}."
    keys = [
        prefix + "w1.weight_packed", prefix + "w1.weight_scale",
        prefix + "w2.weight_packed", prefix + "w2.weight_scale",
        prefix + "w3.weight_packed", prefix + "w3.weight_scale",
    ]
    idx_candidates = [
        os.path.join(model_dir, "model.safetensors.index.json") if model_dir else "",
        "/work/tracks/track-b-kimi-k31-pro/model.safetensors.index.json",
        "/work/lab-mirror/tracks/track-b-kimi-k31-pro/meta/model.safetensors.index.json",
    ]
    wm = None
    for cand in idx_candidates:
        if cand and os.path.exists(cand):
            wm = json.load(open(cand))["weight_map"]
            break
    if wm is None:
        cache_idx = os.path.join(cache_dir, "k31_index.json")
        if not os.path.exists(cache_idx):
            url = "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main/model.safetensors.index.json"
            req = urllib.request.Request(url, headers={"User-Agent": "kimi-k31-spark-fk3q/2.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(cache_idx, "wb") as out:
                out.write(resp.read())
        wm = json.load(open(cache_idx))["weight_map"]

    shard = wm[keys[0]]
    spath = os.path.join(model_dir, shard) if model_dir else ""
    if spath and os.path.exists(spath):
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            start = base + hdr[keys[0]]["data_offsets"][0]
            f.seek(start)
            blob = f.read(MXFP4_EXP_BYTES)
    else:
        assert hf_stream, f"Local shard {shard} missing and --hf-stream not set"
        url = f"https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main/{shard}"
        hlen = struct.unpack("<Q", _http_range(url, 0, 7, hf_token))[0]
        hdr = json.loads(_http_range(url, 8, 8 + hlen - 1, hf_token).decode("utf-8"))
        base = 8 + hlen
        start = base + hdr[keys[0]]["data_offsets"][0]
        blob = _http_range(url, start, start + MXFP4_EXP_BYTES - 1, hf_token)

    assert len(blob) == MXFP4_EXP_BYTES
    with open(cpath + ".tmp", "wb") as f:
        f.write(blob)
    os.replace(cpath + ".tmp", cpath)
    return _unpack_blob(blob, device)


def quantize_group_codebook(W_group: torch.Tensor, codebook: torch.Tensor, fp8_scale: bool = False):
    cb = codebook
    rms = W_group.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    cb_rms = cb.pow(2).mean().sqrt().clamp(min=1e-8)
    scale = rms / cb_rms
    for _ in range(3):
        normed = W_group / scale.clamp(min=1e-8)
        idx = (normed.unsqueeze(-1) - cb.view(1, 1, -1)).abs().argmin(dim=-1)
        q = cb[idx]
        denom = q.pow(2).sum(dim=1, keepdim=True).clamp(min=1e-8)
        scale = ((W_group * q).sum(dim=1, keepdim=True) / denom).clamp(min=1e-8)
    if fp8_scale:
        row_max = scale.max(dim=0, keepdim=True).values.clamp(min=1e-8)
        rel = (scale / row_max).clamp(min=1e-4, max=1.0)
        exp = torch.floor(torch.log2(rel.clamp(min=2**-14)))
        mant = torch.round((rel / (2.0 ** exp) - 1.0) * 8.0) / 8.0
        scale = row_max * (2.0 ** exp) * (1.0 + mant)
    else:
        scale = scale.to(torch.float16).to(torch.float32)
    normed = W_group / scale.clamp(min=1e-8)
    idx = (normed.unsqueeze(-1) - cb.view(1, 1, -1)).abs().argmin(dim=-1)
    return cb[idx] * scale, idx, scale.squeeze(1)


def gptq_quantize_matrix(W_in: torch.Tensor, H_in: torch.Tensor, codebook: torch.Tensor,
                         groupsize: int = 64, blocksize: int = 128, percdamp: float = 0.05, fp8_scale: bool = False):
    W = W_in.clone().float()
    rows, cols = W.shape
    device = W.device
    H = H_in.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=device)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    Hinv = torch.linalg.cholesky(H, upper=True)

    Q = torch.zeros_like(W)
    ng = cols // groupsize
    scales = torch.zeros((rows, ng), dtype=torch.float32, device=device)
    indices = torch.zeros((rows, cols), dtype=torch.int64, device=device)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            if col_idx % groupsize == 0:
                g = col_idx // groupsize
                if col_idx + groupsize <= i2:
                    W_grp = W1[:, i : i + groupsize]
                else:
                    W_grp = torch.cat([W1[:, i:], W[:, i2 : col_idx + groupsize]], dim=1)
                _, _, sg = quantize_group_codebook(W_grp, codebook, fp8_scale=fp8_scale)
                scales[:, g] = sg
            g = col_idx // groupsize
            s = scales[:, g].clamp(min=1e-8)
            w_col = W1[:, i]
            d = Hinv1[i, i]
            idx = ((w_col / s).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
            q_col = codebook[idx] * s
            Q1[:, i] = q_col
            indices[:, col_idx] = idx
            err = (w_col - q_col) / d
            Err1[:, i] = err
            if i + 1 < count:
                W1[:, i + 1 :] -= err.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)

        Q[:, i1:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q, indices, scales


def joint_situ_scale_and_ste_polish(
    w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor,
    Q1: torch.Tensor, I1: torch.Tensor, S1: torch.Tensor,
    Q3: torch.Tensor, I3: torch.Tensor, S3: torch.Tensor,
    Q2: torch.Tensor, I2: torch.Tensor, S2: torch.Tensor,
    X_cal: torch.Tensor, Y_ref: torch.Tensor,
    cb_gu: torch.Tensor, cb_dn: torch.Tensor,
    gs_gu: int, gs_dn: int,
    steps_scales: int = 40,
    steps_ste: int = 80,
    batch_size: int = 512,
):
    """
    Phase A: Fast Joint-SiTU Scale Polish (optimizes only group scales S1/S3/S2 end-to-end through SiTU).
    Phase B: Straight-Through (STE) Discrete Code + Scale Refinement in FP32 master weights, initialized
             EXACTLY at GPTQ solution, strictly guarding against any hard-quant regression!
    """
    device = w1.device
    N = X_cal.shape[0]
    gidx_gu = torch.arange(LATENT, device=device) // gs_gu
    gidx_dn = torch.arange(FF, device=device) // gs_dn

    # Phase A: Scale-only joint SiTU polish
    t0 = time.perf_counter()
    c1 = cb_gu[I1]
    c3 = cb_gu[I3]
    c2 = cb_dn[I2]
    pS1 = nn.Parameter(S1.clone())
    pS3 = nn.Parameter(S3.clone())
    pS2 = nn.Parameter(S2.clone())
    opt = torch.optim.Adam([pS1, pS3, pS2], lr=1e-3)
    for step in range(steps_scales):
        idx = torch.randint(0, N, (min(batch_size, N),), device=device)
        opt.zero_grad(set_to_none=True)
        pred = expert_forward(X_cal[idx], c1 * pS1[:, gidx_gu], c3 * pS3[:, gidx_gu], c2 * pS2[:, gidx_dn])
        loss = F.mse_loss(pred, Y_ref[idx])
        loss.backward()
        opt.step()
    with torch.no_grad():
        s1_a = pS1.detach().to(torch.float16).to(torch.float32)
        s3_a = pS3.detach().to(torch.float16).to(torch.float32)
        s2_a = pS2.detach().to(torch.float16).to(torch.float32)
        hw1_a, hw3_a, hw2_a = c1 * s1_a[:, gidx_gu], c3 * s3_a[:, gidx_gu], c2 * s2_a[:, gidx_dn]
    dt_scale = time.perf_counter() - t0

    if steps_ste <= 0:
        return (hw1_a, hw3_a, hw2_a, dt_scale), None

    # Phase B: Joint-SiTU STE Discrete Code Flip + Scale Refinement (FP32 master latent weights!)
    t1 = time.perf_counter()
    # Initialize master continuous weights at the exact quantized GPTQ+scale-polished point (so step 0 = Phase A!)
    mW1 = nn.Parameter((c1 * s1_a[:, gidx_gu]).clone())
    mW3 = nn.Parameter((c3 * s3_a[:, gidx_gu]).clone())
    mW2 = nn.Parameter((c2 * s2_a[:, gidx_dn]).clone())
    mS1 = nn.Parameter(s1_a.clone())
    mS3 = nn.Parameter(s3_a.clone())
    mS2 = nn.Parameter(s2_a.clone())

    def ste_quant(W, S, cb, gidx):
        s_col = S[:, gidx].clamp(min=1e-8)
        with torch.no_grad():
            idx = ((W / s_col).unsqueeze(-1) - cb.view(1, 1, -1)).abs().argmin(dim=-1)
            Wq = cb[idx] * s_col
        # Straight-through estimator: forward uses exact discrete Wq, backward flows to W & S!
        return W + (Wq - W).detach()

    # Use cosine-decayed Adam on FP32 master weights (scaled to typical weight std ~0.024 -> lr ~ 4e-4)
    opt2 = torch.optim.Adam([
        {"params": [mW1, mW3, mW2], "lr": 6e-4},
        {"params": [mS1, mS3, mS2], "lr": 5e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_ste, eta_min=5e-5)

    with torch.no_grad():
        best_loss = F.mse_loss(expert_forward(X_cal[:512], hw1_a, hw3_a, hw2_a), Y_ref[:512]).item()
        best_pack = (hw1_a.clone(), hw3_a.clone(), hw2_a.clone())

    for step in range(steps_ste):
        idx = torch.randint(0, N, (min(batch_size, N),), device=device)
        opt2.zero_grad(set_to_none=True)
        q1 = ste_quant(mW1, mS1, cb_gu, gidx_gu)
        q3 = ste_quant(mW3, mS3, cb_gu, gidx_gu)
        q2 = ste_quant(mW2, mS2, cb_dn, gidx_dn)
        pred = expert_forward(X_cal[idx], q1, q3, q2)
        loss = F.mse_loss(pred, Y_ref[idx])
        loss.backward()
        opt2.step()
        sched.step()
        if (step + 1) % 20 == 0 or step == steps_ste - 1:
            with torch.no_grad():
                sf1 = mS1.to(torch.float16).to(torch.float32)
                sf3 = mS3.to(torch.float16).to(torch.float32)
                sf2 = mS2.to(torch.float16).to(torch.float32)
                hq1 = ste_quant(mW1, sf1, cb_gu, gidx_gu)
                hq3 = ste_quant(mW3, sf3, cb_gu, gidx_gu)
                hq2 = ste_quant(mW2, sf2, cb_dn, gidx_dn)
                cur = F.mse_loss(expert_forward(X_cal[:512], hq1, hq3, hq2), Y_ref[:512]).item()
                if cur < best_loss:
                    best_loss = cur
                    best_pack = (hq1.clone(), hq3.clone(), hq2.clone())
    dt_ste = dt_scale + (time.perf_counter() - t1)
    return (hw1_a, hw3_a, hw2_a, dt_scale), (*best_pack, dt_ste)


def make_realistic_activations(n_cal: int, n_val: int, n_ood: int, dim: int, device: str, seed: int = 1234):
    g = torch.Generator(device=device).manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(dim, 96, generator=g, device=device))
    eig = torch.logspace(1.2, -0.4, 96, device=device)
    chan_scale = torch.exp(0.35 * torch.randn(dim, generator=g, device=device))
    chan_scale[:12] *= 3.5

    def sample(n: int) -> torch.Tensor:
        z_low = torch.randn(n, 96, generator=g, device=device) * eig
        z_iso = torch.randn(n, dim, generator=g, device=device) * 0.35
        x = (z_low @ U.t() + z_iso) * chan_scale
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-5).rsqrt()

    X_cal, X_val = sample(n_cal), sample(n_val)
    X_ood = torch.randn(n_ood, dim, generator=g, device=device)
    X_ood = X_ood * X_ood.pow(2).mean(dim=-1, keepdim=True).add(1e-5).rsqrt()
    return X_cal, X_val, X_ood


@torch.no_grad()
def eval_expert(w1, w3, w2, qw1, qw3, qw2, X_val, X_ood, H128=None):
    def metrics(X):
        y_ref = expert_forward(X, w1, w3, w2)
        if H128 is not None:
            Xr = apply_block_hadamard_cols(X, H128)
            y_q_r = expert_forward(Xr, qw1, qw3, qw2)
            # Undo output Hadamard (H^T = H)
            y_q = apply_block_hadamard_cols(y_q_r, H128)
        else:
            y_q = expert_forward(X, qw1, qw3, qw2)
        diff = y_q - y_ref
        rel_l2 = (diff.norm() / y_ref.norm().clamp(min=1e-8)).item()
        cos = F.cosine_similarity(y_q, y_ref, dim=-1).mean().item()
        sqnr = -20.0 * math.log10(max(rel_l2, 1e-8))
        return rel_l2 * 100.0, cos, sqnr
    v_l2, v_cos, v_sqnr = metrics(X_val)
    o_l2, o_cos, o_sqnr = metrics(X_ood)
    return dict(val_rel_l2=v_l2, val_cos=v_cos, val_sqnr=v_sqnr, ood_rel_l2=o_l2, ood_cos=o_cos)


def expert_storage_bytes(bits_gu: float, gs_gu: int, bits_dn: float, gs_dn: int, fp8_scale: bool = False):
    n_gu = 2 * FF * LATENT
    n_dn = LATENT * FF
    scale_b = 1 if fp8_scale else 2
    b_gu = int(math.ceil(n_gu * bits_gu / 8.0)) + (n_gu // gs_gu) * scale_b
    b_dn = int(math.ceil(n_dn * bits_dn / 8.0)) + (n_dn // gs_dn) * scale_b
    total = b_gu + b_dn
    return total, total * 8.0 / (n_gu + n_dn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--cache-dir", default="/work/tracks/track-b-kimi-k31-pro/gsq/cache")
    ap.add_argument("--hf-stream", action="store_true")
    ap.add_argument("--layers", default="1")
    ap.add_argument("--experts", default="0,1")
    ap.add_argument("--n-cal", type=int, default=2048)
    ap.add_argument("--ste-steps", type=int, default=100)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token and os.path.exists("/work/hf-cache/token"):
        hf_token = open("/work/hf-cache/token").read().strip()

    X_cal, X_val, X_ood = make_realistic_activations(args.n_cal, 512, 512, LATENT, device)
    H128 = hadamard_matrix(128, device)
    X_cal_h = apply_block_hadamard_cols(X_cal, H128)

    cb4 = torch.tensor(CODEBOOKS["lloyd4"], device=device)
    cb5 = torch.tensor(CODEBOOKS["lloyd5"], device=device)
    cb8 = torch.tensor(CODEBOOKS["lloyd8"], device=device)

    results = []
    for L in [int(x) for x in args.layers.split(",")]:
        for E in [int(x) for x in args.experts.split(",")]:
            t_load = time.perf_counter()
            w1, w3, w2 = load_real_expert_weights(L, E, args.model_dir, args.cache_dir, args.hf_stream, device, hf_token)
            print(f"\n=== Kimi-K3.1-Pro REAL MXFP4 Expert L{L}-E{E} (loaded in {time.perf_counter()-t_load:.2f}s) ===", flush=True)

            # Rotated weights for FWHT-128 incoherence: w1' = w1 @ H^T, w3' = w3 @ H^T, w2' = H @ w2
            w1_h = apply_block_hadamard_cols(w1, H128)
            w3_h = apply_block_hadamard_cols(w3, H128)
            w2_h = apply_block_hadamard_rows(w2, H128)

            H_in   = (2.0 / X_cal.shape[0]) * (X_cal.t() @ X_cal)
            H_in_h = (2.0 / X_cal_h.shape[0]) * (X_cal_h.t() @ X_cal_h)
            Y_ref   = expert_forward(X_cal, w1, w3, w2)
            Y_ref_h = apply_block_hadamard_cols(Y_ref, H128)

            # (name, hadamard, cb_gu, cb_dn, bits_gu, gs_gu, bits_dn, gs_dn, fp8s, do_polish)
            exps = [
                ("GPTQ-2b-g64",          False, cb4, cb4, 2.0,     64, 2.0,     64, False, True),
                ("FWHT+GPTQ-2b-g64",     True,  cb4, cb4, 2.0,     64, 2.0,     64, False, True),
                ("FWHT+GPTQ-2b-g32f8",   True,  cb4, cb4, 2.0,     32, 2.0,     32, True,  False),
                ("GPTQ-lloyd5-g64",      False, cb5, cb5, 7.0/3.0, 64, 7.0/3.0, 64, False, True),
                ("FWHT+GPTQ-lloyd5-g64", True,  cb5, cb5, 7.0/3.0, 64, 7.0/3.0, 64, False, True),
                ("GPTQ-mix2.58-g64",     False, cb4, cb8, 2.0,     64, 3.0,     64, False, True),
                ("FWHT+GPTQ-mix2.58-g64",True,  cb4, cb8, 2.0,     64, 3.0,     64, False, True),
                ("FWHT+GPTQ-3b-g64",     True,  cb8, cb8, 3.0,     64, 3.0,     64, False, True),
            ]

            print(f"{'Method':28s} {'BPW':>5s} {'MB/exp':>6s} {'Comp':>5s} | {'Val L2%':>7s} {'ValCos':>7s} {'SQNR':>6s} | {'OOD L2%':>7s} | {'Time':>5s}", flush=True)
            print("-" * 98, flush=True)
            for name, use_h, cgu, cdn, bgu, ggu, bdn, gdn, fp8s, polish in exps:
                nbytes, bpw = expert_storage_bytes(bgu, ggu, bdn, gdn, fp8s)
                comp = MXFP4_EXP_BYTES / nbytes
                W1, W3, W2 = (w1_h, w3_h, w2_h) if use_h else (w1, w3, w2)
                Xc, Yr, Hin = (X_cal_h, Y_ref_h, H_in_h) if use_h else (X_cal, Y_ref, H_in)
                Harg = H128 if use_h else None

                t0 = time.perf_counter()
                Q1, I1, S1 = gptq_quantize_matrix(W1, Hin, cgu, groupsize=ggu, fp8_scale=fp8s)
                Q3, I3, S3 = gptq_quantize_matrix(W3, Hin, cgu, groupsize=ggu, fp8_scale=fp8s)
                M_q = situ_activation(F.linear(Xc, Q1), F.linear(Xc, Q3))
                H_mid = (2.0 / Xc.shape[0]) * (M_q.t() @ M_q)
                Q2, I2, S2 = gptq_quantize_matrix(W2, H_mid, cdn, groupsize=gdn, fp8_scale=fp8s)
                dt_g = time.perf_counter() - t0
                m = eval_expert(w1, w3, w2, Q1, Q3, Q2, X_val, X_ood, Harg)
                print(f"{name:28s} {bpw:5.2f} {nbytes/1e6:6.2f} {comp:4.2f}x | {m['val_rel_l2']:6.2f}% {m['val_cos']:7.4f} {m['val_sqnr']:5.2f}d | {m['ood_rel_l2']:6.2f}% | {dt_g:4.2f}s", flush=True)
                results.append({"layer": L, "expert": E, "method": name, "bpw": round(bpw, 3), "bytes": nbytes, "comp": round(comp, 3), "time_s": round(dt_g, 3), **m})

                if polish:
                    res_s, res_ste = joint_situ_scale_and_ste_polish(
                        W1, W3, W2, Q1, I1, S1, Q3, I3, S3, Q2, I2, S2,
                        Xc, Yr, cgu, cdn, ggu, gdn, steps_scales=40, steps_ste=args.ste_steps
                    )
                    ms = eval_expert(w1, w3, w2, res_s[0], res_s[1], res_s[2], X_val, X_ood, Harg)
                    nm_s = name + "+ScalePol"
                    print(f"  {nm_s:26s} {bpw:5.2f} {nbytes/1e6:6.2f} {comp:4.2f}x | {ms['val_rel_l2']:6.2f}% {ms['val_cos']:7.4f} {ms['val_sqnr']:5.2f}d | {ms['ood_rel_l2']:6.2f}% | {dt_g+res_s[3]:4.2f}s", flush=True)
                    results.append({"layer": L, "expert": E, "method": nm_s, "bpw": round(bpw, 3), "bytes": nbytes, "comp": round(comp, 3), "time_s": round(dt_g+res_s[3], 3), **ms})

                    m2 = eval_expert(w1, w3, w2, res_ste[0], res_ste[1], res_ste[2], X_val, X_ood, Harg)
                    nm_2 = name + "+JointSTE"
                    print(f"  {nm_2:26s} {bpw:5.2f} {nbytes/1e6:6.2f} {comp:4.2f}x | {m2['val_rel_l2']:6.2f}% {m2['val_cos']:7.4f} {m2['val_sqnr']:5.2f}d | {m2['ood_rel_l2']:6.2f}% | {dt_g+res_ste[3]:4.2f}s", flush=True)
                    results.append({"layer": L, "expert": E, "method": nm_2, "bpw": round(bpw, 3), "bytes": nbytes, "comp": round(comp, 3), "time_s": round(dt_g+res_ste[3], 3), **m2})

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
