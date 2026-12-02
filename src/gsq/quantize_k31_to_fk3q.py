#!/usr/bin/env python3
"""
High-Speed Batched GB10 Quantizer: Kimi-K3.1-Pro MXFP4 -> FK3Q-mix2.58 (10,665,984 B/expert).

Features:
  - Batches B=16..32 experts simultaneously into one [B*rows, cols] GPTQ Cholesky pass -> saturates all 48 GB10 SMs!
  - Uses exact captured real latent activations (from DS4_K3_DUMP_LATENT=<dir>/L{l}_x.f32) when available,
    or realistic RMS-normalized calibration activations for dry-run/benchmarking.
  - Emits one 4 KiB-page-aligned packed shard per MoE layer (896 x 10,665,984 B = 9.557 GB/layer; 879 GB total)
    so EVERY FK3X O_DIRECT read is naturally 4 KiB-aligned (Case 1 ZERO-COPY, ZERO-memmove!)
  - Writes a complete FK3X v2 binary index (record_bytes = 10,665,984) directly loadable by ds4-kimi-spark!

Usage (benchmark batched speed on 16 synthetic/real experts):
  python3 quantize_k31_to_fk3q.py --bench-batch 16

Usage (production per-layer quantization on spark once K3.1 shards + latent dumps are ready):
  python3 quantize_k31_to_fk3q.py --model-dir /work/models/kimi-k3.1-pro \
      --latent-dir /work/tracks/track-b-kimi-k31-pro/calib_latents \
      --out-dir /work/models/kimi-k3.1-pro-fk3q \
      --layers 1-92 --batch-size 16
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

from fk3q_core import (
    CODEBOOKS, FF, LATENT, MXFP4_EXP_BYTES, SITU_BETA, SITU_LINEAR_BETA,
    apply_block_hadamard_cols, apply_block_hadamard_rows, dequant_mxfp4,
    hadamard_matrix, make_realistic_activations, situ_activation,
)
from pack_and_verify_fk3q import FK3Q_BYTES, pack_2bit_v4, pack_3bit_v4

NUM_LAYERS = 92
NUM_EXPERTS = 896
GROUP_SIZE = 32


@torch.no_grad()
def encode_ue4m4(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode positive FP32 scales -> uint8 UE4M4 (bias=15, subnormal e=0: m*2^-18, normal e=1..15: 2^(e-15)*(1+m/16)).
    Matches CUDA k3_fk3q_dec_ue4m4 bit-for-bit! Returns (codes_u8, decoded_f32)."""
    s_pos = s.float().clamp(min=0.0, max=1.9375)
    # Subnormal threshold: e=1, m=0 is 2^-14 = 6.103515625e-5; midpoint to e=0,m=15 (5.7220459e-5) is 5.9127808e-5
    is_sub = s_pos < 5.91278076171875e-5
    # Subnormal: m = round(s / 2^-18) in 0..15
    m_sub = torch.round(s_pos * 262144.0).clamp(0, 15).to(torch.int32)
    # Normal: e_unbiased in -14..0 -> e = e_unbiased + 15 in 1..15
    s_safe = s_pos.clamp(min=6.103515625e-5)
    e_unb = torch.floor(torch.log2(s_safe)).clamp(-14.0, 0.0)
    m_norm = torch.round((s_safe / torch.exp2(e_unb) - 1.0) * 16.0)
    carry = m_norm >= 16.0
    e_unb = torch.where(carry, (e_unb + 1.0).clamp(max=0.0), e_unb)
    m_norm = torch.where(carry, torch.zeros_like(m_norm), m_norm.clamp(0.0, 15.0))
    # Clamp overflow above max normal (e_unb==0 and carry) -> (e=15, m=15)
    over = (s_pos >= 1.9375)
    e_code = torch.where(over, torch.full_like(e_unb, 15.0), e_unb + 15.0).to(torch.int32)
    m_code = torch.where(over, torch.full_like(m_norm, 15.0), m_norm).to(torch.int32)
    code_norm = (e_code << 4) | m_code
    code = torch.where(is_sub, m_sub, code_norm).to(torch.uint8)
    # Exact bit-identical decode matching CUDA k3_fk3q_dec_ue4m4
    e_d = (code.to(torch.int32) >> 4)
    m_d = (code.to(torch.int32) & 15)
    val_sub = m_d.float() * 3.814697265625e-6
    val_norm = torch.exp2((e_d - 15).float()) * (1.0 + m_d.float() * 0.0625)
    decoded = torch.where(e_d == 0, val_sub, val_norm)
    return code, decoded


@torch.no_grad()
def cholesky_hinv(H_in: torch.Tensor, percdamp: float = 0.05) -> torch.Tensor:
    H = H_in.clone().float()
    cols = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=H.device)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    return torch.linalg.cholesky(H, upper=True)


@torch.no_grad()
def fit_group_scale_fast(W_grp: torch.Tensor, cb: torch.Tensor, mids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized 4-step Lloyd-Max per-row scale fit for [N_rows, 32] -> (UE4M4 uint8 codes, decoded FP32 scales)."""
    rms = W_grp.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    cb_rms = cb.pow(2).mean().sqrt().clamp(min=1e-8)
    scale = rms / cb_rms
    for _ in range(4):
        idx = torch.bucketize(W_grp / scale.clamp(min=1e-8), mids)
        q = cb[idx]
        denom = q.pow(2).sum(dim=1, keepdim=True).clamp(min=1e-8)
        scale = ((W_grp * q).sum(dim=1, keepdim=True) / denom).clamp(min=1e-8)
    return encode_ue4m4(scale.squeeze(1))


@torch.no_grad()
def gptq_batched_precomputed_hinv(
    W_in: torch.Tensor,
    Hinv: torch.Tensor,
    codebook: torch.Tensor,
    groupsize: int = 32,
    blocksize: int = 128,
):
    """
    Batched GPTQ over stacked [B * rows, cols] sharing Hinv [cols, cols].
    Returns (Q [B*rows, cols], indices [B*rows, cols] uint8, scale_codes [B*rows, cols//groupsize] uint8 UE4M4).
    """
    W = W_in.clone().float()
    total_rows, cols = W.shape
    device = W.device
    ng = cols // groupsize
    Q = torch.empty_like(W)
    scales = torch.empty((total_rows, ng), dtype=torch.float32, device=device)
    scale_u8 = torch.empty((total_rows, ng), dtype=torch.uint8, device=device)
    indices = torch.empty((total_rows, cols), dtype=torch.uint8, device=device)
    mids = (0.5 * (codebook[:-1] + codebook[1:])).contiguous()

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            if col_idx % groupsize == 0:
                g = col_idx // groupsize
                if col_idx + groupsize <= i2:
                    W_grp = W1[:, i : i + groupsize]
                else:
                    W_grp = torch.cat([W1[:, i:], W[:, i2 : col_idx + groupsize]], dim=1)
                su8, sf32 = fit_group_scale_fast(W_grp, codebook, mids)
                scale_u8[:, g] = su8
                scales[:, g] = sf32
            g = col_idx // groupsize
            s = scales[:, g].clamp(min=1e-8)
            w_col = W1[:, i]
            d = Hinv1[i, i]
            idx = torch.bucketize(w_col / s, mids)
            q_col = codebook[idx] * s
            Q1[:, i] = q_col
            indices[:, col_idx] = idx.to(torch.uint8)
            err = (w_col - q_col) / d
            Err1[:, i] = err
            if i + 1 < count:
                W1[:, i + 1 :].addmm_(err.unsqueeze(1), Hinv1[i, i + 1 :].unsqueeze(0), alpha=-1.0)

        Q[:, i1:i2] = Q1
        if i2 < cols:
            W[:, i2:].addmm_(Err1, Hinv[i1:i2, i2:], alpha=-1.0)

    return Q, indices, scale_u8


@torch.no_grad()
def cholesky_hinv_batched(H_in: torch.Tensor, percdamp: float = 0.05) -> torch.Tensor:
    """Exact batched Cholesky Hinv for [B, C, C] (or [C, C]) in ONE GPU call."""
    H = H_in.clone().float()
    if H.ndim == 2:
        return cholesky_hinv(H, percdamp)
    B, cols, _ = H.shape
    diag_idx = torch.arange(cols, device=H.device)
    dvals = H[:, diag_idx, diag_idx]  # [B, C]
    dead = dvals == 0
    dvals = torch.where(dead, torch.ones_like(dvals), dvals)
    damp = percdamp * dvals.mean(dim=-1, keepdim=True)  # [B, 1]
    H[:, diag_idx, diag_idx] = dvals + damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    return torch.linalg.cholesky(H, upper=True)


@torch.no_grad()
def gptq_bmm_per_expert(
    W_in: torch.Tensor,
    Hinv: torch.Tensor,
    codebook: torch.Tensor,
    groupsize: int = 32,
    blocksize: int = 128,
):
    """
    100% exact per-expert batched GPTQ over W_in [B, rows, cols] with per-expert Hinv [B, cols, cols]!
    Uses torch.bmm so all B experts run simultaneously across all 48 GB10 SMs with ZERO approximation!
    """
    W = W_in.clone().float()
    B, rows, cols = W.shape
    device = W.device
    ng = cols // groupsize
    scales = torch.empty((B, rows, ng), dtype=torch.float32, device=device)
    scale_u8 = torch.empty((B, rows, ng), dtype=torch.uint8, device=device)
    indices = torch.empty((B, rows, cols), dtype=torch.uint8, device=device)
    mids = (0.5 * (codebook[:-1] + codebook[1:])).contiguous()

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2]  # [B, count, count]

        for i in range(count):
            col_idx = i1 + i
            if col_idx % groupsize == 0:
                g = col_idx // groupsize
                if col_idx + groupsize <= i2:
                    W_grp = W1[:, :, i : i + groupsize]
                else:
                    W_grp = torch.cat([W1[:, :, i:], W[:, :, i2 : col_idx + groupsize]], dim=2)
                su8, sf32 = fit_group_scale_fast(W_grp.reshape(B * rows, groupsize), codebook, mids)
                scale_u8[:, :, g] = su8.reshape(B, rows)
                scales[:, :, g] = sf32.reshape(B, rows)
            g = col_idx // groupsize
            s = scales[:, :, g].clamp(min=1e-8)          # [B, rows]
            w_col = W1[:, :, i]                          # [B, rows]
            d = Hinv1[:, i, i].unsqueeze(1)              # [B, 1]
            idx = torch.bucketize(w_col / s, mids)
            q_col = codebook[idx] * s
            indices[:, :, col_idx] = idx.to(torch.uint8)
            err = (w_col - q_col) / d                    # [B, rows]
            Err1[:, :, i] = err
            if i + 1 < count:
                W1[:, :, i + 1 :].baddbmm_(err.unsqueeze(2), Hinv1[:, i, i + 1 :].unsqueeze(1), alpha=-1.0)

        if i2 < cols:
            W[:, :, i2:].baddbmm_(Err1, Hinv[:, i1:i2, i2:], alpha=-1.0)

    return indices, scale_u8


@torch.no_grad()
def quantize_expert_batch(
    w1_list: list[torch.Tensor],
    w3_list: list[torch.Tensor],
    w2_list: list[torch.Tensor],
    X_cal_h: torch.Tensor,
    Hinv_in: torch.Tensor,
    H128: torch.Tensor,
    cb4: torch.Tensor,
    cb8: torch.Tensor,
    percdamp: float = 0.05,
) -> list[bytes]:
    """
    Quantize a batch of B experts simultaneously into exact 10,665,984 B FK3Q-v2 (g=32 UE4M4 + zero-cost neuron-perm actorder).
    - w1 & w3 of all B experts share Hinv_in -> ONE [2*B*3072, 3584] GPTQ pass!
    - Zero-cost intermediate neuron permutation: each expert sorts its 3072 SiTU neurons by descending diag(H_mid_e),
      permuting rows of (w1, w3) and columns of w2 identically (mathematically exact identity, 0 runtime cost!).
    - w2 of all B experts use EXACT per-expert permuted H_mid_e via batched [B, 3072, 3072] Cholesky + torch.bmm!
    """
    B = len(w1_list)
    # 1. Rotate w1 & w3 by FWHT-128 on columns and stack [2*B*FF, LATENT]
    w13_stack = torch.cat(
        [apply_block_hadamard_cols(w, H128) for w in w1_list]
        + [apply_block_hadamard_cols(w, H128) for w in w3_list],
        dim=0,
    )
    Q13, I13, S13 = gptq_batched_precomputed_hinv(w13_stack, Hinv_in, cb4, groupsize=GROUP_SIZE)
    del w13_stack

    # 2. Compute exact per-expert intermediate SiTU Hessians [B, FF, FF], sort neurons by descending diag(H_mid),
    #    and run ONE batched bmm GPTQ for all B permuted w2!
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
        w2_stack[b] = apply_block_hadamard_rows(w2_list[b], H128)[:, perm]
    del Q13

    Hinv_mid_all = cholesky_hinv_batched(H_mid_all, percdamp=percdamp)
    del H_mid_all
    I2_all, S2_all = gptq_bmm_per_expert(w2_stack, Hinv_mid_all, cb8, groupsize=GROUP_SIZE)
    del w2_stack, Hinv_mid_all

    blobs = []
    for b in range(B):
        r1a, r1b = b * FF, (b + 1) * FF
        r3a, r3b = (B + b) * FF, (B + b + 1) * FF
        perm = perms[b]
        blob = (
            pack_2bit_v4(I13[r1a:r1b][perm]) + S13[r1a:r1b][perm].contiguous().cpu().numpy().tobytes()
            + pack_2bit_v4(I13[r3a:r3b][perm]) + S13[r3a:r3b][perm].contiguous().cpu().numpy().tobytes()
            + pack_3bit_v4(I2_all[b]) + S2_all[b].contiguous().cpu().numpy().tobytes()
        )
        assert len(blob) == FK3Q_BYTES, f"Bad FK3Q blob len {len(blob)} != {FK3Q_BYTES}"
        blobs.append(blob)
    return blobs


def load_layer_latents(latent_dir: str | None, layer: int, max_tokens: int, device: str, holdout_mod: int = 10) -> torch.Tensor:
    if latent_dir:
        p = os.path.join(latent_dir, f"L{layer}_x.f32")
        if os.path.exists(p) and os.path.getsize(p) >= LATENT * 4 * 256:
            arr = np.fromfile(p, dtype=np.float32).reshape(-1, LATENT)
            if holdout_mod > 1 and arr.shape[0] >= 1024:
                # Hold out 1/holdout_mod stratified tokens (i % holdout_mod == 0) for strictly disjoint validation
                arr = arr[(np.arange(arr.shape[0]) % holdout_mod) != 0]
            if arr.shape[0] > max_tokens:
                idx = np.linspace(0, arr.shape[0] - 1, max_tokens, dtype=np.int64)
                arr = arr[idx]
            return torch.from_numpy(arr.copy()).to(device)
    X_cal, _, _ = make_realistic_activations(min(max_tokens, 4096), 64, 64, LATENT, device, seed=1000 + layer)
    return X_cal


def write_fk3x_index(out_dir: str, layers_done: list[int], out_index: str, host_prefix: str = ""):
    base_dir = os.path.abspath(out_dir)
    if host_prefix and base_dir.startswith("/work/"):
        base_dir = os.path.join(host_prefix.rstrip("/"), base_dir[len("/work/"):])
    shards = [os.path.join(base_dir, f"layer_{l:02d}.fk3q") for l in sorted(layers_done)]
    layer_to_sid = {l: i for i, l in enumerate(sorted(layers_done))}
    with open(out_index, "wb") as f:
        f.write(struct.pack("<4sIIIIQ", b"FK3X", 2, NUM_LAYERS, NUM_EXPERTS, len(shards), FK3Q_BYTES))
        for sp in shards:
            pb = sp.encode("utf-8")
            f.write(struct.pack("<I", len(pb)))
            f.write(pb)
        for l in range(1, NUM_LAYERS + 1):
            sid = layer_to_sid.get(l, 0xFFFFFFFF)
            for e in range(NUM_EXPERTS):
                off = (e * FK3Q_BYTES) if sid != 0xFFFFFFFF else 0
                f.write(struct.pack("<IQI", sid, off, 1 if sid != 0xFFFFFFFF else 0))
    print(f"Wrote FK3X v2 index ({len(layers_done)}/{NUM_LAYERS} layers, record={FK3Q_BYTES} B, base={base_dir}) -> {out_index}", flush=True)


def run_benchmark(batch_size: int):
    device = "cuda"
    print(f"=== Benchmarking Batched GB10 FK3Q-v2 (g=32 UE4M4 + Neuron-Perm) Quantizer (B={batch_size} experts) ===", flush=True)
    X_cal, _, _ = make_realistic_activations(4096, 64, 64, LATENT, device)
    H128 = hadamard_matrix(128, device)
    X_cal_h = apply_block_hadamard_cols(X_cal, H128)
    H_in_h = (2.0 / X_cal_h.shape[0]) * (X_cal_h.t() @ X_cal_h)
    Hinv_in = cholesky_hinv(H_in_h, percdamp=0.05)
    cb4 = torch.tensor(CODEBOOKS["lloyd4"], device=device)
    cb8 = torch.tensor(CODEBOOKS["lloyd8"], device=device)

    w1s = [torch.randn(FF, LATENT, device=device) * 0.024 for _ in range(batch_size)]
    w3s = [torch.randn(FF, LATENT, device=device) * 0.024 for _ in range(batch_size)]
    w2s = [torch.randn(LATENT, FF, device=device) * 0.024 for _ in range(batch_size)]

    # Warmup + timed run
    _ = quantize_expert_batch(w1s[:2], w3s[:2], w2s[:2], X_cal_h, Hinv_in, H128, cb4, cb8)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    blobs = quantize_expert_batch(w1s, w3s, w2s, X_cal_h, Hinv_in, H128, cb4, cb8)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    per_exp = dt / batch_size
    est_layer_min = per_exp * NUM_EXPERTS / 60.0
    est_full_hr = per_exp * (NUM_LAYERS * NUM_EXPERTS) / 3600.0
    print(
        f"B={batch_size}: {dt:.2f}s total ({per_exp:.3f} s/expert) | "
        f"Est 1 layer (896 exp): {est_layer_min:.2f} min | "
        f"Est FULL 2.8T Kimi-K3.1-Pro (82,432 exp): {est_full_hr:.2f} hrs on 1x Spark!",
        flush=True,
    )


def parse_layers(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def quantize_layers(model_dir: str, latent_dir: str | None, out_dir: str, layers: list[int], batch_size: int, max_tokens: int, percdamp: float = 0.05, host_prefix: str = ""):
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(out_dir, exist_ok=True)
    wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    H128 = hadamard_matrix(128, device)
    cb4 = torch.tensor(CODEBOOKS["lloyd4"], device=device)
    cb8 = torch.tensor(CODEBOOKS["lloyd8"], device=device)

    hdr_cache = {}
    def get_shard(shard):
        if shard not in hdr_cache:
            p = os.path.join(model_dir, shard)
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            hdr_cache[shard] = (f, 8 + hlen, hdr)
        return hdr_cache[shard]

    for L in layers:
        out_shard = os.path.join(out_dir, f"layer_{L:02d}.fk3q")
        if os.path.exists(out_shard) and os.path.getsize(out_shard) == NUM_EXPERTS * FK3Q_BYTES:
            print(f"[L{L:02d}] already complete ({out_shard}), skipping.", flush=True)
            continue
        t_l0 = time.perf_counter()
        X_cal = load_layer_latents(latent_dir, L, max_tokens, device)
        X_cal_h = apply_block_hadamard_cols(X_cal, H128)
        H_in_h = (2.0 / X_cal_h.shape[0]) * (X_cal_h.t() @ X_cal_h)
        Hinv_in = cholesky_hinv(H_in_h, percdamp=percdamp)
        print(f"[L{L:02d}] Quantizing 896 experts (FK3Q-v2 g=32 UE4M4 + Neuron-Perm, N_cal={X_cal.shape[0]}, damp={percdamp}, B={batch_size})...", flush=True)

        tmp_shard = out_shard + ".part"
        with open(tmp_shard, "wb") as out_f:
            for e0 in range(0, NUM_EXPERTS, batch_size):
                e1 = min(e0 + batch_size, NUM_EXPERTS)
                w1s, w3s, w2s = [], [], []
                for e in range(e0, e1):
                    prefix = f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
                    k0 = prefix + "w1.weight_packed"
                    f, base, hdr = get_shard(wm[k0])
                    start = base + hdr[k0]["data_offsets"][0]
                    f.seek(start)
                    blob = f.read(MXFP4_EXP_BYTES)
                    assert len(blob) == MXFP4_EXP_BYTES
                    def sl(a, b): return torch.frombuffer(bytearray(blob[a:b]), dtype=torch.uint8)
                    w1s.append(dequant_mxfp4(sl(0, 5505024), sl(5505024, 5849088), FF, LATENT, device))
                    w2s.append(dequant_mxfp4(sl(5849088, 11354112), sl(11354112, 11698176), LATENT, FF, device))
                    w3s.append(dequant_mxfp4(sl(11698176, 17203200), sl(17203200, 17547264), FF, LATENT, device))
                qblobs = quantize_expert_batch(w1s, w3s, w2s, X_cal_h, Hinv_in, H128, cb4, cb8, percdamp=percdamp)
                for qb in qblobs:
                    out_f.write(qb)
                if (e1 % 128 == 0) or (e1 == NUM_EXPERTS):
                    el = time.perf_counter() - t_l0
                    print(f"  [L{L:02d}] {e1}/896 ({el:.1f}s, {el/e1:.3f}s/exp)", flush=True)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(tmp_shard, out_shard)
        # Close shard handles periodically to avoid holding 96 FDs
        for f, _, _ in hdr_cache.values(): f.close()
        hdr_cache.clear()
        # Update incremental FK3X index after every layer!
        done = [l for l in range(1, NUM_LAYERS + 1)
                if os.path.exists(os.path.join(out_dir, f"layer_{l:02d}.fk3q"))
                and os.path.getsize(os.path.join(out_dir, f"layer_{l:02d}.fk3q")) == NUM_EXPERTS * FK3Q_BYTES]
        write_fk3x_index(out_dir, done, os.path.join(out_dir, "kimi_fk3q.fk3x"), host_prefix=host_prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-batch", type=int, default=0)
    ap.add_argument("--model-dir", default="/work/models/kimi-k3.1-pro")
    ap.add_argument("--latent-dir", default=None)
    ap.add_argument("--out-dir", default="/work/runs/k31/fk3q")
    ap.add_argument("--layers", default="1-92")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--host-prefix", default="$KIMI_DIR")
    args = ap.parse_args()
    if args.bench_batch > 0:
        run_benchmark(args.bench_batch)
        return
    quantize_layers(args.model_dir, args.latent_dir, args.out_dir, parse_layers(args.layers), args.batch_size, args.max_tokens, percdamp=args.damp, host_prefix=args.host_prefix)


if __name__ == "__main__":
    main()
