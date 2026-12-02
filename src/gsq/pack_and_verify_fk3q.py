#!/usr/bin/env python3
"""
End-to-End Real-Weight Verification:
  Real Kimi-K3.1-Pro MXFP4 expert -> FWHT-128 + GPTQ-mix2.58 -> exact 10,665,984 B FK3Q binary
  -> live SM121 Blackwell CUDA kernel (libfk3q_sm121.so) -> parity vs PyTorch & real MXFP4!
"""
import ctypes
import math
import os
import time
import torch
import torch.nn.functional as F

from fk3q_core import (
    CODEBOOKS, FF, LATENT, MXFP4_EXP_BYTES, SITU_BETA, SITU_LINEAR_BETA,
    apply_block_hadamard_cols, apply_block_hadamard_rows, expert_forward,
    gptq_quantize_matrix, hadamard_matrix, load_real_expert_weights,
    make_realistic_activations, situ_activation,
)

FK3Q_BYTES = 10_665_984


def pack_2bit_v4(indices: torch.Tensor) -> bytes:
    """Pack [rows, cols] uint8/int64 in {0..3} -> 16 weights per little-endian uint32."""
    idx = indices.to(torch.int64).reshape(-1, 16)
    shifts = torch.arange(0, 32, 2, device=idx.device, dtype=torch.int64)
    words = ((idx & 3) << shifts).sum(dim=1).to(torch.int32)
    return words.cpu().numpy().tobytes()


def pack_3bit_v4(indices: torch.Tensor) -> bytes:
    """Pack [rows, 3072] in {0..7} -> per row: 3 contiguous uint32[96] planes (p0, p1, p2).
    Each half-group of 32 weights -> 4 x 24-bit chunks -> 3 uint32 words (u0, u1, u2)."""
    rows, cols = indices.shape
    nhg = cols // 32  # 96
    # [rows, 96, 4, 8]
    idx = indices.to(torch.int64).reshape(rows, nhg, 4, 8)
    shifts = torch.arange(0, 24, 3, device=idx.device, dtype=torch.int64)
    ch = ((idx & 7) << shifts).sum(dim=-1)  # [rows, 96, 4], each 24-bit int
    c0, c1, c2, c3 = ch[..., 0], ch[..., 1], ch[..., 2], ch[..., 3]
    u0 = (c0 | ((c1 & 0xFF) << 24)) & 0xFFFFFFFF
    u1 = ((c1 >> 8) | ((c2 & 0xFFFF) << 16)) & 0xFFFFFFFF
    u2 = ((c2 >> 16) | (c3 << 8)) & 0xFFFFFFFF
    # Per row: [u0[0..95], u1[0..95], u2[0..95]] -> shape [rows, 3, 96]
    planes = torch.stack([u0, u1, u2], dim=1).to(torch.uint32)
    return planes.cpu().numpy().tobytes()


def pack_fk3q_blob(I1, S1, I3, S3, I2, S2) -> bytes:
    w1q = pack_2bit_v4(I1)
    w1s = S1.to(torch.float16).contiguous().cpu().numpy().tobytes()
    w3q = pack_2bit_v4(I3)
    w3s = S3.to(torch.float16).contiguous().cpu().numpy().tobytes()
    w2q = pack_3bit_v4(I2)
    w2s = S2.to(torch.float16).contiguous().cpu().numpy().tobytes()
    blob = w1q + w1s + w3q + w3s + w2q + w2s
    assert len(blob) == FK3Q_BYTES, f"Bad FK3Q size {len(blob)} != {FK3Q_BYTES}"
    return blob


def main():
    device = "cuda"
    lib = ctypes.CDLL("/work/tracks/track-b-kimi-k31-pro/gsq/libfk3q_sm121.so")
    lib.fk3q_run_expert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
    lib.fk3q_run_expert.restype = ctypes.c_int

    X_cal, X_val, _ = make_realistic_activations(2048, 64, 64, LATENT, device)
    H128 = hadamard_matrix(128, device)
    X_cal_h = apply_block_hadamard_cols(X_cal, H128)
    H_in_h = (2.0 / X_cal_h.shape[0]) * (X_cal_h.t() @ X_cal_h)
    cb4 = torch.tensor(CODEBOOKS["lloyd4"], device=device)
    cb8 = torch.tensor(CODEBOOKS["lloyd8"], device=device)

    for L in (1, 45):
        w1, w3, w2 = load_real_expert_weights(
            L, 0, "/work/models/kimi-k3.1-pro",
            "/work/tracks/track-b-kimi-k31-pro/gsq/cache", True, device
        )
        w1_h = apply_block_hadamard_cols(w1, H128)
        w3_h = apply_block_hadamard_cols(w3, H128)
        w2_h = apply_block_hadamard_rows(w2, H128)

        t0 = time.perf_counter()
        Q1, I1, S1 = gptq_quantize_matrix(w1_h, H_in_h, cb4, groupsize=64)
        Q3, I3, S3 = gptq_quantize_matrix(w3_h, H_in_h, cb4, groupsize=64)
        M_q = situ_activation(F.linear(X_cal_h, Q1), F.linear(X_cal_h, Q3))
        H_mid = (2.0 / X_cal_h.shape[0]) * (M_q.t() @ M_q)
        Q2, I2, S2 = gptq_quantize_matrix(w2_h, H_mid, cb8, groupsize=64)
        dt_q = time.perf_counter() - t0

        blob = pack_fk3q_blob(I1, S1, I3, S3, I2, S2)
        slab = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)

        # PyTorch exact FK3Q reference & original real MXFP4 reference
        with torch.no_grad():
            X_test = X_val[:13].contiguous()  # test odd n_tok=13 (4+4+4+1 chunks!)
            y_mxfp4 = expert_forward(X_test, w1, w3, w2)
            y_pt_q = apply_block_hadamard_cols(
                expert_forward(apply_block_hadamard_cols(X_test, H128), Q1, Q3, Q2), H128
            )
            y_cuda = torch.empty_like(X_test)
            ok = lib.fk3q_run_expert(
                slab.data_ptr(), X_test.data_ptr(), y_cuda.data_ptr(),
                X_test.shape[0], SITU_BETA, SITU_LINEAR_BETA
            )
            assert ok == 1
            err = (y_cuda - y_pt_q).abs().max().item()
            rel_kern = ((y_cuda - y_pt_q).norm() / y_pt_q.norm()).item()
            rel_mxfp4 = ((y_cuda - y_mxfp4).norm() / y_mxfp4.norm()).item()
            cos_mxfp4 = F.cosine_similarity(y_cuda, y_mxfp4, dim=-1).mean().item()
            sqnr = -20.0 * math.log10(max(rel_mxfp4, 1e-8))
            print(
                f"L{L}-E0 E2E REAL MXFP4 -> FK3Q ({len(blob):,} B, 1.65x) -> SM121 CUDA (n_tok=13): "
                f"kernel_max_err={err:.2e} kernel_rel={rel_kern:.2e} | "
                f"vs REAL MXFP4: rel_L2={rel_mxfp4*100:.2f}% cos={cos_mxfp4:.4f} SQNR={sqnr:.2f}dB (quant={dt_q:.2f}s)"
            )
            assert err < 5e-4 and rel_kern < 1e-4, f"Kernel mismatch! err={err} rel={rel_kern}"
    print("ALL REAL-WEIGHT FK3Q-mix2.58 E2E SM121 CUDA CHECKS PASSED!")


if __name__ == "__main__":
    main()
