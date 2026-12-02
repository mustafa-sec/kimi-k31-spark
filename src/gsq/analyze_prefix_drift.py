#!/usr/bin/env python3
"""Measure exact layer-by-layer latent activation & Hessian covariance drift (L1..L92)
between Native MXFP4 (calib_latents) and full 92-layer FK3Q-v2 (calib_latents_fk3q)."""
import argparse
import json
import math
import os
import numpy as np

LATENT = 3584


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dir", default="/work/runs/k31/calib_latents")
    ap.add_argument("--quant-dir", default="/work/runs/k31/calib_latents_fk3q")
    ap.add_argument("--json-out", default="/work/runs/k31/final_fk3q/prefix_drift_92L.json")
    args = ap.parse_args()

    rows = []
    for L in range(1, 93):
        p_nat = os.path.join(args.native_dir, f"L{L}_x.f32")
        p_qnt = os.path.join(args.quant_dir, f"L{L}_x.f32")
        if not (os.path.exists(p_nat) and os.path.exists(p_qnt)):
            continue
        Xn = np.fromfile(p_nat, dtype=np.float32).reshape(-1, LATENT)
        Xq = np.fromfile(p_qnt, dtype=np.float32).reshape(-1, LATENT)
        n = min(Xn.shape[0], Xq.shape[0])
        Xn, Xq = Xn[:n], Xq[:n]
        diff = Xq - Xn
        norm_n = float(np.linalg.norm(Xn))
        norm_q = float(np.linalg.norm(Xq))
        norm_d = float(np.linalg.norm(diff))
        rel = norm_d / max(norm_n, 1e-12)
        sqnr = -20.0 * math.log10(max(rel, 1e-12))
        cos = float(np.sum(Xn * Xq) / max(norm_n * norm_q, 1e-12))
        # Per-channel Hessian diagonal correlation
        dn = np.mean(Xn * Xn, axis=0)
        dq = np.mean(Xq * Xq, axis=0)
        h_corr = float(np.corrcoef(dn, dq)[0, 1])
        rows.append({
            "layer": L,
            "n_tokens": int(n),
            "cos": round(cos, 6),
            "sqnr_db": round(sqnr, 3),
            "rel_drift_pct": round(rel * 100.0, 3),
            "hessian_diag_corr": round(h_corr, 6),
        })
        if L in (1, 2, 5, 12, 23, 35, 45, 56, 68, 80, 88, 92):
            print(
                f"L{L:02d} (n={n}): Cos={cos:.5f} | ActSQNR={sqnr:6.2f} dB | "
                f"RelDrift={rel*100:5.2f}% | H_diag_corr={h_corr:.5f}",
                flush=True,
            )

    summary = {
        "n_layers": len(rows),
        "mean_cos": round(float(np.mean([r["cos"] for r in rows])), 6),
        "min_cos_layer": min(rows, key=lambda r: r["cos"]),
        "max_drift_layer": max(rows, key=lambda r: r["rel_drift_pct"]),
        "layers": rows,
    }
    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nMean 92-layer activation Cos={summary['mean_cos']:.5f} | Min Cos at L{summary['min_cos_layer']['layer']}={summary['min_cos_layer']['cos']:.5f} (RelDrift={summary['min_cos_layer']['rel_drift_pct']:.2f}%)")
    print(f"Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
