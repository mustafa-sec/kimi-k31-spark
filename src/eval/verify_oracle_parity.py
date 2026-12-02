#!/usr/bin/env python3
"""Gate 1 Oracle Parity & Quantization KL Verifier for Kimi-K3.1-Pro.

Modes:
  1) Engine vs PyTorch FP32 Oracle:
     python3 verify_oracle_parity.py \
       --oracle-pt oracle.pt \
       --logits-dir ds4_logits/ \
       --routes-log ds4_routes.log \
       --gate-kl-mean 1e-4 --gate-kl-p99 1e-3

  2) Engine A vs Engine B (e.g. mxfp4-mixed spine or FK3Q vs native q8+MXFP4):
     python3 verify_oracle_parity.py \
       --ref-logits-dir ref_logits/ \
       --test-logits-dir test_logits/ \
       --ref-routes-log ref_routes.log \
       --test-routes-log test_routes.log \
       --gate-kl-mean 1e-2 --gate-kl-p99 5e-2
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


ROUTE_RE = re.compile(r"^route layer (\d+) pos (\d+):(.*)$")


def parse_routes_log(path: Path) -> dict[tuple[int, int], tuple[list[int], list[float]]]:
    routes: dict[tuple[int, int], tuple[list[int], list[float]]] = {}
    for line in path.read_text(errors="replace").splitlines():
        m = ROUTE_RE.match(line.strip())
        if not m:
            continue
        layer = int(m.group(1))
        pos = int(m.group(2))
        ids, wts = [], []
        for tok in m.group(3).strip().split():
            if ":" not in tok:
                continue
            eid_s, wt_s = tok.split(":", 1)
            ids.append(int(eid_s))
            wts.append(float(wt_s))
        routes[(layer, pos)] = (ids, wts)
    return routes


def load_logits_dir(d: Path) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for p in sorted(d.glob("logits_pos*.f32")):
        m = re.match(r"logits_pos(\d+)\.f32$", p.name)
        if not m:
            continue
        out[int(m.group(1))] = np.fromfile(p, dtype=np.float32)
    return out


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64)
    z = x64 - m
    return z - np.log(np.sum(np.exp(z)))


def kl_metrics(ref_logits: np.ndarray, test_logits: np.ndarray) -> dict[str, float | int | bool]:
    lp_ref = log_softmax_f64(ref_logits)
    lp_test = log_softmax_f64(test_logits)
    p_ref = np.exp(lp_ref)
    p_test = np.exp(lp_test)
    kl_fwd = float(np.sum(p_ref * (lp_ref - lp_test)))
    kl_rev = float(np.sum(p_test * (lp_test - lp_ref)))
    m_prob = 0.5 * (p_ref + p_test)
    lm = np.log(np.maximum(m_prob, 1e-300))
    jsd = 0.5 * float(np.sum(p_ref * (lp_ref - lm)) + np.sum(p_test * (lp_test - lm)))
    diff = np.abs(ref_logits.astype(np.float64) - test_logits.astype(np.float64))
    ref_norm = float(np.linalg.norm(ref_logits.astype(np.float64)))
    test_norm = float(np.linalg.norm(test_logits.astype(np.float64)))
    cos = float(np.dot(ref_logits.astype(np.float64), test_logits.astype(np.float64)) / max(ref_norm * test_norm, 1e-30))
    ref_top1 = int(np.argmax(ref_logits))
    test_top1 = int(np.argmax(test_logits))
    ref_top5 = set(np.argpartition(ref_logits, -5)[-5:].tolist())
    test_top5 = set(np.argpartition(test_logits, -5)[-5:].tolist())
    return {
        "kl_ref_test": kl_fwd,
        "kl_test_ref": kl_rev,
        "jsd": jsd,
        "max_abs": float(diff.max()),
        "rms_diff": float(np.sqrt(np.mean(diff * diff))),
        "cosine": cos,
        "ref_top1": ref_top1,
        "test_top1": test_top1,
        "top1_match": ref_top1 == test_top1,
        "top5_overlap": len(ref_top5 & test_top5) / 5.0,
    }


def run_oracle_mode(args: argparse.Namespace) -> dict:
    import torch

    oracle = torch.load(args.oracle_pt, map_location="cpu", weights_only=False)
    o_logits = oracle["logits"].float().numpy()  # [T, V]
    o_routes = oracle["routes"]                  # dict[layer -> Tensor[T, 16]]
    o_scores = oracle["scores"]                  # dict[layer -> Tensor[T, 896]]
    n_pos = o_logits.shape[0]

    ds4_logits = load_logits_dir(args.logits_dir)
    if not ds4_logits:
        raise FileNotFoundError(f"No logits_pos*.f32 found in {args.logits_dir}")

    per_pos = {}
    kls = []
    for pos, eng_l in sorted(ds4_logits.items()):
        if pos >= n_pos:
            continue
        m = kl_metrics(o_logits[pos], eng_l)
        per_pos[pos] = m
        kls.append(m["kl_ref_test"])

    if not kls:
        raise ValueError(f"No overlapping positions between oracle (0..{n_pos-1}) and {sorted(ds4_logits)}")

    kl_arr = np.asarray(kls, dtype=np.float64)
    kl_mean = float(kl_arr.mean())
    kl_p99 = float(np.percentile(kl_arr, 99))
    kl_max = float(kl_arr.max())
    top1_acc = float(np.mean([v["top1_match"] for v in per_pos.values()]))

    route_summary = None
    if args.routes_log:
        eng_routes = parse_routes_log(args.routes_log)
        total_pairs = 0
        exact_set_pairs = 0
        exact_order_pairs = 0
        nontied_pairs = 0
        nontied_exact_set = 0
        slot_matches = 0
        slot_total = 0
        mismatches = []

        for layer, r_t in sorted(o_routes.items()):
            r_np = r_t.numpy()
            s_np = o_scores[layer].numpy()
            for pos in range(r_np.shape[0]):
                key = (int(layer), int(pos))
                if key not in eng_routes:
                    continue
                ref_ids = r_np[pos].tolist()
                eng_ids, _ = eng_routes[key]
                total_pairs += 1
                ref_set = set(ref_ids)
                eng_set = set(eng_ids)
                slot_matches += len(ref_set & eng_set)
                slot_total += len(ref_ids)
                set_ok = ref_set == eng_set
                ord_ok = ref_ids == eng_ids
                if set_ok:
                    exact_set_pairs += 1
                if ord_ok:
                    exact_order_pairs += 1

                # Margin between 16th and 17th router score determines non-tied boundary
                s_sorted = np.sort(s_np[pos])[::-1]
                margin = float(s_sorted[len(ref_ids) - 1] - s_sorted[len(ref_ids)])
                is_nontied = margin > args.tie_eps
                if is_nontied:
                    nontied_pairs += 1
                    if set_ok:
                        nontied_exact_set += 1
                    elif len(mismatches) < 20:
                        mismatches.append({
                            "layer": int(layer),
                            "pos": int(pos),
                            "margin": margin,
                            "oracle_only": sorted(ref_set - eng_set),
                            "engine_only": sorted(eng_set - ref_set),
                        })

        route_summary = {
            "total_layer_pos_checked": total_pairs,
            "slot_overlap_pct": 100.0 * slot_matches / max(slot_total, 1),
            "exact_set_pct": 100.0 * exact_set_pairs / max(total_pairs, 1),
            "exact_order_pct": 100.0 * exact_order_pairs / max(total_pairs, 1),
            "nontied_checked": nontied_pairs,
            "nontied_exact_set_pct": 100.0 * nontied_exact_set / max(nontied_pairs, 1),
            "sample_nontied_mismatches": mismatches,
        }

    kl_pass = (kl_mean <= args.gate_kl_mean) and (kl_p99 <= args.gate_kl_p99)
    route_pass = True if route_summary is None else (
        route_summary["total_layer_pos_checked"] > 0
        and route_summary["nontied_exact_set_pct"] >= args.gate_route_pct
    )

    return {
        "mode": "oracle_parity",
        "a_log_axis": oracle.get("a_log_axis"),
        "positions_checked": sorted(per_pos.keys()),
        "kl_mean": kl_mean,
        "kl_p99": kl_p99,
        "kl_max": kl_max,
        "top1_match_pct": 100.0 * top1_acc,
        "per_pos": {str(k): v for k, v in per_pos.items()},
        "routes": route_summary,
        "gates": {
            "kl_mean_limit": args.gate_kl_mean,
            "kl_p99_limit": args.gate_kl_p99,
            "route_nontied_pct_limit": args.gate_route_pct,
            "kl_pass": kl_pass,
            "route_pass": route_pass,
            "overall_pass": kl_pass and route_pass,
        },
    }


def run_ab_mode(args: argparse.Namespace) -> dict:
    ref_l = load_logits_dir(args.ref_logits_dir)
    tst_l = load_logits_dir(args.test_logits_dir)
    common = sorted(set(ref_l) & set(tst_l))
    if not common:
        raise ValueError("No common logit positions between ref and test dirs")
    per_pos = {pos: kl_metrics(ref_l[pos], tst_l[pos]) for pos in common}
    kls = np.asarray([v["kl_ref_test"] for v in per_pos.values()], dtype=np.float64)
    kl_mean = float(kls.mean())
    kl_p99 = float(np.percentile(kls, 99))
    kl_max = float(kls.max())
    top1_acc = float(np.mean([v["top1_match"] for v in per_pos.values()]))

    route_summary = None
    if args.ref_routes_log and args.test_routes_log:
        r_ref = parse_routes_log(args.ref_routes_log)
        r_tst = parse_routes_log(args.test_routes_log)
        keys = sorted(set(r_ref) & set(r_tst))
        slot_m = sum(len(set(r_ref[k][0]) & set(r_tst[k][0])) for k in keys)
        slot_t = sum(len(r_ref[k][0]) for k in keys)
        exact = sum(set(r_ref[k][0]) == set(r_tst[k][0]) for k in keys)
        route_summary = {
            "total_layer_pos_checked": len(keys),
            "slot_overlap_pct": 100.0 * slot_m / max(slot_t, 1),
            "exact_set_pct": 100.0 * exact / max(len(keys), 1),
        }

    kl_pass = (kl_mean <= args.gate_kl_mean) and (kl_p99 <= args.gate_kl_p99)
    return {
        "mode": "ab_compare",
        "positions_checked": common,
        "kl_mean": kl_mean,
        "kl_p99": kl_p99,
        "kl_max": kl_max,
        "top1_match_pct": 100.0 * top1_acc,
        "per_pos": {str(k): v for k, v in per_pos.items()},
        "routes": route_summary,
        "gates": {
            "kl_mean_limit": args.gate_kl_mean,
            "kl_p99_limit": args.gate_kl_p99,
            "kl_pass": kl_pass,
            "overall_pass": kl_pass,
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle-pt", type=Path)
    p.add_argument("--logits-dir", type=Path)
    p.add_argument("--routes-log", type=Path)
    p.add_argument("--ref-logits-dir", type=Path)
    p.add_argument("--test-logits-dir", type=Path)
    p.add_argument("--ref-routes-log", type=Path)
    p.add_argument("--test-routes-log", type=Path)
    p.add_argument("--tie-eps", type=float, default=1e-4)
    p.add_argument("--gate-kl-mean", type=float, default=1e-4)
    p.add_argument("--gate-kl-p99", type=float, default=1e-3)
    p.add_argument("--gate-route-pct", type=float, default=100.0)
    p.add_argument("--json-out", type=Path)
    args = p.parse_args()

    if args.oracle_pt:
        if not args.logits_dir:
            p.error("--logits-dir required with --oracle-pt")
        res = run_oracle_mode(args)
    elif args.ref_logits_dir and args.test_logits_dir:
        res = run_ab_mode(args)
    else:
        p.error("Provide either --oracle-pt + --logits-dir OR --ref-logits-dir + --test-logits-dir")

    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n")
    return 0 if res["gates"]["overall_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
