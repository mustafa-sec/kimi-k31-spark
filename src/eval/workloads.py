#!/usr/bin/env python3
"""Standardized Kimi-K3.1-Pro Benchmark & Calibration Workload Suite.

Generates deterministic prompt files for:
  - chat:      multi-domain technical explanation & analytical reasoning
  - coding:    systems C / CUDA / Python algorithm implementation
  - math:      competition math proofs & exact derivations
  - ctx8k:     ~7,850-token structured systems document + exact multi-hop retrieval question
  - calib:     ~12,000-token balanced corpus (chat + code + math + technical prose) for
               real-activation Hessian capture (DS4_K3_DUMP_LATENT)

Usage:
  python3 workloads.py --out-dir $KIMI_DIR/workloads/k31
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BENCH_PROMPTS = {
    "chat": (
        "Explain in clear technical detail why unified memory SoCs like NVIDIA GB10 "
        "behave differently from discrete PCIe GPUs when serving Mixture-of-Experts models "
        "whose cold experts stream from NVMe via O_DIRECT. Cover physical page coherency, "
        "pinned mapped host memory vs cudaMallocManaged, cache-line traffic during DMA, "
        "and how speculative decoding interacts with LRU admission policies."
    ),
    "coding": (
        "Write a complete, production-quality, self-contained C11 implementation of a "
        "thread-safe segmented LRU (SLRU) cache with probation and protected segments, "
        "O(1) hash lookup with open addressing and Robin Hood probing, exact admission "
        "demotion for rejected speculative batches, and a built-in self-test main() that "
        "verifies hit/miss invariants, eviction order, and demotion correctness."
    ),
    "math": (
        "Solve the following problem with complete rigor and state the final numerical "
        "answer clearly at the end:\n\n"
        "Let S be the set of all positive integers n <= 2026 such that n^3 + 3n^2 + 2n "
        "is divisible by 168. First prove the exact congruence conditions modulo each prime "
        "power dividing 168. Then count |S| explicitly and verify your count using the "
        "Chinese Remainder Theorem."
    ),
}


def build_ctx8k_prompt() -> str:
    """Deterministic ~7,800-token structured technical ledger with embedded needle facts."""
    header = (
        "You are analyzing a multi-cluster systems telemetry report from Kimi-Spark Benchmark. "
        "Read all cluster logs carefully and answer the final audit questions using exact "
        "numbers from the report.\n\n"
    )
    sections = []
    # 50 rich structured blocks (~155 tokens each -> ~7,800-8,050 tokens total, exact 8K ctx!)
    needles = {
        11: ("CALIBRATION_ANCHOR_ALPHA", "4194304 bytes", "node-spark-11", "0.9735 cosine"),
        25: ("CALIBRATION_ANCHOR_BETA", "10665984 bytes", "node-spark-25", "59.7 us/expert"),
        41: ("CALIBRATION_ANCHOR_GAMMA", "261.39 GB/s", "node-spark-41", "163839 mask_id"),
    }
    for idx in range(1, 51):
        lat_ms = 1.42 + (idx % 7) * 0.19
        hit_pct = 51.2 + (idx % 11) * 2.3
        bw_gbs = 12.1 + (idx % 5) * 0.65
        temp_c = 41 + (idx % 9)
        block = (
            f"=== CLUSTER TELEMETRY RECORD #{idx:02d} ===\n"
            f"Host: gb10-rack-{(idx - 1) // 10 + 1:02d}-unit-{idx:02d} | Arch: sm_121a | "
            f"UnifiedRAM: 121 GiB | NVMe: PCIe-Gen5-x4\n"
            f"Run Summary: MoE layer sweep across 92 routed layers (896 experts, top-16) "
            f"recorded mean NVMe read latency {lat_ms:.2f} ms, unified slab cache hit rate "
            f"{hit_pct:.1f}%, sustained O_DIRECT read throughput {bw_gbs:.2f} GB/s, and "
            f"steady-state die temperature {temp_c} C. Queue depth remained bounded at 16 "
            f"concurrent pread workers with zero page-cache pollution (POSIX_FADV_DONTNEED "
            f"disabled on aligned direct descriptor). Residual anchor norms stayed finite "
            f"across all 12 AttnRes blocks and KDA recurrent states showed zero NaN drift.\n"
        )
        if idx in needles:
            tag, val, node, metric = needles[idx]
            block += (
                f"CRITICAL AUDIT NOTE [{tag}]: Verified on {node} with exact parameter "
                f"{val} and measured reference metric {metric}.\n"
            )
        block += "\n"
        sections.append(block)

    question = (
        "=== FINAL AUDIT QUESTIONS ===\n"
        "1. List the exact node, parameter, and metric for CALIBRATION_ANCHOR_ALPHA, "
        "CALIBRATION_ANCHOR_BETA, and CALIBRATION_ANCHOR_GAMMA.\n"
        "2. Compute the ratio of CALIBRATION_ANCHOR_BETA's byte count to 4096.\n"
        "3. Summarize the common architectural findings across the telemetry records.\n"
    )
    return header + "".join(sections) + question


def build_calib_corpus() -> list[str]:
    """Diverse calibration prompts totaling ~12K-16K tokens for DS4_K3_DUMP_LATENT."""
    docs = [
        # 1. Systems & CUDA architecture prose
        BENCH_PROMPTS["chat"] + "\n\n" + (
            "Detailed hardware analysis of Blackwell SM121 warp scheduling, register file "
            "pressure, L1 texture cache coalescing, and asynchronous DMA overlap:\n"
            "When dequantizing low-bit weights in register-resident GEMV kernels, every "
            "memory transaction must fetch aligned 128-byte cache lines across all 32 lanes "
            "of a warp. Using symmetric Lloyd-Max codebooks decoded via pure register FMA "
            "polynomials or bit-sliced lookup tables avoids local-memory stack spills and "
            "eliminates shared-memory bank conflicts. Applying a fast Walsh-Hadamard "
            "transform of block size 128 online to routed latent activations spreads outlier "
            "channel magnitudes uniformly across coordinates so 2-bit gate/up projections and "
            "3-bit down projections retain over 0.97 cosine fidelity.\n"
        ) * 14,
        # 2. C / CUDA / Python source code
        BENCH_PROMPTS["coding"] + "\n\n" + (
            "```c\n"
            "static inline uint32_t crc32c_hw(uint32_t crc, const uint8_t *buf, size_t len) {\n"
            "    for (size_t i = 0; i < len; i++) {\n"
            "        crc ^= buf[i];\n"
            "        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0x82F63B78u & -(crc & 1u));\n"
            "    }\n"
            "    return crc;\n"
            "}\n"
            "static void fwht128_f32(float *x) {\n"
            "    for (int stride = 1; stride < 128; stride <<= 1) {\n"
            "        for (int i = 0; i < 128; i += (stride << 1)) {\n"
            "            for (int j = 0; j < stride; j++) {\n"
            "                float a = x[i + j], b = x[i + j + stride];\n"
            "                x[i + j] = a + b; x[i + j + stride] = a - b;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    const float inv = 0.08838834764831845f;\n"
            "    for (int i = 0; i < 128; i++) x[i] *= inv;\n"
            "}\n"
            "```\n"
            "```python\n"
            "import math, torch\n"
            "def cholesky_gptq_step(W, H, damp=0.01):\n"
            "    diag = torch.diag(H).mean().clamp(min=1e-6)\n"
            "    H_reg = H + (damp * diag) * torch.eye(H.shape[0], device=H.device)\n"
            "    L = torch.linalg.cholesky(H_reg)\n"
            "    H_inv = torch.cholesky_inverse(L)\n"
            "    return torch.linalg.cholesky(H_inv, upper=True)\n"
            "```\n"
        ) * 14,
        # 3. Mathematics, proofs, and symbolic reasoning
        BENCH_PROMPTS["math"] + "\n\n" + (
            "Theorem (Hadamard Incoherence Bound): Let H_m be the normalized m x m "
            "Walsh-Hadamard matrix with entries +/- 1/sqrt(m). For any vector x in R^m, "
            "||H_m x||_2 = ||x||_2 and ||H_m x||_inf <= ||x||_1 / sqrt(m). When applied to "
            "weight rows W_i and activations x simultaneously, W_i^T x = (W_i^T H_m)(H_m x) "
            "is mathematically invariant while kurtosis drops monotonically toward Gaussian "
            "moments (kappa -> 3). Under optimal scalar quantization of N(0, 1) with L = 4 "
            "levels (Lloyd-Max centroids +/-0.45278, +/-1.51042), MSE = 0.1175 (-9.30 dB), "
            "while L = 8 levels (+/-0.24509, +/-0.75601, +/-1.34391, +/-2.15195) achieves "
            "MSE = 0.03454 (-14.62 dB). Because SiTU(g, u) = (beta*tanh(g/beta)*sigmoid(g)) * "
            "(beta_lin*tanh(u/beta_lin)) attenuates small perturbations in gate/up projections "
            "whereas w2 feeds linearly into the residual stream, allocating 2 bits to w1/w3 "
            "and 3 bits to w2 minimizes end-to-end block L2 distortion per byte.\n"
        ) * 12,
        # 4. General analytical & scientific knowledge
        (
            "In statistical mechanics, the partition function Z(beta) = sum_s exp(-beta E_s) "
            "encodes all equilibrium thermodynamic observables through cumulants of log Z. "
            "Similarly, in molecular biology, CRISPR-Cas9 ribonucleoprotein complexes locate "
            "target DNA sequences adjacent to a protospacer adjacent motif (PAM) before "
            "R-loop unwinding triggers concerted HNH and RuvC endonuclease cleavage. "
            "In macroeconomic policy, central banks balance inflation targeting against "
            "financial stability constraints under zero lower bound liquidity traps, using "
            "forward guidance and quantitative easing to flatten long-term yield curves. "
            "In distributed consensus, Raft separates leader election, log replication, and "
            "safety invariants via monotonic term numbers and quorum intersection.\n"
        ) * 18,
    ]
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for name, text in BENCH_PROMPTS.items():
        path = args.out_dir / f"bench_{name}.txt"
        path.write_text(text + "\n")
        manifest[name] = {"path": str(path), "chars": len(text), "approx_tokens": len(text) // 4}

    ctx8k = build_ctx8k_prompt()
    p8k = args.out_dir / "bench_ctx8k.txt"
    p8k.write_text(ctx8k)
    manifest["ctx8k"] = {"path": str(p8k), "chars": len(ctx8k), "approx_tokens": len(ctx8k) // 4}

    calib_docs = build_calib_corpus()
    calib_dir = args.out_dir / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    calib_list = []
    for i, doc in enumerate(calib_docs):
        cp = calib_dir / f"calib_{i:02d}.txt"
        cp.write_text(doc)
        calib_list.append({"path": str(cp), "chars": len(doc), "approx_tokens": len(doc) // 4})
    manifest["calib"] = calib_list

    # Fixed 16-token oracle parity prompt IDs (clean, non-special tokens; also supports --tokens file)
    # Will be tokenized directly from bench_chat.txt via ds4 --dump-tokens on spark
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
