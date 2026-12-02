# Running 2.8T Kimi-K3.1-Pro on a Single DGX Spark

**Author:** Mustafa Ahmed (Independent Researcher)  
**Date:** December 1, 2026

Reproducible C/CUDA engine patch ([`engine/kimi-k31-spark-gb10.patch`](engine/kimi-k31-spark-gb10.patch)), build guide ([`engine/BUILD.md`](engine/BUILD.md)), sub-3-bit MoE quantizer (`FK3Q-v2` / `FK3Q-v3`), SM121 CUDA kernels, PyTorch FP32 oracle, evaluation scripts, and all 93 paired frontier evaluation JSONs (`HumanEval Hard 100+`, `MATH-500 Level 5`, `GPQA-Diamond`, `AIME-2024 --think`) for serving 2.8T `moonshotai/Kimi-K3.1-Pro` on a single DGX Spark.

Built on Salvatore Sanfilippo's [`antirez/ds4`](https://github.com/antirez/ds4) and Argonaut Labs' [`argodrive-ds4-kimi-k3.1`](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1) (commit `1365d6d`).

---

## Quick Start

```bash
git clone https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1.git ds4-kimi-spark
cd ds4-kimi-spark
git checkout 1365d6d9a017034cf4104b62526b38d8c641c346
git apply /path/to/kimi-k31-spark/engine/kimi-k31-spark-gb10.patch
make ds4 CUDA_ARCH=sm_121a
```

Spine prep, `FK3Q-v2` quantization, and `--k3-serve` launch flags are in [`engine/BUILD.md`](engine/BUILD.md) and [`engine/COMMITS.md`](engine/COMMITS.md).

---

## Measured Results (1x DGX Spark vs. Native 1.5 TB MXFP4)

| Benchmark / Metric | Native 1.5 TB MXFP4 (`top-16`) | `FK3Q-v2` Unpruned (818.8 GiB) | `FK3Q-v2` + `skip_w0.065_k8` |
| :--- | :---: | :---: | :---: |
| `HumanEval Hard 100+` (`N=10`) | 10/10 | **10/10 (0 reg)** | 9/10 |
| `MATH-500 Level 5` (`N=10`, `--nothink`) | 5/10 | **5/10 (10/10 exact)** | 7/10 |
| `GPQA-Diamond` (`N=10`, `--nothink`) | 3/10 | 6/10 (0 reg)* | 3/10 (10/10 exact) |
| `AIME-2024` P1 (`--think low`, `204`) | 1/1 (0.54 tok/s e2e) | **1/1 (1.04 tok/s e2e)** | **1/1 (3.19 dec / 2.47 e2e)** |
| **Overall Frontier (`N=31`)** | 19/31 (61.3%) | **22/31 (0 reg, parity*)** | **20/31 (parity*, +2/-1)** |
| **Sustained Decode (Frontier Avg)** | 0.59 tok/s (1.00x) | **1.13 tok/s (1.92x)** | **2.35 tok/s (4.00x)**, 4.65 warm, 5.64 peak |
| **NVMe Traffic / Token** | 15.75 GB/tok | **9.42 GB/tok** | **3.51 GB/tok (4.49x lower)** |

*\*Small-N note: Each public subset is `N=10` (`N=31` frontier plus `N=13` Phase 1 = `44` paired runs). We treat `22/31` (0 regressions across all 44 items) and `20/31` (+2/-1 flips) strictly as empirical parity within small-N variance, not an accuracy gain from quantization. Full item-level audit in [`REPORT.md`](REPORT.md).*

![Frontier Benchmark Accuracy and 1x DGX Spark Speed/IO Pareto](figures/fig3_kimi_frontier_pareto.png)

---

## Three Findings Across Kimi-K3.1-Pro's 92 MoE Layers

1. **The `L49..L65` Quantization Phase Transition (`FK3Q-v3`).** Residual drift stays under 20% through `L49`. Then 7 of the top 10 single-layer jumps hit `L49..L65` (19.9% to 84.2%, peaking at 93.4% at `L79`), while Hessian diagonal correlation stays above 0.9926 everywhere. Iso-size bit reallocation (`FK3Q-v3`) adds `+3.35 to +3.53 dB` at zero extra bytes, 35x higher than sequential quantized-prefix self-calibration (`+0.09 dB`).

![Law 1: L49..L65 Quantization Phase Transition](figures/fig1_kimi_phase_transition_92L.png)

2. **Deep Expert Homogenization (`L60..L91`) and 12-Layer AttnRes Wave.** Deep `SiTU(beta=4)` sparsity climbs to 88.6-99.6%. All 896 routed experts collapse onto a shared nonlinear manifold modulated every 12 layers (`attn_res_block_size = 12`: `L60`, `L72`, `L84`). A single 5.5-7.3 MB FP16 surrogate (2,150-2,850x smaller than 15.7 GB/layer) hits `k=0` SQNR `>= 10 dB` on 20 layers and peaks at `L72` (`Cos = 0.9945`, `15.67 dB`).

![Law 2: Deep Functional Expert Homogenization and 12-Layer AttnRes Wave](figures/fig2_kimi_homogenization_wave_92L.png)

3. **The 1% Residual Paradox (Failure Boundary).** Replacing 13-21 deep layers with `k=0` surrogates reaches `10.53 tok/s` (`0.50 GB/tok`) on 1x DGX Spark, proving GPU compute sits past 10 tok/s. However, accuracy breaks (`6/11` at `KL=0.85`, `0/6` at `KL=1.29`), causing Python syntax and AIME algebra errors. Even at `0.9945` cosine, exact symbolic steering lives in the last 1-5% orthogonal residual. Conservative substitution on the 5 layers `>= 14 dB` adds `+0.026 KL`, and filling omitted cold misses cuts KL by 11-32% vs. naive skipping.

---

## Repository Contents

- [`engine/`](engine/) : C/CUDA patch (`kimi-k31-spark-gb10.patch` over upstream `1365d6d`), [`BUILD.md`](engine/BUILD.md), and [`COMMITS.md`](engine/COMMITS.md).
- [`REPORT.md`](REPORT.md) : Full technical note with oracle parity, 93 paired runs, upstream workstation comparisons, and 92-layer findings.
- `figures/` : 300 DPI PNG and vector PDF figures plus [`plot_kimi_figures.py`](plot_kimi_figures.py).
- `results/` : Archived JSON logs for all oracle, quantization, frontier, drift, and `PHANTOM-MoE` runs.
- `src/` : `FK3Q-v2`/`v3` quantizer, SM121 CUDA kernels, `K3.1-DSpark` proposer, `Q4_K-mixed` spine builder, PyTorch FP32 oracle, and evaluation scripts.

## Attribution

Built on [Salvatore Sanfilippo's `antirez/ds4`](https://github.com/antirez/ds4) and [Argonaut Labs' `argodrive-ds4-kimi-k3.1`](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1). Model checkpoints by Moonshot AI (`moonshotai/Kimi-K3.1-Pro`) and Inferact (`Inferact/Kimi-K3.1-Pro-DSpark`).
