# Engine Patch Commit Summary (`1365d6d..4fc9ec5`)

- **Upstream Base:** `argonautlabsai/argodrive-ds4-kimi-k3.1` commit `1365d6d9a017034cf4104b62526b38d8c641c346` (Nov 26, 2026)
- **Patched HEAD:** `4fc9ec5232aba104d8dfbdb9f4675c010fab8447` (Nov 30, 2026)
- **Total Diffstat:** 12 files changed, `+2,117` insertions, `-248` deletions (packaged cleanly in [`kimi-k31-spark-gb10.patch`](kimi-k31-spark-gb10.patch))

| # | Commit | Date (2026) | Files | Summary |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `c88b207` | Nov 30 | `ds4_cuda.cu`, `ds4_kimi_k3.{c,h}`, `test_fk3x_odirect.c`, `test_gb10_unified_moe.c` | Zero-copy `FK3X` v2 aligned `O_DIRECT` shard reader + GB10 single-tier `cudaHostAllocMapped` unified cache (`261.4 GB/s` GPU read) + exact `Verify-Admit`. |
| 2 | `993f6a6` | Nov 30 | `ds4.c`, `ds4_cuda.cu`, `ds4_gpu.h`, `ds4_k31_draft.cuh`, `ds4_kimi_k3.c` | Native `Kimi-K3.1-Pro-DSpark` chained confidence-gated speculative proposer (`ds4_k31_draft.cuh`) + `Verify-Admit` settle + `FK3X` auto-fast-path. |
| 3 | `d451fef` | Nov 30 | `ds4_cuda.cu`, `ds4_kimi_k3.c` | Native `FK3Q` 2.58 bpw (`10.67 MB/expert`, `1.65×` smaller) SM121 V4 CUDA kernels (`59.7 µs/expert`) + online `FWHT-128` (`2.06 µs/layer`) + `DS4_K3_DUMP_LATENT` capture. |
| 4 | `e64b391` | Nov 30 | `cuda/mmq/ds4_mmq.{cu,h}`, `ds4.c`, `ds4_cuda.cu`, `test_mxfp4_spine_mmvq.cu` | `MXFP4`/`Q4_K` MMVQ spine fast-path (`n<=4`), batched verify MMQ (`16–32×`), safe 8K latent replay, and binary FP32 logit dump for oracle verification. |
| 5 | `c34233f` | Nov 30 | `ds4_cuda.cu`, `test_fk3q_v2_e2e.c` | Upgraded `FK3Q-v2` to `g=32` subnormal-enabled `UE4M4` scales (`+0.37 dB` at exact `10,665,984 B` 4 KiB-aligned geometry) + GB10 NVMe split defaults. |
| 6 | `e6ebee3` | Nov 30 | `ds4.c`, `ds4_cuda.cu` | Fixed K3.1-DSpark off-by-one aux tap layers (`{75,79,83,87,91}` 0-indexed matching vLLM, jumping acceptance `3.6×` to `75–89%`) + alignment-aware NVMe split. |
| 7 | `991bd64` | Nov 30 | `ds4.c`, `ds4_cuda.cu`, `ds4_gpu.h` | Coalesced warp-per-position masked MLA (`22.6×` speedup: `63.5 → 2.81 ms`) + post-DSA union-mask latent rebuild (`~4×` faster at 8K). |
| 8 | `d6d8fa0` | Nov 30 | `ds4.c`, `ds4_cuda.cu` | Bit-exact 8-row FP32 router GEMV (`7.8×` speedup), `Q4_K` MMVQ `n=4` cutoff fix, and progressive DSpark confidence floor (`0.45 → 0.75`). |
| 9 | `1018e9a` | Nov 30 | `ds4_cuda.cu` | Coalesced unmasked `k3_mla_attend_kernel` and single-launch verify batch (eliminates `32×` stride at `ctx <= 2048`). |
| 10 | `4fc9ec5` | Nov 30 | `ds4_k31_draft.cuh` | Fused zero-sync GPU `K3.1-DSpark` Markov+Argmax kernel (`192` blocks, `uint4` coalesced BF16, `3.9×` faster DSpark: `148.5 → 36 ms/call`) + coalesced DSpark attend (`0.293 s/block` non-I/O compute). |
