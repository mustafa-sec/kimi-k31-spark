# Building & Running the Patched `ds4` Kimi-K3.1-Pro Engine on DGX Spark (GB10 / SM 12.1)

This directory provides the exact C/CUDA patch (`kimi-k31-spark-gb10.patch`, 12 files, `+2,117 / -248` lines) applied directly on top of Argonaut Labs' [`argodrive-ds4-kimi-k3.1`](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1) upstream commit `1365d6d9a017034cf4104b62526b38d8c641c346` (itself forked from Salvatore Sanfilippo's [`antirez/ds4`](https://github.com/antirez/ds4)).

---

## 1. Clone Upstream & Apply Patch

```bash
git clone https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1.git ds4-kimi-spark
cd ds4-kimi-spark
git checkout 1365d6d9a017034cf4104b62526b38d8c641c346
git apply /path/to/kimi-k31-spark/engine/kimi-k31-spark-gb10.patch
```

To also enable the experimental `PHANTOM-MoE` surrogate kernels (Section 6 of `REPORT.md`), copy `src/ds4_phantom.cuh` into the engine root and apply `src/patch_ds4_phantom.py`.

---

## 2. Build on NVIDIA DGX Spark (GB10 `sm_121`)

Requires CUDA 13.0+ toolkit, GCC/G++, and `make`:

```bash
# Built-in DGX Spark target (sm_121) or explicit CUDA_ARCH:
make ds4 CUDA_ARCH=sm_121a
```

*(For RTX PRO 6000 / discrete Blackwell GPUs, pass `CUDA_ARCH=sm_120`.)*

---

## 3. Prepare Weights (Spine, Indexer, Drafter, and `FK3Q-v2` Experts)

Set a working directory `export KIMI_DIR=/path/to/kimi-workdir`:

1. Download official checkpoints:
   - `moonshotai/Kimi-K3.1-Pro` → `$KIMI_DIR/models/kimi-k3.1-pro` (`1.45 TB` native MXFP4)
   - `Inferact/Kimi-K3.1-Pro-DSpark` → `$KIMI_DIR/models/kimi-k3.1-pro-dspark` (`4.62 GiB` BF16)
2. Build the `35.54 GiB` `Q4_K-mixed` spine (`Q8_0` for embeddings, `lm_head`, `kv_b`, latent projections, and KDA gates; `Q4_K` elsewhere) using `src/spine/k31_spine_q4k_mixed.py`, and extract the DSA lightning indexer (`kimi-k3.1-pro-q4k-mixed.k3ix.bin`) via upstream `tools/kimi-k3/k31_indexer_extract.py`.
3. Choose either:
   - **Native MXFP4 zero-copy extent index:** `python3 src/zero_copy_extent_index.py $KIMI_DIR/models/kimi-k3.1-pro $KIMI_DIR/kimi_native.fk3x`
   - **`FK3Q-v2` 2.58 bpw (`818.8 GiB`, 4 KiB-aligned):** capture real calibration latents with `DS4_K3_DUMP_LATENT`, then run `src/gsq/quantize_k31_to_fk3q.py` (`~6.8 hrs` across all 92 layers on 1× DGX Spark).

---

## 4. Launch Persistent OpenAI-Compatible Server (`--k3-serve`)

```bash
# Regime B (4.0x sustained frontier decode, 3.51 GB/tok SSD traffic)
# For Regime A (100% unpruned top-16, zero regressions across 44/44 paired evals),
# simply set DS4_K3_EXPERT_SKIP=0 below.
export KIMI_DIR=/path/to/kimi-workdir

DS4_K3_EXPERT_FK3X=$KIMI_DIR/fk3q/kimi_fk3q.fk3x \
DS4_K3_UNIFIED_CACHE=1 DS4_K3_CACHE_POLICY=decay DS4_K3_CACHE_DECAY=0.95 \
DS4_K3_CACHE_RAM_RESERVE_MB=12288 \
DS4_K3_DSA=$KIMI_DIR/spines/kimi-k3.1-pro-q4k-mixed.k3ix.bin \
DS4_K3_CACHE_CAP=4096 \
DS4_K3_DRAFT=native DS4_K3_DRAFT_CKPT=$KIMI_DIR/models/kimi-k3.1-pro-dspark \
DS4_K3_DRAFT_WIDTH=15 DS4_K3_DRAFT_CONF=0.75 DS4_K3_DRAFT_CONF_MIN0=0.45 \
DS4_K3_VERIFY_ADMIT_EXACT=1 DS4_K3_VERIFY_PF_SCALE=2 \
DS4_K3_EXPERT_THREADS=8 DS4_K3_SPLIT_READ=4 DS4_K3_EXPERT_SLOTS=24 \
DS4_K3_EXPERT_SKIP=1 DS4_K3_SKIP_WMIN=0.065 DS4_K3_SKIP_KEEP_MIN=8 DS4_K3_SKIP_RENORM=1 \
./ds4 \
  -m $KIMI_DIR/spines/kimi-k3.1-pro-q4k-mixed.gguf \
  --cuda --ssd-streaming --k3-serve 127.0.0.1:8080 -c 4096 -n 512 --temp 0 --nothink
```

Note on `DS4_K3_CACHE_RAM_RESERVE_MB=12288`: On 121 GiB DGX Spark unified memory, reserving 12 GiB for Linux prevents `kcompactd0` compaction stalls during long-context runs (jumping 8.7K context sustained decode from `1.16` to `2.12 tok/s`).
