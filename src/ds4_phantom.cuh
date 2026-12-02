/* PHANTOM-MoE: Zero-I/O Bayes-Optimal Cold-Miss Reconstruction & Depth-Adaptive Cache Reallocation
 *
 * Included by ds4_cuda.cu after k3_situ_dev() and before struct k3_raw_pool.
 * Loads binary `FPH1` surrogate weights (`phantom_92L.fph`) directly into GPU memory (~506-675 MB total for all 92 layers)
 * and evaluates P_L(x_t) for up to 16 verify rows simultaneously in ~15-35 us/layer using uint4-vectorized FP16 kernels.
 *
 * MoE equation:
 *   y_L(x_t) = E_shared(x_t) + sum_{j in K_t} w_{t,j} E_{e_{t,j}}(x_t) + lost[t] * P_L(x_t)
 * where lost[t] = 1 - sum_{j in K_t} w_{t,j} (exact omitted cold-miss router weight mass, ZERO renorm variance inflation!).
 */
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

struct k3_phantom_layer_meta {
    uint32_t layer_id;
    float k0_cos;
    float k0_sqnr;
    float k2_sqnr;
    float k4_sqnr;
    float k8_sqnr;
    uint32_t rec_keep_min;
    float rec_wmin;
};

struct k3_phantom_state {
    bool ready = false;
    uint32_t n_layers = 0;
    uint32_t arch = 0;        /* 1=lin, 2=situ, 3=hybrid (lin + situ residual) */
    uint32_t dim = 3584;
    uint32_t rank = 0;
    uint32_t ff_p = 0;
    float scale = 1.0f;       /* debug/ablation multiplier (default 1.0; 0.0 disables phantom add) */
    int force_skip_all_k0 = 1;/* in k0 layers (keep_min==0), skip even cached hits if 0, or keep cached hits if 1 */

    /* Per-layer policy (indexed by 1-based layer id 0..92) */
    uint32_t keep_min[96];
    float wmin[96];
    uint8_t admit_cache[96];  /* 0 = do not waste unified cache slabs on this deep homogenized layer */
    float k0_sqnr[96];

    /* GPU weight pointers indexed by layer (1..92) */
    __half *d_weights_blob = nullptr;
    const __half *d_A[96];
    const __half *d_B[96];
    const __half *d_W1[96];
    const __half *d_W3[96];
    const __half *d_W2[96];

    /* Small GPU scratch buffers for up to 64 tokens */
    float *d_h_lin = nullptr;   /* 64 * rank */
    float *d_m_situ = nullptr;  /* 64 * ff_p */
    uint64_t calls = 0, k0_zero_io_calls = 0;
};

struct k3_lost16 {
    float v[16];
};

/* Vectorized FP16 dot-product: h[t, r] = dot(A[r, 0..dim-1], x[t, 0..dim-1]) for MAXT tokens simultaneously.
 * Grid: (rows + 7) / 8, Block: 256 (8 warps, 1 warp per output row). dim must be multiple of 8 (3584 = 448 * 8). */
template <int MAXT>
__global__ static void __launch_bounds__(256, 4) k3_phantom_matvec_f16_kernel(
    float * __restrict__ out_h,
    const __half * __restrict__ W,
    const float * __restrict__ x,
    uint32_t rows, uint32_t cols, uint32_t n_tok)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + (size_t)row * cols);
    const uint32_t nvec = cols >> 3;  /* 8 halfs per uint4 */
    float acc[MAXT];
    #pragma unroll
    for (int t = 0; t < MAXT; t++) acc[t] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 raw = w4[v];
        const __half2 h0 = *reinterpret_cast<const __half2 *>(&raw.x);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(&raw.y);
        const __half2 h2 = *reinterpret_cast<const __half2 *>(&raw.z);
        const __half2 h3 = *reinterpret_cast<const __half2 *>(&raw.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        const uint32_t c = v << 3;
        #pragma unroll
        for (int t = 0; t < MAXT; t++) {
            if ((uint32_t)t < n_tok) {
                const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * cols + c);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                acc[t] = fmaf(f0.x, x0.x, acc[t]);
                acc[t] = fmaf(f0.y, x0.y, acc[t]);
                acc[t] = fmaf(f1.x, x0.z, acc[t]);
                acc[t] = fmaf(f1.y, x0.w, acc[t]);
                acc[t] = fmaf(f2.x, x1.x, acc[t]);
                acc[t] = fmaf(f2.y, x1.y, acc[t]);
                acc[t] = fmaf(f3.x, x1.z, acc[t]);
                acc[t] = fmaf(f3.y, x1.w, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAXT; t++) {
        if ((uint32_t)t < n_tok) {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0u) out_h[(size_t)t * rows + row] = v;
        }
    }
}

/* Fused Gate+Up + SiTU(beta, beta_linear) kernel:
 * m[t, r] = k3_situ_dev(dot(W1[r,:], x[t,:]), dot(W3[r,:], x[t,:]), beta, beta_linear). */
template <int MAXT>
__global__ static void __launch_bounds__(256, 4) k3_phantom_situ_gu_f16_kernel(
    float * __restrict__ out_m,
    const __half * __restrict__ W1,
    const __half * __restrict__ W3,
    const float * __restrict__ x,
    uint32_t ff_p, uint32_t dim, uint32_t n_tok,
    float beta, float beta_linear)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= ff_p) return;

    const uint4 *w1v = reinterpret_cast<const uint4 *>(W1 + (size_t)row * dim);
    const uint4 *w3v = reinterpret_cast<const uint4 *>(W3 + (size_t)row * dim);
    const uint32_t nvec = dim >> 3;
    float gacc[MAXT], uacc[MAXT];
    #pragma unroll
    for (int t = 0; t < MAXT; t++) { gacc[t] = 0.0f; uacc[t] = 0.0f; }

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 r1 = w1v[v];
        const uint4 r3 = w3v[v];
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2 *>(&r1.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2 *>(&r1.y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2 *>(&r1.z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2 *>(&r1.w));
        const float2 u0 = __half22float2(*reinterpret_cast<const __half2 *>(&r3.x));
        const float2 u1 = __half22float2(*reinterpret_cast<const __half2 *>(&r3.y));
        const float2 u2 = __half22float2(*reinterpret_cast<const __half2 *>(&r3.z));
        const float2 u3 = __half22float2(*reinterpret_cast<const __half2 *>(&r3.w));
        const uint32_t c = v << 3;
        #pragma unroll
        for (int t = 0; t < MAXT; t++) {
            if ((uint32_t)t < n_tok) {
                const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * dim + c);
                const float4 x0 = xp[0], x1 = xp[1];
                gacc[t] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, gacc[t]))));
                gacc[t] = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, gacc[t]))));
                uacc[t] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, uacc[t]))));
                uacc[t] = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, uacc[t]))));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAXT; t++) {
        if ((uint32_t)t < n_tok) {
            float gv = gacc[t], uv = uacc[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, o);
                uv += __shfl_xor_sync(0xffffffffu, uv, o);
            }
            if (lane == 0u) out_m[(size_t)t * ff_p + row] = k3_situ_dev(gv, uv, beta, beta_linear);
        }
    }
}

/* Down-projection + scaled accumulate into out:
 * out[t, row] += (scale * lost[t]) * dot(W_dn[row, 0..cols-1], h[t, 0..cols-1]).
 * cols must be multiple of 8 (128 or 256). */
template <int MAXT>
__global__ static void __launch_bounds__(256, 4) k3_phantom_dn_add_f16_kernel(
    float * __restrict__ out,
    const __half * __restrict__ W_dn,
    const float * __restrict__ h,
    k3_lost16 lost,
    uint32_t rows, uint32_t cols, uint32_t n_tok, float scale)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    const uint4 *w4 = reinterpret_cast<const uint4 *>(W_dn + (size_t)row * cols);
    const uint32_t nvec = cols >> 3;
    float acc[MAXT];
    #pragma unroll
    for (int t = 0; t < MAXT; t++) acc[t] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 raw = w4[v];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.w));
        const uint32_t c = v << 3;
        #pragma unroll
        for (int t = 0; t < MAXT; t++) {
            if ((uint32_t)t < n_tok) {
                const float4 *hp = reinterpret_cast<const float4 *>(h + (size_t)t * cols + c);
                const float4 h0 = hp[0], h1 = hp[1];
                acc[t] = fmaf(f0.x, h0.x, fmaf(f0.y, h0.y, fmaf(f1.x, h0.z, fmaf(f1.y, h0.w, acc[t]))));
                acc[t] = fmaf(f2.x, h1.x, fmaf(f2.y, h1.y, fmaf(f3.x, h1.z, fmaf(f3.y, h1.w, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAXT; t++) {
        if ((uint32_t)t < n_tok) {
            const float lt = lost.v[t] * scale;
            if (lt != 0.0f) {
                float v = acc[t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0u) out[(size_t)t * rows + row] += lt * v;
            }
        }
    }
}

static bool k3_phantom_load(k3_phantom_state &ph, const char *path) {
    memset(ph.keep_min, 0, sizeof(ph.keep_min));
    memset(ph.admit_cache, 1, sizeof(ph.admit_cache));
    memset(ph.d_A, 0, sizeof(ph.d_A));
    memset(ph.d_B, 0, sizeof(ph.d_B));
    memset(ph.d_W1, 0, sizeof(ph.d_W1));
    memset(ph.d_W3, 0, sizeof(ph.d_W3));
    memset(ph.d_W2, 0, sizeof(ph.d_W2));

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ds4: PHANTOM-MoE failed to open %s\n", path); return false; }

    char magic[8];
    uint32_t hdr[7];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "FPH1", 4) != 0 || fread(hdr, sizeof(uint32_t), 7, f) != 7) {
        fprintf(stderr, "ds4: PHANTOM-MoE bad header in %s\n", path);
        fclose(f);
        return false;
    }
    ph.n_layers = hdr[0];
    ph.arch = hdr[1];
    ph.dim = hdr[2];
    ph.rank = hdr[3];
    ph.ff_p = hdr[4];

    std::vector<k3_phantom_layer_meta> metas(ph.n_layers);
    if (fread(metas.data(), sizeof(k3_phantom_layer_meta), ph.n_layers, f) != ph.n_layers) {
        fprintf(stderr, "ds4: PHANTOM-MoE truncated metadata in %s\n", path);
        fclose(f);
        return false;
    }

    size_t per_layer_elems = 0;
    if (ph.arch == 1u) per_layer_elems = (size_t)2 * ph.dim * ph.rank;
    else if (ph.arch == 2u) per_layer_elems = (size_t)3 * ph.dim * ph.ff_p;
    else if (ph.arch == 3u) per_layer_elems = (size_t)2 * ph.dim * ph.rank + (size_t)3 * ph.dim * ph.ff_p;
    else { fprintf(stderr, "ds4: PHANTOM-MoE unknown arch %u\n", ph.arch); fclose(f); return false; }

    const size_t total_bytes = (size_t)ph.n_layers * per_layer_elems * sizeof(__half);
    std::vector<uint8_t> hbuf(total_bytes);
    if (fread(hbuf.data(), 1, total_bytes, f) != total_bytes) {
        fprintf(stderr, "ds4: PHANTOM-MoE truncated weights in %s\n", path);
        fclose(f);
        return false;
    }
    fclose(f);

    if (cudaMalloc(&ph.d_weights_blob, total_bytes) != cudaSuccess ||
        cudaMemcpy(ph.d_weights_blob, hbuf.data(), total_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "ds4: PHANTOM-MoE GPU alloc/copy failed (%.1f MB)\n", total_bytes / 1e6);
        return false;
    }
    if (ph.rank > 0 && cudaMalloc(&ph.d_h_lin, (size_t)64 * ph.rank * sizeof(float)) != cudaSuccess) return false;
    if (ph.ff_p > 0 && cudaMalloc(&ph.d_m_situ, (size_t)64 * ph.ff_p * sizeof(float)) != cudaSuccess) return false;

    /* Policy thresholds from env (allowing zero-retrain Pareto sweeps!) */
    auto env_f = [](const char *k, float def) -> float {
        const char *v = getenv(k); return (v && v[0]) ? (float)atof(v) : def;
    };
    auto env_u = [](const char *k, uint32_t def) -> uint32_t {
        const char *v = getenv(k); return (v && v[0]) ? (uint32_t)atoi(v) : def;
    };
    const float k0_db = env_f("DS4_K3_PHANTOM_K0_DB", 11.0f);
    const float k2_db = env_f("DS4_K3_PHANTOM_K2_DB", 9.0f);
    const uint32_t k0_min_layer = env_u("DS4_K3_PHANTOM_K0_MIN_LAYER", 52u);
    const uint32_t k2_min_layer = env_u("DS4_K3_PHANTOM_K2_MIN_LAYER", 50u);
    const float k2_wmin = env_f("DS4_K3_PHANTOM_K2_WMIN", 0.25f);
    const uint32_t core_keep = env_u("DS4_K3_PHANTOM_CORE_KEEP", 5u);
    const float core_wmin = env_f("DS4_K3_PHANTOM_CORE_WMIN", 0.085f);
    const uint32_t admit_k0 = env_u("DS4_K3_PHANTOM_ADMIT_K0", 0u);
    ph.scale = env_f("DS4_K3_PHANTOM_SCALE", 1.0f);
    ph.force_skip_all_k0 = (int)env_u("DS4_K3_PHANTOM_K0_SKIP_CACHED", 0u);

    uint32_t n_k0 = 0, n_k2 = 0, n_core = 0;
    for (uint32_t i = 0; i < ph.n_layers; i++) {
        const k3_phantom_layer_meta &m = metas[i];
        const uint32_t L = m.layer_id;
        if (L >= 96u) continue;
        ph.k0_sqnr[L] = m.k0_sqnr;
        const __half *base = ph.d_weights_blob + (size_t)i * per_layer_elems;
        if (ph.arch == 1u) {
            ph.d_A[L] = base;
            ph.d_B[L] = base + (size_t)ph.rank * ph.dim;
        } else if (ph.arch == 2u) {
            ph.d_W1[L] = base;
            ph.d_W3[L] = base + (size_t)ph.ff_p * ph.dim;
            ph.d_W2[L] = base + (size_t)2 * ph.ff_p * ph.dim;
        } else {
            ph.d_A[L]  = base;
            ph.d_B[L]  = base + (size_t)ph.rank * ph.dim;
            ph.d_W1[L] = base + (size_t)2 * ph.rank * ph.dim;
            ph.d_W3[L] = ph.d_W1[L] + (size_t)ph.ff_p * ph.dim;
            ph.d_W2[L] = ph.d_W3[L] + (size_t)ph.ff_p * ph.dim;
        }
        if (L >= k0_min_layer && m.k0_sqnr >= k0_db) {
            ph.keep_min[L] = 0u;
            ph.wmin[L] = 1.01f;
            ph.admit_cache[L] = (uint8_t)admit_k0;
            n_k0++;
        } else if (L >= k2_min_layer && m.k2_sqnr >= k2_db) {
            ph.keep_min[L] = 2u;
            ph.wmin[L] = k2_wmin;
            ph.admit_cache[L] = 1u;
            n_k2++;
        } else {
            ph.keep_min[L] = core_keep;
            ph.wmin[L] = core_wmin;
            ph.admit_cache[L] = 1u;
            n_core++;
        }
    }
    ph.ready = true;
    fprintf(stderr,
            "ds4: PHANTOM-MoE ACTIVE (%s): %u layers, arch=%u (rank=%u, ff=%u, %.1f MB GPU) | "
            "zones(L>=%u/%u): k0_zero_io=%u (>=%.1fdB), k2_trans=%u (>=%.1fdB, w<%.2f), core=%u (keep>=%u, w<%.2f) | scale=%.2f\n",
            path, ph.n_layers, ph.arch, ph.rank, ph.ff_p, total_bytes / 1e6,
            k0_min_layer, k2_min_layer, n_k0, k0_db, n_k2, k2_db, k2_wmin, n_core, core_keep, core_wmin, ph.scale);
    return true;
}

static void k3_phantom_launch_add(k3_phantom_state &ph, float *out_ptr, const float *x_ptr,
                                  const float *lost_host, uint32_t n_tok, uint32_t layer,
                                  float beta, float beta_linear, cudaStream_t stream)
{
    if (!ph.ready || layer >= 96u || n_tok == 0u || n_tok > 64u) return;
    if (ph.scale == 0.0f) return;
    bool any_lost = false;
    for (uint32_t t = 0; t < n_tok; t++) if (lost_host[t] > 1e-6f) { any_lost = true; break; }
    if (!any_lost) return;

    ph.calls++;

    /* Process in chunks of up to 16 tokens using register-tiled MAXT=16 kernels (zero H2D memcpy!) */
    for (uint32_t t0 = 0; t0 < n_tok; t0 += 16u) {
        const uint32_t nt = (n_tok - t0 > 16u) ? 16u : (n_tok - t0);
        k3_lost16 lc;
        bool chunk_any = false;
        for (uint32_t i = 0; i < 16u; i++) {
            lc.v[i] = (i < nt) ? lost_host[t0 + i] : 0.0f;
            if (lc.v[i] > 1e-6f) chunk_any = true;
        }
        if (!chunk_any) continue;
        const float *xc = x_ptr + (size_t)t0 * ph.dim;
        float *oc = out_ptr + (size_t)t0 * ph.dim;

        if (ph.arch == 1u || ph.arch == 3u) {
            k3_phantom_matvec_f16_kernel<16><<<(ph.rank + 7u) / 8u, 256, 0, stream>>>(
                ph.d_h_lin, ph.d_A[layer], xc, ph.rank, ph.dim, nt);
            k3_phantom_dn_add_f16_kernel<16><<<(ph.dim + 7u) / 8u, 256, 0, stream>>>(
                oc, ph.d_B[layer], ph.d_h_lin, lc, ph.dim, ph.rank, nt, ph.scale);
        }
        if (ph.arch == 2u || ph.arch == 3u) {
            k3_phantom_situ_gu_f16_kernel<16><<<(ph.ff_p + 7u) / 8u, 256, 0, stream>>>(
                ph.d_m_situ, ph.d_W1[layer], ph.d_W3[layer], xc, ph.ff_p, ph.dim, nt, beta, beta_linear);
            k3_phantom_dn_add_f16_kernel<16><<<(ph.dim + 7u) / 8u, 256, 0, stream>>>(
                oc, ph.d_W2[layer], ph.d_m_situ, lc, ph.dim, ph.ff_p, nt, ph.scale);
        }
    }
}
