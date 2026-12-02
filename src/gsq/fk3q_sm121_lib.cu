/*
 * libfk3q_sm121.so: Shared CUDA library exposing our verified V4 FK3Q-mix2.58
 * SM121 Blackwell expert kernels + online FWHT-128 for direct PyTorch/ctypes & ds4-kimi-spark integration.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr uint32_t K3_LATENT  = 3584u;
static constexpr uint32_t K3_FF      = 3072u;
static constexpr size_t   FK3Q_W1_Q  = 0ull;
static constexpr size_t   FK3Q_W1_S  = 2752512ull;
static constexpr size_t   FK3Q_W3_Q  = 3096576ull;
static constexpr size_t   FK3Q_W3_S  = 5849088ull;
static constexpr size_t   FK3Q_W2_Q  = 6193152ull;
static constexpr size_t   FK3Q_W2_S  = 10321920ull;
static constexpr size_t   FK3Q_BYTES = 10665984ull;

__device__ __forceinline__ float dec_l4(uint32_t c) {
    const float mag = ((c == 0u) | (c == 3u)) ? 1.5104176f : 0.4527800f;
    return (c >= 2u) ? mag : -mag;
}
__device__ __forceinline__ float dec_l8(uint32_t c) {
    const uint32_t sgn = c & 4u;
    const uint32_t m = sgn ? (c & 3u) : (3u - (c & 3u));
    const float mag = (m < 2u) ? (m == 0u ? 0.2450942f : 0.7560052f)
                               : (m == 2u ? 1.3439093f : 2.1519457f);
    return sgn ? mag : -mag;
}
__device__ __forceinline__ float situ_dev(float g, float u, float b, float bl) {
    return (b * tanhf(g / b) * (1.0f / (1.0f + expf(-g)))) * (bl * tanhf(u / bl));
}

__global__ void fk3q_fwht128_kernel(float *out, const float *in, uint32_t n_tok, uint32_t dim) {
    __shared__ float sm[128];
    const uint32_t blocks_per_row = dim >> 7;
    const uint32_t row = blockIdx.x / blocks_per_row;
    const uint32_t blk = blockIdx.x % blocks_per_row;
    if (row >= n_tok) return;
    const uint32_t tid = threadIdx.x;
    const size_t base = (size_t)row * dim + (size_t)blk * 128u;
    float v = in[base + tid];
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (tid & s) ? (o - v) : (v + o);
    }
    sm[tid] = v;
    __syncthreads();
    {
        const float o = sm[tid ^ 32u];
        v = (tid & 32u) ? (o - v) : (v + o);
    }
    __syncthreads();
    sm[tid] = v;
    __syncthreads();
    {
        const float o = sm[tid ^ 64u];
        v = ((tid & 64u) ? (o - v) : (v + o)) * 0.08838834764831845f;
    }
    out[base + tid] = v;
}

template <int MAXT>
__global__ void __launch_bounds__(256, 4) fk3q_v4_gu_kernel(
    float * __restrict__ mid, const uint8_t * __restrict__ slab, const float * __restrict__ x,
    const uint32_t * __restrict__ tok, uint32_t n_tok, uint32_t ff, uint32_t latent, float b, float bl
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= ff) return;

    const uint32_t n_words = latent >> 4; /* 224 */
    const uint32_t ng = latent >> 6;      /* 56 */
    const uint32_t *w1q = reinterpret_cast<const uint32_t *>(slab + FK3Q_W1_Q) + (size_t)row * n_words;
    const __half   *w1s = reinterpret_cast<const __half *>(slab + FK3Q_W1_S)   + (size_t)row * ng;
    const uint32_t *w3q = reinterpret_cast<const uint32_t *>(slab + FK3Q_W3_Q) + (size_t)row * n_words;
    const __half   *w3s = reinterpret_cast<const __half *>(slab + FK3Q_W3_S)   + (size_t)row * ng;

    const float *xp[MAXT];
    #pragma unroll
    for (int j = 0; j < MAXT; j++) xp[j] = x + (size_t)tok[j < (int)n_tok ? j : 0] * latent;

    float ga[MAXT], ua[MAXT];
    #pragma unroll
    for (int j = 0; j < MAXT; j++) { ga[j] = 0.0f; ua[j] = 0.0f; }

    for (uint32_t iter = 0; iter < 7u; iter++) {
        const uint32_t widx = iter * 32u + lane;
        const uint32_t g = widx >> 2;
        uint32_t v1 = w1q[widx], v3 = w3q[widx];
        const float s1 = __half2float(w1s[g]), s3 = __half2float(w3s[g]);
        const uint32_t base = widx << 4;
        float gs[MAXT], us[MAXT];
        #pragma unroll
        for (int j = 0; j < MAXT; j++) { gs[j] = 0.0f; us[j] = 0.0f; }
        for (int q = 0; q < 4; q++) {
            float f1[4], f3[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                f1[k] = dec_l4(v1 & 3u); v1 >>= 2;
                f3[k] = dec_l4(v3 & 3u); v3 >>= 2;
            }
            const uint32_t off = base + (q << 2);
            #pragma unroll
            for (int j = 0; j < MAXT; j++) {
                const float4 xv = *reinterpret_cast<const float4 *>(xp[j] + off);
                gs[j] = fmaf(f1[0], xv.x, fmaf(f1[1], xv.y, fmaf(f1[2], xv.z, fmaf(f1[3], xv.w, gs[j]))));
                us[j] = fmaf(f3[0], xv.x, fmaf(f3[1], xv.y, fmaf(f3[2], xv.z, fmaf(f3[3], xv.w, us[j]))));
            }
        }
        #pragma unroll
        for (int j = 0; j < MAXT; j++) {
            ga[j] = fmaf(s1, gs[j], ga[j]);
            ua[j] = fmaf(s3, us[j], ua[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < MAXT; j++) {
        if ((uint32_t)j < n_tok) {
            float gv = ga[j], uv = ua[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, o);
                uv += __shfl_xor_sync(0xffffffffu, uv, o);
            }
            if (lane == 0u) mid[(size_t)j * ff + row] = situ_dev(gv, uv, b, bl);
        }
    }
}

template <int MAXT>
__global__ void __launch_bounds__(256, 4) fk3q_v4_down_kernel(
    float * __restrict__ out, const uint8_t * __restrict__ slab, const float * __restrict__ mid,
    const uint32_t * __restrict__ orow, const float * __restrict__ tw, uint32_t n_tok, uint32_t ff, uint32_t latent
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 8u + warp;
    if (col >= latent) return;

    const uint32_t nhg = ff >> 5; /* 96 */
    const uint32_t ng  = ff >> 6; /* 48 */
    const uint32_t *w2p0 = reinterpret_cast<const uint32_t *>(slab + FK3Q_W2_Q) + (size_t)col * nhg * 3u;
    const uint32_t *w2p1 = w2p0 + nhg;
    const uint32_t *w2p2 = w2p1 + nhg;
    const __half   *w2s  = reinterpret_cast<const __half *>(slab + FK3Q_W2_S) + (size_t)col * ng;

    float acc[MAXT];
    #pragma unroll
    for (int j = 0; j < MAXT; j++) acc[j] = 0.0f;

    for (uint32_t iter = 0; iter < 3u; iter++) {
        const uint32_t hg = iter * 32u + lane;
        const uint32_t u0 = w2p0[hg], u1 = w2p1[hg], u2 = w2p2[hg];
        const float sc = __half2float(w2s[hg >> 1]);
        const uint32_t base = hg << 5;
        const uint32_t ch[4] = {
            u0 & 0xffffffu,
            (u0 >> 24) | ((u1 & 0xffffu) << 8),
            (u1 >> 16) | ((u2 & 0xffu) << 16),
            u2 >> 8
        };
        float ls[MAXT];
        #pragma unroll
        for (int j = 0; j < MAXT; j++) ls[j] = 0.0f;
        for (int c = 0; c < 4; c++) {
            uint32_t bits = ch[c];
            const uint32_t cb = base + (c << 3);
            for (int q = 0; q < 2; q++) {
                float fw[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) { fw[k] = dec_l8(bits & 7u); bits >>= 3; }
                const uint32_t off = cb + (q << 2);
                #pragma unroll
                for (int j = 0; j < MAXT; j++) {
                    const float4 mv = *reinterpret_cast<const float4 *>(mid + (size_t)(j < (int)n_tok ? j : 0) * ff + off);
                    ls[j] = fmaf(fw[0], mv.x, fmaf(fw[1], mv.y, fmaf(fw[2], mv.z, fmaf(fw[3], mv.w, ls[j]))));
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < MAXT; j++) acc[j] = fmaf(sc, ls[j], acc[j]);
    }
    #pragma unroll
    for (int j = 0; j < MAXT; j++) {
        if ((uint32_t)j < n_tok) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0u) out[(size_t)orow[j] * latent + col] += tw[j] * v;
        }
    }
}

extern "C" int fk3q_run_expert(
    const void *slab_dev, const float *x_in, float *out_buf,
    uint32_t n_tok, float beta, float beta_linear
) {
    if (!slab_dev || !x_in || !out_buf || n_tok == 0u) return 0;
    float *xr = nullptr, *mid = nullptr, *yr = nullptr, *tw = nullptr;
    uint32_t *tok = nullptr;
    if (cudaMalloc(&xr, (size_t)n_tok * K3_LATENT * sizeof(float)) != cudaSuccess) return 0;
    if (cudaMalloc(&mid, (size_t)n_tok * K3_FF * sizeof(float)) != cudaSuccess) { cudaFree(xr); return 0; }
    if (cudaMalloc(&yr, (size_t)n_tok * K3_LATENT * sizeof(float)) != cudaSuccess) { cudaFree(xr); cudaFree(mid); return 0; }
    if (cudaMalloc(&tok, (size_t)n_tok * sizeof(uint32_t)) != cudaSuccess) { cudaFree(xr); cudaFree(mid); cudaFree(yr); return 0; }
    if (cudaMalloc(&tw, (size_t)n_tok * sizeof(float)) != cudaSuccess) { cudaFree(xr); cudaFree(mid); cudaFree(yr); cudaFree(tok); return 0; }

    uint32_t *htok = new uint32_t[n_tok];
    float *htw = new float[n_tok];
    for (uint32_t i = 0; i < n_tok; i++) { htok[i] = i; htw[i] = 1.0f; }
    cudaMemcpy(tok, htok, (size_t)n_tok * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(tw, htw, (size_t)n_tok * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(yr, 0, (size_t)n_tok * K3_LATENT * sizeof(float));

    fk3q_fwht128_kernel<<<n_tok * (K3_LATENT / 128u), 128>>>(xr, x_in, n_tok, K3_LATENT);

    for (uint32_t off = 0; off < n_tok; ) {
        const uint32_t chunk = (n_tok - off >= 4u) ? 4u : (n_tok - off);
        if (chunk == 1u) {
            fk3q_v4_gu_kernel<1><<<K3_FF / 8u, 256>>>(mid + (size_t)off * K3_FF, (const uint8_t *)slab_dev, xr, tok + off, 1, K3_FF, K3_LATENT, beta, beta_linear);
            fk3q_v4_down_kernel<1><<<K3_LATENT / 8u, 256>>>(yr, (const uint8_t *)slab_dev, mid + (size_t)off * K3_FF, tok + off, tw + off, 1, K3_FF, K3_LATENT);
        } else if (chunk == 2u) {
            fk3q_v4_gu_kernel<2><<<K3_FF / 8u, 256>>>(mid + (size_t)off * K3_FF, (const uint8_t *)slab_dev, xr, tok + off, 2, K3_FF, K3_LATENT, beta, beta_linear);
            fk3q_v4_down_kernel<2><<<K3_LATENT / 8u, 256>>>(yr, (const uint8_t *)slab_dev, mid + (size_t)off * K3_FF, tok + off, tw + off, 2, K3_FF, K3_LATENT);
        } else {
            fk3q_v4_gu_kernel<4><<<K3_FF / 8u, 256>>>(mid + (size_t)off * K3_FF, (const uint8_t *)slab_dev, xr, tok + off, chunk, K3_FF, K3_LATENT, beta, beta_linear);
            fk3q_v4_down_kernel<4><<<K3_LATENT / 8u, 256>>>(yr, (const uint8_t *)slab_dev, mid + (size_t)off * K3_FF, tok + off, tw + off, chunk, K3_FF, K3_LATENT);
        }
        off += chunk;
    }

    fk3q_fwht128_kernel<<<n_tok * (K3_LATENT / 128u), 128>>>(out_buf, yr, n_tok, K3_LATENT);
    const cudaError_t err = cudaDeviceSynchronize();
    delete[] htok; delete[] htw;
    cudaFree(xr); cudaFree(mid); cudaFree(yr); cudaFree(tok); cudaFree(tw);
    return err == cudaSuccess ? 1 : 0;
}
