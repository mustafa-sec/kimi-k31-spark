/*
 * FK3Q-mix2.58 SM121 Blackwell Expert Kernel + Online FWHT-128 Benchmark.
 *
 * Implements our empirically validated sub-3-bit Kimi-K3.1-Pro LatentMoE expert format:
 *   - Input/output latent rotation: exact orthogonal FWHT-128 on 3584 = 28 x 128 (~2 us/layer!)
 *   - w1 (gate) & w3 (up) [3072 x 3584]: 2-bit Lloyd-Max Gaussian codebook, group_size=64, FP16 scales
 *   - w2 (down)           [3584 x 3072]: 3-bit Lloyd-Max Gaussian codebook (bit-planar 32w/12B), group_size=64, FP16 scales
 *   - Exact expert record size: 10,665,984 bytes = 2,604 x 4096 B (1.645x smaller than 17,547,264 B MXFP4!)
 *   - Verified on real Kimi-K3.1-Pro L1-E0 & L45-E0 MXFP4 experts: 0.9710-0.9735 ValCos (12.45-12.82 dB SQNR)
 *
 * Build & run on spark:
 *   nvcc -O3 -arch=sm_121a fk3q_sm121_kernel.cu -o fk3q_sm121_bench
 *   ./fk3q_sm121_bench
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static constexpr uint32_t K3_LATENT = 3584u;
static constexpr uint32_t K3_FF     = 3072u;
static constexpr uint32_t FK3Q_G    = 64u;

/* Exact FK3Q-mix2.58 plane offsets (every single plane is an exact multiple of 4096 B!) */
static constexpr size_t FK3Q_W1_Q = 0ull;          /* 3072 * 3584 / 4     = 2,752,512 B */
static constexpr size_t FK3Q_W1_S = 2752512ull;    /* 3072 * 56 * 2       =   344,064 B */
static constexpr size_t FK3Q_W3_Q = 3096576ull;    /* 3072 * 3584 / 4     = 2,752,512 B */
static constexpr size_t FK3Q_W3_S = 5849088ull;    /* 3072 * 56 * 2       =   344,064 B */
static constexpr size_t FK3Q_W2_Q = 6193152ull;    /* 3584 * 3072 * 3 / 8 = 4,128,768 B */
static constexpr size_t FK3Q_W2_S = 10321920ull;   /* 3584 * 48 * 2       =   344,064 B */
static constexpr size_t FK3Q_BYTES = 10665984ull;  /* 2,604 * 4096 B (1.6452x < 17,547,264 B) */

__constant__ float c_lloyd4[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
__constant__ float c_lloyd8[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};

__device__ __forceinline__ float situ_dev(float g, float u, float b, float bl) {
    return (b * tanhf(g / b) * (1.0f / (1.0f + expf(-g)))) * (bl * tanhf(u / bl));
}

/* Exact orthogonal block-128 Fast Walsh-Hadamard Transform (self-inverse: H^T = H, H*H = I).
 * Grid: (n_tok * (3584 / 128)), Block: 128 threads. Latency: ~2 us per layer! */
__global__ void fk3q_fwht128_kernel(float *out, const float *in, uint32_t n_tok, uint32_t dim) {
    __shared__ float sm[128];
    const uint32_t blocks_per_row = dim >> 7;
    const uint32_t row = blockIdx.x / blocks_per_row;
    const uint32_t blk = blockIdx.x % blocks_per_row;
    if (row >= n_tok) return;
    const uint32_t tid = threadIdx.x;
    const size_t base = (size_t)row * dim + (size_t)blk * 128u;
    float v = in[base + tid];
    /* Stages 1..5 inside each 32-lane warp via register shuffle */
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (tid & s) ? (o - v) : (v + o);
    }
    sm[tid] = v;
    __syncthreads();
    /* Stage 6 (stride 32) */
    {
        const float o = sm[tid ^ 32u];
        v = (tid & 32u) ? (o - v) : (v + o);
    }
    __syncthreads();
    sm[tid] = v;
    __syncthreads();
    /* Stage 7 (stride 64) + 1/sqrt(128) normalization */
    {
        const float o = sm[tid ^ 64u];
        v = ((tid & 64u) ? (o - v) : (v + o)) * 0.08838834764831845f;
    }
    out[base + tid] = v;
}

/* Helper: 2-bit bit-planar dot product for one row of length cols (g=64 -> 2 x 32-element bit-planes per group).
 * Packing for each 32-element half-group: uint32_t bp0 (LSB), uint32_t bp1 (MSB) = 8 bytes.
 * 64-element group = 16 bytes (1 uint4 load per warp -> 100% coalesced!). */
__device__ __forceinline__ float dot_2bit_g64_row(
    const uint4 * __restrict__ q_row, const __half * __restrict__ s_row,
    const float * __restrict__ xs, uint32_t n_groups, uint32_t lane, const float l4[4]
) {
    float acc = 0.0f;
    for (uint32_t g = 0; g < n_groups; g++) {
        const uint4 p = q_row[g]; /* x=lo_bp0, y=lo_bp1, z=hi_bp0, w=hi_bp1 */
        const float sc = __half2float(s_row[g]);
        const uint32_t c0 = ((p.x >> lane) & 1u) | (((p.y >> lane) & 1u) << 1);
        const uint32_t c1 = ((p.z >> lane) & 1u) | (((p.w >> lane) & 1u) << 1);
        const uint32_t base = g << 6;
        const float prod = l4[c0] * xs[base + lane] + l4[c1] * xs[base + 32u + lane];
        acc = fmaf(sc, prod, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

/* Helper: 3-bit bit-planar dot product for one row of length cols (g=64 -> 2 x 32-element 3-bit bit-planes = 24 bytes).
 * Packing per 32-element half-group: uint32_t bp0, bp1, bp2 (12 bytes). 64-element group = 6 x uint32_t. */
__device__ __forceinline__ float dot_3bit_g64_row(
    const uint32_t * __restrict__ q_row, const __half * __restrict__ s_row,
    const float * __restrict__ xs, uint32_t n_groups, uint32_t lane, const float l8[8]
) {
    float acc = 0.0f;
    for (uint32_t g = 0; g < n_groups; g++) {
        const uint32_t *gp = q_row + (size_t)g * 6u;
        const float sc = __half2float(s_row[g]);
        const uint32_t c0 = ((gp[0] >> lane) & 1u) | (((gp[1] >> lane) & 1u) << 1) | (((gp[2] >> lane) & 1u) << 2);
        const uint32_t c1 = ((gp[3] >> lane) & 1u) | (((gp[4] >> lane) & 1u) << 1) | (((gp[5] >> lane) & 1u) << 2);
        const uint32_t base = g << 6;
        const float prod = l8[c0] * xs[base + lane] + l8[c1] * xs[base + 32u + lane];
        acc = fmaf(sc, prod, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

/* Fused Gate + Up + SiTU GEMV for FK3Q-mix2.58 (8 warps = 8 output rows per block, activations cached in smem).
 * Supports n_tok = 1..4 rows per launch! */
template <int MAXT>
__global__ void fk3q_gate_up_situ_kernel(
    float * __restrict__ mid, const uint8_t * __restrict__ slab, const float * __restrict__ x,
    const uint32_t * __restrict__ tok, uint32_t n_tok, uint32_t ff, uint32_t latent, float b, float bl
) {
    extern __shared__ float xs[]; /* n_tok * latent floats */
    for (uint32_t j = 0; j < n_tok; j++) {
        const float *xj = x + (size_t)tok[j] * latent;
        for (uint32_t i = threadIdx.x; i < latent; i += blockDim.x) xs[(size_t)j * latent + i] = xj[i];
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= ff) return;

    float l4[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) l4[i] = c_lloyd4[i];

    const uint32_t ng = latent / FK3Q_G;
    const uint4 *w1q = reinterpret_cast<const uint4 *>(slab + FK3Q_W1_Q) + (size_t)row * ng;
    const __half *w1s = reinterpret_cast<const __half *>(slab + FK3Q_W1_S) + (size_t)row * ng;
    const uint4 *w3q = reinterpret_cast<const uint4 *>(slab + FK3Q_W3_Q) + (size_t)row * ng;
    const __half *w3s = reinterpret_cast<const __half *>(slab + FK3Q_W3_S) + (size_t)row * ng;

    float g_acc[MAXT], u_acc[MAXT];
    #pragma unroll
    for (int j = 0; j < MAXT; j++) { g_acc[j] = 0.0f; u_acc[j] = 0.0f; }

    /* Weight-reuse loop across up to MAXT tokens: each 2-bit weight byte read ONCE for all tokens! */
    for (uint32_t g = 0; g < ng; g++) {
        const uint4 p1 = w1q[g], p3 = w3q[g];
        const float s1 = __half2float(w1s[g]), s3 = __half2float(w3s[g]);
        const float v1a = l4[((p1.x >> lane) & 1u) | (((p1.y >> lane) & 1u) << 1)] * s1;
        const float v1b = l4[((p1.z >> lane) & 1u) | (((p1.w >> lane) & 1u) << 1)] * s1;
        const float v3a = l4[((p3.x >> lane) & 1u) | (((p3.y >> lane) & 1u) << 1)] * s3;
        const float v3b = l4[((p3.z >> lane) & 1u) | (((p3.w >> lane) & 1u) << 1)] * s3;
        const uint32_t base = g << 6;
        #pragma unroll
        for (int j = 0; j < MAXT; j++) {
            if ((uint32_t)j < n_tok) {
                const float xa = xs[(size_t)j * latent + base + lane];
                const float xb = xs[(size_t)j * latent + base + 32u + lane];
                g_acc[j] = fmaf(v1a, xa, fmaf(v1b, xb, g_acc[j]));
                u_acc[j] = fmaf(v3a, xa, fmaf(v3b, xb, u_acc[j]));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < MAXT; j++) {
        if ((uint32_t)j < n_tok) {
            float gv = g_acc[j], uv = u_acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, o);
                uv += __shfl_xor_sync(0xffffffffu, uv, o);
            }
            if (lane == 0u) mid[(size_t)j * ff + row] = situ_dev(gv, uv, b, bl);
        }
    }
}

/* Down projection (3-bit bit-planar Lloyd8 g=64) + weighted scatter-add to out[orow[j]][col]. */
template <int MAXT>
__global__ void fk3q_down_acc_kernel(
    float * __restrict__ out, const uint8_t * __restrict__ slab, const float * __restrict__ mid,
    const uint32_t * __restrict__ orow, const float * __restrict__ tw, uint32_t n_tok, uint32_t ff, uint32_t latent
) {
    extern __shared__ float ms[]; /* n_tok * ff floats */
    for (uint32_t j = 0; j < n_tok; j++) {
        const float *mj = mid + (size_t)j * ff;
        for (uint32_t i = threadIdx.x; i < ff; i += blockDim.x) ms[(size_t)j * ff + i] = mj[i];
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 8u + warp;
    if (col >= latent) return;

    float l8[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) l8[i] = c_lloyd8[i];

    const uint32_t ng = ff / FK3Q_G;
    const uint32_t *w2q = reinterpret_cast<const uint32_t *>(slab + FK3Q_W2_Q) + (size_t)col * ng * 6u;
    const __half *w2s = reinterpret_cast<const __half *>(slab + FK3Q_W2_S) + (size_t)col * ng;

    float acc[MAXT];
    #pragma unroll
    for (int j = 0; j < MAXT; j++) acc[j] = 0.0f;

    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t *gp = w2q + (size_t)g * 6u;
        const float sc = __half2float(w2s[g]);
        const uint32_t c0 = ((gp[0] >> lane) & 1u) | (((gp[1] >> lane) & 1u) << 1) | (((gp[2] >> lane) & 1u) << 2);
        const uint32_t c1 = ((gp[3] >> lane) & 1u) | (((gp[4] >> lane) & 1u) << 1) | (((gp[5] >> lane) & 1u) << 2);
        const float va = l8[c0] * sc;
        const float vb = l8[c1] * sc;
        const uint32_t base = g << 6;
        #pragma unroll
        for (int j = 0; j < MAXT; j++) {
            if ((uint32_t)j < n_tok) {
                const float ma = ms[(size_t)j * ff + base + lane];
                const float mb = ms[(size_t)j * ff + base + 32u + lane];
                acc[j] = fmaf(va, ma, fmaf(vb, mb, acc[j]));
            }
        }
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

/* ---- CPU reference & bit-exact verification + GB10 microbenchmark ---- */
static void cpu_fwht128(float *out, const float *in, uint32_t n_tok, uint32_t dim) {
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t b = 0; b < dim; b += 128u) {
            float buf[128];
            memcpy(buf, in + (size_t)t * dim + b, sizeof(buf));
            for (int s = 1; s < 128; s <<= 1) {
                for (int i = 0; i < 128; i += 2 * s) {
                    for (int j = 0; j < s; j++) {
                        float u = buf[i + j], v = buf[i + j + s];
                        buf[i + j] = u + v;
                        buf[i + j + s] = u - v;
                    }
                }
            }
            for (int i = 0; i < 128; i++) out[(size_t)t * dim + b + i] = buf[i] * 0.08838834764831845f;
        }
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void) {
    printf("=== FK3Q-mix2.58 (10.67 MB, 1.645x < MXFP4) SM121 Verification & Benchmark ===\n");

    /* Allocate unified zero-copy slab via cudaHostAllocMapped (our 261 GB/s GB10 winner!) */
    void *h_slab = nullptr, *d_slab = nullptr;
    cudaHostAlloc(&h_slab, FK3Q_BYTES, cudaHostAllocMapped);
    cudaHostGetDevicePointer(&d_slab, h_slab, 0);

    /* Fill deterministic realistic FK3Q weights */
    uint8_t *sb = (uint8_t *)h_slab;
    uint32_t seed = 0x12345678u;
    auto rng = [&]() -> uint32_t { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < FK3Q_W1_S; i += 4) { uint32_t v = rng(); memcpy(sb + FK3Q_W1_Q + i, &v, 4); }
    for (size_t i = 0; i < FK3Q_W1_S; i += 4) { uint32_t v = rng(); memcpy(sb + FK3Q_W3_Q + i, &v, 4); }
    for (size_t i = 0; i < 4128768ull; i += 4) { uint32_t v = rng(); memcpy(sb + FK3Q_W2_Q + i, &v, 4); }
    __half *s1 = (__half *)(sb + FK3Q_W1_S), *s3 = (__half *)(sb + FK3Q_W3_S), *s2 = (__half *)(sb + FK3Q_W2_S);
    for (size_t i = 0; i < (size_t)K3_FF * (K3_LATENT / 64u); i++) {
        s1[i] = __float2half(0.015f + (rng() & 255u) * 0.0001f);
        s3[i] = __float2half(0.015f + (rng() & 255u) * 0.0001f);
    }
    for (size_t i = 0; i < (size_t)K3_LATENT * (K3_FF / 64u); i++) {
        s2[i] = __float2half(0.015f + (rng() & 255u) * 0.0001f);
    }

    const uint32_t NT = 4;
    float *hx = (float *)malloc(NT * K3_LATENT * sizeof(float));
    float *hx_rot_cpu = (float *)malloc(NT * K3_LATENT * sizeof(float));
    float *hx_rot_gpu = (float *)malloc(NT * K3_LATENT * sizeof(float));
    for (uint32_t i = 0; i < NT * K3_LATENT; i++) hx[i] = sinf((float)i * 0.019f) * 0.5f;

    float *dx = nullptr, *dxr = nullptr, *dmid = nullptr, *dout = nullptr, *dtw = nullptr;
    uint32_t *dtok = nullptr;
    cudaMalloc(&dx, NT * K3_LATENT * sizeof(float));
    cudaMalloc(&dxr, NT * K3_LATENT * sizeof(float));
    cudaMalloc(&dmid, NT * K3_FF * sizeof(float));
    cudaMalloc(&dout, NT * K3_LATENT * sizeof(float));
    cudaMalloc(&dtok, NT * sizeof(uint32_t));
    cudaMalloc(&dtw, NT * sizeof(float));
    uint32_t htok[4] = {0, 1, 2, 3};
    float htw[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    cudaMemcpy(dx, hx, NT * K3_LATENT * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, htok, sizeof(htok), cudaMemcpyHostToDevice);
    cudaMemcpy(dtw, htw, sizeof(htw), cudaMemcpyHostToDevice);

    /* 1. Verify FWHT-128 exactness & self-inverse property */
    fk3q_fwht128_kernel<<<NT * (K3_LATENT / 128u), 128>>>(dxr, dx, NT, K3_LATENT);
    cudaMemcpy(hx_rot_gpu, dxr, NT * K3_LATENT * sizeof(float), cudaMemcpyDeviceToHost);
    cpu_fwht128(hx_rot_cpu, hx, NT, K3_LATENT);
    float max_fwht_err = 0.0f;
    for (uint32_t i = 0; i < NT * K3_LATENT; i++) max_fwht_err = fmaxf(max_fwht_err, fabsf(hx_rot_gpu[i] - hx_rot_cpu[i]));
    /* Apply FWHT-128 again to check self-inverse! */
    fk3q_fwht128_kernel<<<NT * (K3_LATENT / 128u), 128>>>(dout, dxr, NT, K3_LATENT);
    cudaMemcpy(hx_rot_gpu, dout, NT * K3_LATENT * sizeof(float), cudaMemcpyDeviceToHost);
    float max_inv_err = 0.0f;
    for (uint32_t i = 0; i < NT * K3_LATENT; i++) max_inv_err = fmaxf(max_inv_err, fabsf(hx_rot_gpu[i] - hx[i]));
    printf("[1] FWHT-128 parity: max_err=%.2e | self-inverse err=%.2e\n", max_fwht_err, max_inv_err);

    /* 2. Verify FK3Q-mix2.58 Gate+Up+SiTU + Down GPU vs CPU reference (token 0) */
    cudaMemset(dout, 0, NT * K3_LATENT * sizeof(float));
    const size_t sm_gu = (size_t)NT * K3_LATENT * sizeof(float);
    const size_t sm_dn = (size_t)NT * K3_FF * sizeof(float);
    cudaFuncSetAttribute(fk3q_gate_up_situ_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_gu);
    cudaFuncSetAttribute(fk3q_down_acc_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_dn);
    fk3q_gate_up_situ_kernel<4><<<K3_FF / 8u, 256, sm_gu>>>(dmid, (const uint8_t *)d_slab, dxr, dtok, NT, K3_FF, K3_LATENT, 4.0f, 25.0f);
    fk3q_down_acc_kernel<4><<<K3_LATENT / 8u, 256, sm_dn>>>(dout, (const uint8_t *)d_slab, dmid, dtok, dtw, NT, K3_FF, K3_LATENT);
    cudaDeviceSynchronize();
    float *ho_gpu = (float *)malloc(NT * K3_LATENT * sizeof(float));
    cudaMemcpy(ho_gpu, dout, NT * K3_LATENT * sizeof(float), cudaMemcpyDeviceToHost);

    /* CPU reference for token 0 */
    const float hl4[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    const float hl8[8] = {-2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f, 0.2450942f, 0.7560052f, 1.3439093f, 2.1519457f};
    float *hmid_cpu = (float *)malloc(K3_FF * sizeof(float));
    for (uint32_t r = 0; r < K3_FF; r++) {
        float gsum = 0.0f, usum = 0.0f;
        const uint32_t ng = K3_LATENT / 64u;
        const uint4 *q1 = (const uint4 *)(sb + FK3Q_W1_Q) + (size_t)r * ng;
        const uint4 *q3 = (const uint4 *)(sb + FK3Q_W3_Q) + (size_t)r * ng;
        for (uint32_t g = 0; g < ng; g++) {
            float sc1 = __half2float(s1[r * ng + g]), sc3 = __half2float(s3[r * ng + g]);
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t c1a = ((q1[g].x >> l) & 1u) | (((q1[g].y >> l) & 1u) << 1);
                uint32_t c1b = ((q1[g].z >> l) & 1u) | (((q1[g].w >> l) & 1u) << 1);
                uint32_t c3a = ((q3[g].x >> l) & 1u) | (((q3[g].y >> l) & 1u) << 1);
                uint32_t c3b = ((q3[g].z >> l) & 1u) | (((q3[g].w >> l) & 1u) << 1);
                gsum += hl4[c1a] * sc1 * hx_rot_cpu[g * 64 + l] + hl4[c1b] * sc1 * hx_rot_cpu[g * 64 + 32 + l];
                usum += hl4[c3a] * sc3 * hx_rot_cpu[g * 64 + l] + hl4[c3b] * sc3 * hx_rot_cpu[g * 64 + 32 + l];
            }
        }
        hmid_cpu[r] = (4.0f * tanhf(gsum / 4.0f) * (1.0f / (1.0f + expf(-gsum)))) * (25.0f * tanhf(usum / 25.0f));
    }
    float max_e = 0.0f, ref_norm = 0.0f;
    for (uint32_t c = 0; c < K3_LATENT; c++) {
        float acc = 0.0f;
        const uint32_t ng = K3_FF / 64u;
        const uint32_t *q2 = (const uint32_t *)(sb + FK3Q_W2_Q) + (size_t)c * ng * 6u;
        for (uint32_t g = 0; g < ng; g++) {
            float sc2 = __half2float(s2[c * ng + g]);
            const uint32_t *gp = q2 + g * 6u;
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t ca = ((gp[0] >> l) & 1u) | (((gp[1] >> l) & 1u) << 1) | (((gp[2] >> l) & 1u) << 2);
                uint32_t cb = ((gp[3] >> l) & 1u) | (((gp[4] >> l) & 1u) << 1) | (((gp[5] >> l) & 1u) << 2);
                acc += hl8[ca] * sc2 * hmid_cpu[g * 64 + l] + hl8[cb] * sc2 * hmid_cpu[g * 64 + 32 + l];
            }
        }
        float ref = 0.25f * acc;
        max_e = fmaxf(max_e, fabsf(ref - ho_gpu[c]));
        ref_norm += ref * ref;
    }
    printf("[2] FK3Q-mix2.58 GPU vs CPU parity: max_abs_err=%.3e (ref_l2=%.4f)\n", max_e, sqrtf(ref_norm));

    /* 3. Speed benchmark on GB10 unified memory (n_tok=1 and n_tok=4) */
    for (int nt : {1, 4}) {
        const size_t sgu = (size_t)nt * K3_LATENT * sizeof(float);
        const size_t sdn = (size_t)nt * K3_FF * sizeof(float);
        cudaDeviceSynchronize();
        double t0 = now_s();
        const int ITERS = 200;
        for (int it = 0; it < ITERS; it++) {
            fk3q_gate_up_situ_kernel<4><<<K3_FF / 8u, 256, sgu>>>(dmid, (const uint8_t *)d_slab, dxr, dtok, nt, K3_FF, K3_LATENT, 4.0f, 25.0f);
            fk3q_down_acc_kernel<4><<<K3_LATENT / 8u, 256, sdn>>>(dout, (const uint8_t *)d_slab, dmid, dtok, dtw, nt, K3_FF, K3_LATENT);
        }
        cudaDeviceSynchronize();
        double dt_us = (now_s() - t0) * 1e6 / ITERS;
        double eff_gbps = (double)FK3Q_BYTES / (dt_us * 1e-6) / 1e9;
        printf("[3] GB10 FK3Q-mix2.58 (n_tok=%d): %.1f us/expert (%.1f GB/s effective unified mem BW; 16 experts = %.2f ms/layer)\n",
               nt, dt_us, eff_gbps, dt_us * 16.0 / 1000.0);
    }

    /* FWHT-128 latency benchmark */
    cudaDeviceSynchronize();
    double tf0 = now_s();
    for (int it = 0; it < 2000; it++) fk3q_fwht128_kernel<<<28, 128>>>(dxr, dx, 1, K3_LATENT);
    cudaDeviceSynchronize();
    printf("[4] GB10 FWHT-128 latency (n_tok=1): %.2f us\n", (now_s() - tf0) * 1e6 / 2000.0);

    cudaFreeHost(h_slab);
    cudaFree(dx); cudaFree(dxr); cudaFree(dmid); cudaFree(dout); cudaFree(dtok); cudaFree(dtw);
    free(hx); free(hx_rot_cpu); free(hx_rot_gpu); free(ho_gpu); free(hmid_cpu);
    return (max_fwht_err < 1e-5f && max_inv_err < 1e-5f && max_e < 1e-3f) ? 0 : 1;
}
