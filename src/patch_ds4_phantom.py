#!/usr/bin/env python3
"""Clean, idempotent patcher wiring Kimi-Spark Benchmark PHANTOM-MoE (ds4_phantom.cuh) into ds4_cuda.cu."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("$KIMI_DIR/ds4-kimi-spark/ds4_cuda.cu")
s = p.read_text()

if '#include "ds4_phantom.cuh"' in s:
    print("ds4_cuda.cu already patched with PHANTOM-MoE")
    sys.exit(0)

def replace_once(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{tag}] expected 1 match, found {cnt}")
    return src.replace(old, new, 1)

# 1. Include ds4_phantom.cuh + add k3_phantom_state member to struct k3_raw_pool
s = replace_once(
    s,
    "struct k3_gemm32_scratch;   /* K3-ES */\nstruct k3_raw_pool {",
    '#include "ds4_phantom.cuh"\n\nstruct k3_gemm32_scratch;   /* K3-ES */\nstruct k3_raw_pool {\n    k3_phantom_state phantom;',
    "include+member",
)

# 2. Load DS4_K3_PHANTOM in k3_raw_prepare right after skip_mode log
s = replace_once(
    s,
    '    if (p.skip_mode) fprintf(stderr, "ds4: kimi-k3 expert skipping %s: disk-miss experts with weight < %.3f, max %u per layer, keep >= %u per token, renorm %d\\n",\n'
    '                             p.skip_mode == 1 ? "ON" : "observe only", p.skip_wmin, p.skip_max, p.skip_keep_min, p.skip_renorm);',
    '    { const char *ph = getenv("DS4_K3_PHANTOM");\n'
    '      if (ph && ph[0] && k3_phantom_load(p.phantom, ph)) { p.skip_mode = 1; p.skip_renorm = 0; } }\n'
    '    if (p.skip_mode) fprintf(stderr, "ds4: kimi-k3 expert skipping %s: disk-miss experts with weight < %.3f, max %u per layer, keep >= %u per token, renorm %d\\n",\n'
    '                             p.skip_mode == 1 ? "ON" : "observe only", p.skip_wmin, p.skip_max, p.skip_keep_min, p.skip_renorm);',
    "phantom_load",
)

# 3. Per-layer depth-adaptive skip + hoisted lost[64] + k0 zero-I/O short-circuit in k3_moe_raw_batch_impl
old_skip = """    uint8_t skip[1024];
    float wscale[64];
    memset(skip, 0, sizeof(skip));
    const bool skip_on = p.skip_mode != 0 && (n_tok == 1u || p.verify != 0) && n_tok <= 64u;
    if (skip_on) {
        for (uint32_t t = 0; t < n_tok; t++) wscale[t] = 1.0f;
        const uint64_t lkey = (uint64_t)layer << 20;
        uint8_t cls[1024];                       /* 0xff unknown, 0 device, 1 in flight, 2 host, 3 disk */
        float wmax[1024];
        memset(cls, 0xff, sizeof(cls));
        uint32_t cand[1024], n_cand = 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint32_t i = 0; i < n_used; i++) {
                const int32_t ei = selected[(size_t)t * n_used + i];
                if (ei < 0 || ei >= 1024) return 0;
                const uint32_t e = (uint32_t)ei;
                const float w = weights[(size_t)t * n_used + i];
                if (cls[e] == 0xff) {
                    const int d = p.dc.lookup(lkey | e, false);
                    if (d >= 0) cls[e] = p.dc.filling[(uint32_t)d] ? 1 : 0;
                    else cls[e] = p.hc.lookup(lkey | e, false) >= 0 ? 2 : 3;
                    wmax[e] = w;
                    if (cls[e] == 3) cand[n_cand++] = e;
                } else if (w > wmax[e]) wmax[e] = w;
            }
        }
        for (uint32_t i = 0; i < n_cand; i++) {   /* observation: disk-miss experts by weight */
            const float w = wmax[cand[i]];
            p.skip_obs_n++;
            p.skip_obs[w < 0.01f ? 0 : w < 0.02f ? 1 : w < 0.03f ? 2 : w < 0.04f ? 3 : w < 0.06f ? 4 : 5]++;
        }
        if (p.skip_mode == 1 && n_cand) {
            for (uint32_t i = 1; i < n_cand; i++) {   /* lightest first */
                const uint32_t v = cand[i]; uint32_t j = i;
                while (j > 0 && wmax[cand[j - 1u]] > wmax[v]) { cand[j] = cand[j - 1u]; j--; }
                cand[j] = v;
            }
            uint32_t kept[64]; float lost[64];
            for (uint32_t t = 0; t < n_tok; t++) { kept[t] = n_used; lost[t] = 0.0f; }
            uint32_t n_skip = 0;
            for (uint32_t i = 0; i < n_cand && (p.skip_max == 0u || n_skip < p.skip_max); i++) {
                const uint32_t e = cand[i];
                if (!(wmax[e] < p.skip_wmin)) break;
                bool okk = true;
                for (uint32_t t = 0; t < n_tok && okk; t++)
                    for (uint32_t k = 0; k < n_used; k++)
                        if ((uint32_t)selected[(size_t)t * n_used + k] == e) { if (kept[t] <= p.skip_keep_min) okk = false; break; }
                if (!okk) continue;
                skip[e] = 1; n_skip++;
                for (uint32_t t = 0; t < n_tok; t++)
                    for (uint32_t k = 0; k < n_used; k++)
                        if ((uint32_t)selected[(size_t)t * n_used + k] == e) { kept[t]--; lost[t] += weights[(size_t)t * n_used + k]; break; }
            }
            p.skipped += n_skip;
            for (uint32_t t = 0; t < n_tok; t++) {
                p.skip_mass_e6 += (uint64_t)(lost[t] * 1e6f);
                if (p.skip_renorm && lost[t] > 0.0f && lost[t] < 0.999f) wscale[t] = 1.0f / (1.0f - lost[t]);
            }
        }
    }"""

new_skip = """    uint8_t skip[1024];
    float wscale[64];
    float lost[64];
    memset(skip, 0, sizeof(skip));
    memset(lost, 0, sizeof(lost));
    const bool phantom_on = p.phantom.ready && layer < 96u;
    const bool admit_layer = !(phantom_on && !p.phantom.admit_cache[layer]);
    const float eff_wmin = phantom_on ? p.phantom.wmin[layer] : p.skip_wmin;
    const uint32_t eff_keep = phantom_on ? p.phantom.keep_min[layer] : p.skip_keep_min;
    const bool k0_skip_all = phantom_on && eff_keep == 0u && p.phantom.force_skip_all_k0 != 0;
    const bool phantom_prefill = phantom_on && getenv("DS4_K3_PHANTOM_PREFILL") && atoi(getenv("DS4_K3_PHANTOM_PREFILL")) != 0;
    const bool skip_on = p.skip_mode != 0 && (n_tok == 1u || p.verify != 0 || phantom_prefill) && n_tok <= 64u;
    if (skip_on) {
        for (uint32_t t = 0; t < n_tok; t++) wscale[t] = 1.0f;
        const uint64_t lkey = (uint64_t)layer << 20;
        uint8_t cls[1024];                       /* 0xff unknown, 0 device, 1 in flight, 2 host, 3 disk */
        float wmax[1024];
        memset(cls, 0xff, sizeof(cls));
        uint32_t cand[1024], n_cand = 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint32_t i = 0; i < n_used; i++) {
                const int32_t ei = selected[(size_t)t * n_used + i];
                if (ei < 0 || ei >= 1024) return 0;
                const uint32_t e = (uint32_t)ei;
                const float w = weights[(size_t)t * n_used + i];
                if (cls[e] == 0xff) {
                    if (k0_skip_all) {
                        cls[e] = 3;
                    } else {
                        const int d = p.dc.lookup(lkey | e, false);
                        if (d >= 0) cls[e] = p.dc.filling[(uint32_t)d] ? 1 : 0;
                        else cls[e] = p.hc.lookup(lkey | e, false) >= 0 ? 2 : 3;
                    }
                    wmax[e] = w;
                    if (cls[e] == 3) cand[n_cand++] = e;
                } else if (w > wmax[e]) wmax[e] = w;
            }
        }
        for (uint32_t i = 0; i < n_cand; i++) {   /* observation: disk-miss experts by weight */
            const float w = wmax[cand[i]];
            p.skip_obs_n++;
            p.skip_obs[w < 0.01f ? 0 : w < 0.02f ? 1 : w < 0.03f ? 2 : w < 0.04f ? 3 : w < 0.06f ? 4 : 5]++;
        }
        if (p.skip_mode == 1 && n_cand) {
            for (uint32_t i = 1; i < n_cand; i++) {   /* lightest first */
                const uint32_t v = cand[i]; uint32_t j = i;
                while (j > 0 && wmax[cand[j - 1u]] > wmax[v]) { cand[j] = cand[j - 1u]; j--; }
                cand[j] = v;
            }
            uint32_t kept[64];
            for (uint32_t t = 0; t < n_tok; t++) { kept[t] = n_used; lost[t] = 0.0f; }
            uint32_t n_skip = 0;
            for (uint32_t i = 0; i < n_cand && (p.skip_max == 0u || n_skip < p.skip_max); i++) {
                const uint32_t e = cand[i];
                if (!(wmax[e] < eff_wmin)) break;
                bool okk = true;
                for (uint32_t t = 0; t < n_tok && okk; t++)
                    for (uint32_t k = 0; k < n_used; k++)
                        if ((uint32_t)selected[(size_t)t * n_used + k] == e) { if (kept[t] <= eff_keep) okk = false; break; }
                if (!okk) continue;
                skip[e] = 1; n_skip++;
                for (uint32_t t = 0; t < n_tok; t++)
                    for (uint32_t k = 0; k < n_used; k++)
                        if ((uint32_t)selected[(size_t)t * n_used + k] == e) { kept[t]--; lost[t] += weights[(size_t)t * n_used + k]; break; }
            }
            p.skipped += n_skip;
            for (uint32_t t = 0; t < n_tok; t++) {
                p.skip_mass_e6 += (uint64_t)(lost[t] * 1e6f);
                if (!phantom_on && p.skip_renorm && lost[t] > 0.0f && lost[t] < 0.999f) wscale[t] = 1.0f / (1.0f - lost[t]);
            }
        }
    }"""
s = replace_once(s, old_skip, new_skip, "skip_block")

# 4. Zero-I/O short-circuit when n_union == 0 (k0 Phantom layers!)
s = replace_once(
    s,
    "    uint32_t n_union = 0;\n    off[0] = 0;\n    for (uint32_t e = 0; e < 1024u; e++) {\n        off[e + 1u] = off[e] + count[e];\n        fill[e] = off[e];\n        if (count[e]) ulist[n_union++] = e;\n    }",
    "    uint32_t n_union = 0;\n    off[0] = 0;\n    for (uint32_t e = 0; e < 1024u; e++) {\n        off[e + 1u] = off[e] + count[e];\n        fill[e] = off[e];\n        if (count[e]) ulist[n_union++] = e;\n    }\n"
    "    if (n_union == 0u && phantom_on && skip_on) {\n"
    "        p.phantom.k0_zero_io_calls++;\n"
    "        if (cudaMemsetAsync(out->ptr, 0, (size_t)n_tok * latent * sizeof(float), stream) != cudaSuccess)\n"
    "            return cuda_ok(cudaGetLastError(), \"K3 phantom zero out\");\n"
    "        k3_phantom_launch_add(p.phantom, (float *)out->ptr, (const float *)x->ptr,\n"
    "                              lost, n_tok, layer, beta, beta_linear, stream);\n"
    "        return cuda_ok(cudaGetLastError(), \"K3 phantom zero-io launch\");\n"
    "    }",
    "zero_io_short_circuit",
)

# 5. Depth-adaptive cache reallocation: don't prefetch or promote k0-zone layers in unified cache!
s = replace_once(
    s,
    "            const uint64_t k2 = ((uint64_t)nl << 20) | e2;\n            if (p.dc.lookup(k2, false) >= 0) continue;",
    "            if (p.phantom.ready && nl < 96u && !p.phantom.admit_cache[nl]) continue;\n"
    "            const uint64_t k2 = ((uint64_t)nl << 20) | e2;\n            if (p.dc.lookup(k2, false) >= 0) continue;",
    "skip_k0_prefetch",
)
s = replace_once(
    s,
    "            int d = p.dc.lookup(k, hot, uw);",
    "            int d = p.dc.lookup(k, hot && admit_layer, uw);",
    "depth_aware_lookup",
)
s = replace_once(
    s,
    "            d = p.dc.alloc(k, fill_hot, &evicted, false, uw);",
    "            d = p.dc.alloc(k, fill_hot && admit_layer, &evicted, false, uw);",
    "depth_aware_alloc",
)

# 6. Phantom surrogate accumulate right after inverse FWHT-128 on out->ptr!
s = replace_once(
    s,
    "    if (p.fk3q_mode) {\n"
    "        k3_fk3q_fwht128_kernel<<<n_tok * (latent / 128u), 128, 0, stream>>>((float *)out->ptr, (const float *)out->ptr, n_tok, latent);\n"
    "    }\n"
    '    return cuda_ok(cudaGetLastError(), "K3 raw MoE launch");',
    "    if (p.fk3q_mode) {\n"
    "        k3_fk3q_fwht128_kernel<<<n_tok * (latent / 128u), 128, 0, stream>>>((float *)out->ptr, (const float *)out->ptr, n_tok, latent);\n"
    "    }\n"
    "    if (phantom_on && skip_on) {\n"
    "        k3_phantom_launch_add(p.phantom, (float *)out->ptr, (const float *)x->ptr,\n"
    "                              lost, n_tok, layer, beta, beta_linear, stream);\n"
    "    }\n"
    '    return cuda_ok(cudaGetLastError(), "K3 raw MoE launch");',
    "phantom_tail_add",
)

p.write_text(s)
print("Successfully patched ds4_cuda.cu with PHANTOM-MoE (all 6 hooks verified)!")
