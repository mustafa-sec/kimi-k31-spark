#!/usr/bin/env bash
# Complete Publication Validation & Benchmark Suite for Full 92-Layer FK3Q-v2 (2.8T Kimi-K3.1-Pro)
# Runs strictly separated operating regimes:
#   1) 8-layer held-out real-activation SQNR/Cosine audit across full 92-layer depth
#   2) Independent PyTorch FP32 Oracle & Q8-spine logit KL + route parity on FK3Q-v2 (unpruned top-16)
#   3) Throughput & cache/NVMe telemetry across Chat, Coding, Math, and 8K Context (8,437 prompt tok):
#        - Regime A: 100% Unpruned (top-16) FK3Q-v2 + Q4K-mixed + Decay-LFU + Chained K3.1-DSpark
#        - Regime B: Cache-Aware Cold-Miss Gated (skip_w0.065_k8) FK3Q-v2 + Q4K-mixed + Decay-LFU + Chained K3.1-DSpark
#        - Plus quick width/conf tuning sweep on coding to identify optimal operating point (>= 5.0 tok/s target)
#   4) Full 13-problem paired downstream accuracy (Math, AIME, GPQA, Executable Coding) vs Unpruned Native MXFP4 reference
set -euo pipefail

LAB_DIR="${LAB_DIR:-${KIMI_DIR:-$HOME/kimi-k31-spark}}"
DS4_BIN="$LAB_DIR/ds4-kimi-spark/ds4"
WORK_DIR="$LAB_DIR/runs/k31"
SPINE_Q4K="$WORK_DIR/spines/kimi-k3.1-pro-q4k-mixed.gguf"
K3IX_Q4K="$WORK_DIR/spines/kimi-k3.1-pro-q4k-mixed.k3ix.bin"
FK3X_Q="$WORK_DIR/fk3q/kimi_fk3q.fk3x"
DRAFT_DIR="$LAB_DIR/models/kimi-k3.1-pro-dspark"
WL_DIR="$WORK_DIR/workloads"
TRACK_DIR="$LAB_DIR/tracks/track-b-kimi-k31-pro"
OUT_ROOT="$WORK_DIR/final_fk3q"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}"

mkdir -p "$OUT_ROOT" "$OUT_ROOT/oracle" "$OUT_ROOT/bench" "$OUT_ROOT/accuracy"

docker_py() {
    docker run --rm --gpus all --ipc=host \
        --entrypoint python3 \
        -v "$LAB_DIR:/work" \
        "$VLLM_IMAGE" "$@"
}

run_bench() {
    local tag="$1" prompt="$2" ctx="$3" ntok="$4"
    shift 4
    local odir="$OUT_ROOT/bench/$tag"
    mkdir -p "$odir"
    echo ">>> [$tag] prompt=$(basename "$prompt") ctx=$ctx n=$ntok extra=($*)"
    local t0 t1
    t0=$(date +%s.%N)
    env "$@" \
        DS4_K3_EXPERT_FK3X="$FK3X_Q" \
        DS4_K3_UNIFIED_CACHE=1 \
        DS4_K3_CACHE_POLICY=decay \
        DS4_K3_CACHE_DECAY=0.95 \
        DS4_K3_DSA="$K3IX_Q4K" \
        DS4_K3_CACHE_CAP="$ctx" \
        DS4_K3_DRAFT=native \
        DS4_K3_DRAFT_CKPT="$DRAFT_DIR" \
        DS4_K3_VERIFY_ADMIT_EXACT=1 \
        DS4_K3_TRACE_TIMING=1 \
        "$DS4_BIN" -m "$SPINE_Q4K" --cuda --ssd-streaming --prompt-file "$prompt" -c "$ctx" -n "$ntok" --temp 0 --nothink \
        > "$odir/stdout.txt" 2> "$odir/stderr.txt"
    t1=$(date +%s.%N)
    python3 - "$tag" "$t0" "$t1" "$odir/stderr.txt" << 'PY'
import sys
tag, t0, t1, err_p = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
err = open(err_p, errors="replace").read()
keys = ("FK3Q-v2", "grown to", "prefill", "K3 draft:", "decode split:", "traffic per token:", "skip totals:")
print(f"    [{tag}] total_wall={t1-t0:.2f}s", flush=True)
for l in err.splitlines():
    if any(k in l for k in keys):
        print(f"      {l}", flush=True)
PY
}

stage="${1:-all}"

stage_audit() {
    echo "=== [Stage 1] 8-Layer Depth-Spanning Real-Activation SQNR/Cosine Audit ==="
    docker_py /work/tracks/track-b-kimi-k31-pro/gsq/eval_fk3q_real.py \
        --model-dir /work/models/kimi-k3.1-pro \
        --latent-dir /work/runs/k31/calib_latents \
        --fk3q-dir /work/runs/k31/fk3q \
        --layers 1,2,12,23,45,68,80,92 \
        --experts-per-layer 32 \
        --holdout-mod 10 \
        --json-out /work/runs/k31/final_fk3q/audit_8layer_real.json
}

stage_oracle() {
    echo "=== [Stage 2] FK3Q-v2 (100% Unpruned) Oracle & Q8-Spine Logit Parity ==="
    local tok_csv
    tok_csv=$(cat "$WORK_DIR/oracle_parity/tokens.csv")
    mkdir -p "$OUT_ROOT/oracle/fk3q_logits"
    DS4_K3_EXPERT_FK3X="$FK3X_Q" \
    DS4_K3_UNIFIED_CACHE=1 \
    DS4_K3_EXPERT_SKIP=0 \
    DS4_K3_DSA="$K3IX_Q4K" \
    DS4_K3_PROMPT_IDS="$tok_csv" \
    DS4_K3_TRACE_ROUTES=1 \
    DS4_K3_DUMP_LOGITS_DIR="$OUT_ROOT/oracle/fk3q_logits" \
    "$DS4_BIN" -m "$SPINE_Q4K" --cuda --ssd-streaming -p "." -c 2048 -n 1 --temp 0 --nothink \
        > "$OUT_ROOT/oracle/fk3q_routes.log" 2> "$OUT_ROOT/oracle/fk3q_stderr.log"

    echo "--- FK3Q-v2 + Q4K-mixed vs Independent PyTorch FP32 Oracle ---"
    docker_py /work/tracks/track-b-kimi-k31-pro/verify_oracle_parity.py \
        --oracle-pt /work/runs/k31/oracle_parity/oracle_channel.pt \
        --logits-dir /work/runs/k31/final_fk3q/oracle/fk3q_logits \
        --routes-log /work/runs/k31/final_fk3q/oracle/fk3q_routes.log \
        --gate-kl-mean 0.1 --gate-kl-p99 0.25 --gate-route-pct 80.0 \
        --json-out /work/runs/k31/final_fk3q/oracle/fk3q_vs_oracle.json || true

    echo "--- FK3Q-v2 + Q4K-mixed vs Native MXFP4 + Q4K-mixed ---"
    docker_py /work/tracks/track-b-kimi-k31-pro/verify_oracle_parity.py \
        --ref-logits-dir /work/runs/k31/oracle_parity/ds4_q4k_logits \
        --test-logits-dir /work/runs/k31/final_fk3q/oracle/fk3q_logits \
        --ref-routes-log /work/runs/k31/oracle_parity/ds4_q4k_routes.log \
        --test-routes-log /work/runs/k31/final_fk3q/oracle/fk3q_routes.log \
        --gate-kl-mean 0.1 --gate-kl-p99 0.25 \
        --json-out /work/runs/k31/final_fk3q/oracle/fk3q_vs_mxfp4_q4k.json || true
}

stage_bench() {
    echo "=== [Stage 3A] Regime 1: 100% Unpruned (top-16) FK3Q-v2 Throughput Suite ==="
    for wl in chat coding math; do
        run_bench "unpruned_${wl}" "$WL_DIR/bench_${wl}.txt" 2048 160 \
            "DS4_K3_EXPERT_SKIP=0" "DS4_K3_DRAFT_WIDTH=15" "DS4_K3_DRAFT_CONF=0.75"
    done
    run_bench "unpruned_ctx8k" "$WL_DIR/bench_ctx8k.txt" 9216 160 \
        "DS4_K3_EXPERT_SKIP=0" "DS4_K3_DRAFT_WIDTH=15" "DS4_K3_DRAFT_CONF=0.75"

    echo "=== [Stage 3B] Regime 2: Cold-Miss Gated (skip_w0.065_k8) DSpark Tuning Sweep on Coding ==="
    for cfg in "15:0.75" "22:0.65" "22:0.55" "29:0.50"; do
        w="${cfg%%:*}"
        c="${cfg##*:}"
        run_bench "sweep_coding_w${w}_c${c}" "$WL_DIR/bench_coding.txt" 2048 192 \
            "DS4_K3_EXPERT_SKIP=1" "DS4_K3_SKIP_WMIN=0.065" "DS4_K3_SKIP_KEEP_MIN=8" "DS4_K3_SKIP_RENORM=1" \
            "DS4_K3_DRAFT_WIDTH=$w" "DS4_K3_DRAFT_CONF=$c"
    done

    echo "=== [Stage 3C] Regime 2: Cold-Miss Gated (skip_w0.065_k8) Full Workload Suite (Chat, Coding, Math, 8K Ctx) ==="
    local best_w="${BEST_W:-22}" best_c="${BEST_C:-0.65}"
    for wl in chat coding math; do
        run_bench "skip_${wl}" "$WL_DIR/bench_${wl}.txt" 2048 192 \
            "DS4_K3_EXPERT_SKIP=1" "DS4_K3_SKIP_WMIN=0.065" "DS4_K3_SKIP_KEEP_MIN=8" "DS4_K3_SKIP_RENORM=1" \
            "DS4_K3_DRAFT_WIDTH=$best_w" "DS4_K3_DRAFT_CONF=$best_c"
    done
    run_bench "skip_ctx8k" "$WL_DIR/bench_ctx8k.txt" 9216 192 \
        "DS4_K3_EXPERT_SKIP=1" "DS4_K3_SKIP_WMIN=0.065" "DS4_K3_SKIP_KEEP_MIN=8" "DS4_K3_SKIP_RENORM=1" \
        "DS4_K3_DRAFT_WIDTH=$best_w" "DS4_K3_DRAFT_CONF=$best_c"
}

stage_accuracy() {
    echo "=== [Stage 4] Paired Downstream Accuracy (13 Items: Math, AIME, GPQA, Coding) ==="
    local best_w="${BEST_W:-22}" best_c="${BEST_C:-0.65}"
    echo "--- [4A] FK3Q-v2 Unpruned (top-16) ---"
    python3 "$TRACK_DIR/eval_accuracy.py" \
        --model "$SPINE_Q4K" \
        --label fk3q_v2_unpruned_top16 \
        --ctx 2048 --max-tokens 256 \
        --out "$OUT_ROOT/accuracy/fk3q_v2_unpruned.json" \
        --env "DS4_K3_EXPERT_FK3X=$FK3X_Q" \
        --env DS4_K3_UNIFIED_CACHE=1 \
        --env DS4_K3_CACHE_POLICY=decay --env DS4_K3_CACHE_DECAY=0.95 \
        --env "DS4_K3_DSA=$K3IX_Q4K" --env DS4_K3_CACHE_CAP=2048 \
        --env DS4_K3_DRAFT=native --env "DS4_K3_DRAFT_CKPT=$DRAFT_DIR" \
        --env DS4_K3_DRAFT_WIDTH=15 --env DS4_K3_DRAFT_CONF=0.75 --env DS4_K3_VERIFY_ADMIT_EXACT=1 \
        --env DS4_K3_EXPERT_SKIP=0

    echo "--- [4B] FK3Q-v2 + Cold-Miss Gated (skip_w0.065_k8) ---"
    python3 "$TRACK_DIR/eval_accuracy.py" \
        --model "$SPINE_Q4K" \
        --label fk3q_v2_skip_w0065_k8 \
        --ctx 2048 --max-tokens 256 \
        --out "$OUT_ROOT/accuracy/fk3q_v2_skip.json" \
        --env "DS4_K3_EXPERT_FK3X=$FK3X_Q" \
        --env DS4_K3_UNIFIED_CACHE=1 \
        --env DS4_K3_CACHE_POLICY=decay --env DS4_K3_CACHE_DECAY=0.95 \
        --env "DS4_K3_DSA=$K3IX_Q4K" --env DS4_K3_CACHE_CAP=2048 \
        --env DS4_K3_DRAFT=native --env "DS4_K3_DRAFT_CKPT=$DRAFT_DIR" \
        --env "DS4_K3_DRAFT_WIDTH=$best_w" --env "DS4_K3_DRAFT_CONF=$best_c" --env DS4_K3_VERIFY_ADMIT_EXACT=1 \
        --env DS4_K3_EXPERT_SKIP=1 --env DS4_K3_SKIP_WMIN=0.065 --env DS4_K3_SKIP_KEEP_MIN=8 --env DS4_K3_SKIP_RENORM=1

    echo "--- [4C] Paired Comparisons vs Native MXFP4 Unpruned Reference ---"
    python3 "$TRACK_DIR/eval_accuracy.py" \
        --compare "$WORK_DIR/accuracy/q4k_mxfp4_unpruned_ref.json" \
                  "$OUT_ROOT/accuracy/fk3q_v2_unpruned.json" \
        --noninf-pp 2.0 | tee "$OUT_ROOT/accuracy/compare_fk3q_unpruned_vs_mxfp4.json"
    python3 "$TRACK_DIR/eval_accuracy.py" \
        --compare "$WORK_DIR/accuracy/q4k_mxfp4_unpruned_ref.json" \
                  "$OUT_ROOT/accuracy/fk3q_v2_skip.json" \
        --noninf-pp 2.0 | tee "$OUT_ROOT/accuracy/compare_fk3q_skip_vs_mxfp4.json"
}

case "$stage" in
    audit)    stage_audit ;;
    oracle)   stage_oracle ;;
    bench)    stage_bench ;;
    accuracy) stage_accuracy ;;
    all)      stage_audit; stage_oracle; stage_bench; stage_accuracy ;;
    *)        echo "Usage: $0 {audit|oracle|bench|accuracy|all}"; exit 1 ;;
esac
