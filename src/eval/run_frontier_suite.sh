#!/usr/bin/env bash
# Automated Multi-Config Frontier Paired Evaluation Runner
# Manages ds4 --k3-serve lifecycle cleanly across:
#   1) fk3q_skip      (FK3Q-v2 2.58 bpw + skip_w0.065_k8)
#   2) mxfp4_unpruned (Native 1.5 TB MXFP4 100% unpruned top-16 ground truth)
#   3) fk3q_unpruned  (FK3Q-v2 2.58 bpw 100% unpruned top-16)
#
# Usage:
#   bash run_frontier_suite.sh [fk3q_skip|mxfp4_unpruned|fk3q_unpruned|all] [PER_FAM=10] [N_AIME=10]
set -euo pipefail

MODE="${1:-all}"
PER_FAM="${2:-10}"
N_AIME="${3:-10}"

ROOT="${KIMI_DIR:-$HOME/kimi-k31-spark}"
DS4="$ROOT/ds4-kimi-spark/ds4"
SPINE="$ROOT/runs/k31/spines/kimi-k3.1-pro-q4k-mixed.gguf"
DSA="$ROOT/runs/k31/spines/kimi-k3.1-pro-q4k-mixed.k3ix.bin"
DSPARK="$ROOT/models/kimi-k3.1-pro-dspark"
FK3X_FK3Q="$ROOT/runs/k31/fk3q/kimi_fk3q.fk3x"
FK3X_NATIVE="$ROOT/runs/k31/kimi_native.fk3x"
EVAL_PY="$ROOT/tracks/track-b-kimi-k31-pro/eval_frontier.py"
DATASET="$ROOT/runs/k31/frontier/frontier80.jsonl"
OUTDIR="$ROOT/runs/k31/frontier"
mkdir -p "$OUTDIR"

wait_for_server() {
  local port=8080
  echo "[$(date +%H:%M:%S)] Waiting for ds4 --k3-serve on 127.0.0.1:${port}..."
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[$(date +%H:%M:%S)] Server is READY! (after ${i}s)"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Server did not become ready within 360s!" >&2
  return 1
}

stop_server() {
  pkill -x ds4 2>/dev/null || true
  for _ in $(seq 1 20); do
    pgrep -x ds4 >/dev/null 2>&1 || break
    sleep 1
  done
  tmux kill-session -t kimi-serve 2>/dev/null || true
}

start_server() {
  local cfg="$1"
  local logf="$OUTDIR/serve_${cfg}.log"
  local outf="$OUTDIR/serve_${cfg}.out"

  stop_server
  echo "[$(date +%H:%M:%S)] Starting clean ds4 --k3-serve for config: ${cfg}..."

  local env_common="DS4_K3_UNIFIED_CACHE=1 DS4_K3_CACHE_POLICY=decay DS4_K3_CACHE_DECAY=0.95 DS4_K3_CACHE_RAM_RESERVE_MB=12288 DS4_K3_DSA=${DSA} DS4_K3_CACHE_CAP=4096 DS4_K3_DRAFT=native DS4_K3_DRAFT_CKPT=${DSPARK} DS4_K3_DRAFT_WIDTH=15 DS4_K3_DRAFT_CONF=0.75 DS4_K3_DRAFT_CONF_MIN0=0.45 DS4_K3_VERIFY_ADMIT_EXACT=1 DS4_K3_VERIFY_PF_SCALE=2 DS4_K3_EXPERT_THREADS=8 DS4_K3_EXPERT_SLOTS=24 DS4_K3_TRACE_TIMING=1"
  local env_cfg=""

  case "$cfg" in
    fk3q_skip)
      env_cfg="DS4_K3_EXPERT_FK3X=${FK3X_FK3Q} DS4_K3_SPLIT_READ=4 DS4_K3_EXPERT_SKIP=1 DS4_K3_SKIP_WMIN=0.065 DS4_K3_SKIP_KEEP_MIN=8 DS4_K3_SKIP_RENORM=1"
      ;;
    fk3q_unpruned)
      env_cfg="DS4_K3_EXPERT_FK3X=${FK3X_FK3Q} DS4_K3_SPLIT_READ=4 DS4_K3_EXPERT_SKIP=0"
      ;;
    mxfp4_unpruned)
      env_cfg="DS4_K3_EXPERT_FK3X=${FK3X_NATIVE} DS4_K3_SPLIT_READ=1 DS4_K3_EXPERT_SKIP=0"
      ;;
    *)
      echo "Unknown config: $cfg" >&2
      exit 1
      ;;
  esac

  tmux new-session -d -s kimi-serve \
    "bash -lc '${env_common} ${env_cfg} ${DS4} -m ${SPINE} --cuda --ssd-streaming --k3-serve 127.0.0.1:8080 -c 4096 -n 512 --temp 0 --nothink >${outf} 2>${logf}'"
  wait_for_server
}

run_one_config() {
  local cfg="$1"
  start_server "$cfg"

  echo "================================================================"
  echo "[$(date +%H:%M:%S)] PASS ${cfg} — Core Nothink (${PER_FAM} each: GPQA-D, HumanEval Hard, MATH-500 L5)"
  echo "================================================================"
  python3 "$EVAL_PY" eval \
    --dataset "$DATASET" \
    --families gpqa_diamond,humaneval_hard,math500_l5 \
    --per-family-limit "$PER_FAM" \
    --max-tokens 1024 \
    --timeout 2400 \
    --resume \
    --label "${cfg}_core" \
    --out "$OUTDIR/${cfg}_core.json"

  if (( N_AIME > 0 )); then
    echo "================================================================"
    echo "[$(date +%H:%M:%S)] PASS ${cfg} — AIME-2024 Chain-of-Thought (--thinking --reasoning-effort low, N=${N_AIME})"
    echo "================================================================"
    python3 "$EVAL_PY" eval \
      --dataset "$DATASET" \
      --families aime24 \
      --limit "$N_AIME" \
      --thinking --reasoning-effort low --max-tokens-think 2048 \
      --timeout 3600 \
      --resume \
      --label "${cfg}_aime_think" \
      --out "$OUTDIR/${cfg}_aime_think.json"
  fi
}

case "$MODE" in
  fk3q_skip|mxfp4_unpruned|fk3q_unpruned)
    run_one_config "$MODE"
    ;;
  all)
    run_one_config fk3q_skip
    run_one_config mxfp4_unpruned
    run_one_config fk3q_unpruned
    echo "=== PAIRED COMPARISONS ==="
    python3 "$EVAL_PY" compare "$OUTDIR/mxfp4_unpruned_core.json" "$OUTDIR/fk3q_unpruned_core.json"
    python3 "$EVAL_PY" compare "$OUTDIR/mxfp4_unpruned_core.json" "$OUTDIR/fk3q_skip_core.json"
    if (( N_AIME > 0 )); then
      python3 "$EVAL_PY" compare "$OUTDIR/mxfp4_unpruned_aime_think.json" "$OUTDIR/fk3q_unpruned_aime_think.json"
      python3 "$EVAL_PY" compare "$OUTDIR/mxfp4_unpruned_aime_think.json" "$OUTDIR/fk3q_skip_aime_think.json"
    fi
    ;;
  *)
    echo "Usage: $0 [fk3q_skip|mxfp4_unpruned|fk3q_unpruned|all] [PER_FAM] [N_AIME]" >&2
    exit 1
    ;;
esac

echo "[$(date +%H:%M:%S)] KIMI_FRONTIER_DONE mode=${MODE}"
