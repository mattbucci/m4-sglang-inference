#!/bin/bash
# Qwen4's MTP head as a draft (patch 081): the qwen4 preset served plain and with 1, 2 and 3
# drafts per step, draft_mix_decode.py (three prose and three code prompts, 200 tokens, greedy and
# sampled), then depth (1K, 27.5K) and the gates on the arm that wins.   bash arms.sh <arm.sh> [arm ...]
set -u
source "$1"; shift
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-mtp; LOGS=$OUT/logs; mkdir -p "$LOGS"
HEAD=$HOME/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(plain k1 k2 k3)
for arm in "${ARMS[@]}"; do
    case $arm in
        plain) envs=(DSPARK_DRAFT=) ;;
        k*) envs=(DSPARK_DRAFT="$HEAD" SGLANG_MLX_DSPARK_DRAFTS="${arm#k}") ;;
        adaptive*) envs=(DSPARK_DRAFT="$HEAD" SGLANG_MLX_DSPARK_DRAFTS="${arm#adaptive}" SGLANG_MLX_DSPARK_ADAPTIVE=1) ;;
    esac
    serve_arm qwen4 "$LOGS/$arm-serve.log" "${envs[@]}" || { echo "$arm: BOOT FAILED"; continue; }
    grep -h "Qwen4 MTP head enabled" "$LOGS/$arm-serve.log" | tail -1 | cut -c1-160
    python scripts/bench/draft_mix_decode.py --port $PORT --tag "$arm" --out "$OUT/mix-$arm.json" \
        > "$LOGS/mix-$arm.log" 2>&1
    echo "== $arm rc=$?"; tail -6 "$LOGS/mix-$arm.log"
    echo "  tracebacks: $(grep -c Traceback "$LOGS/$arm-serve.log")"
done
serve_stop
echo ARMS-DONE
