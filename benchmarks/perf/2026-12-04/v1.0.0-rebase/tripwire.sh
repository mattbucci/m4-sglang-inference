#!/bin/bash
# SGLang v1.0.0 against the v0.5.23 baselines: each preset served with the tripwire recipe
# (bench_regression.sh's arm settings) and compared live -- 10 % decode drop at any depth fails;
# baselines.json is not rewritten.   bash tripwire.sh <arm.sh> [preset ...]
set -u
source "$1"; shift
export PORT="${PORT:-23340}"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/v1.0.0-rebase; LOGS=$OUT/logs; mkdir -p "$LOGS"
PRESETS=("$@"); [ ${#PRESETS[@]} -gt 0 ] || PRESETS=(qwen36 qwen4 gemma4 inkling2 nemotron-30b flint gemma4-31b qwen36-27b)
for preset in "${PRESETS[@]}"; do
    serve_arm "$preset" "$LOGS/trip-$preset-serve.log" CTX=36000 MEM_FRAC=0.45 SGLANG_MLX_CACHE_LIMIT_GB=2 \
        SGLANG_MLX_NATIVE_PREFIX_CACHE=0 EXTRA_ARGS=--disable-radix-cache \
        || { echo "$preset: BOOT FAILED" | tee -a "$OUT/tripwire.txt"; continue; }
    bash scripts/bench/bench_regression.sh "$preset" > "$LOGS/trip-$preset.log" 2>&1
    rc=$?
    { echo "=== $preset rc=$rc"; grep -E "^ +[0-9]+ +[0-9.]+ +[0-9.]+ +[0-9.]+|REGRESSION|PASS|WARN|NOT-COMPARED" "$LOGS/trip-$preset.log"; } \
        | tee -a "$OUT/tripwire.txt"
    serve_stop
done
echo TRIP-DONE
