#!/bin/bash
# The refitted step costs (row 1, the undrafted step, from 13.7 / 15.1 ms to the chained plain step's 11.9 / 12.7 at
# 1K / 8K; rows 2 to 4 as shipped, which the fixed arms reproduce) against the shipped table, both with
# SGLANG_MLX_LOOKUP_CHAIN=1, arms shipped, refit, refit, shipped: the six-prompt mix, then one omp turn per
# archived session with thinking off and on (replay.sh). Production stays down.   bash refit.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-draft-refit; LOGS=$B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
REFIT='{"1024": {"1": 11.9, "2": 19.0, "3": 22.6, "4": 26.3}, "8192": {"1": 12.7, "2": 20.4, "3": 24.0, "4": 27.7}}'
for arm in shipped1 refit1 refit2 shipped2; do
    case $arm in refit*) extra="SGLANG_MLX_QWEN4_STEP_MS=$REFIT";; *) extra="SGLANG_MLX_QWEN4_STEP_MS=";; esac
    echo "=== $arm $(date +%H:%M)"
    serve_arm qwen4 "$LOGS/$arm-serve.log" SGLANG_MLX_LOOKUP_CHAIN=1 "$extra" > /dev/null || { echo "  $arm: BOOT FAILED"; continue; }
    quiet_begin
    python scripts/bench/draft_mix_decode.py --port 23334 --tag $arm --out "$B/$arm.json" > "$LOGS/$arm.log" 2>&1
    echo "  mix rc=$? $(tr '\n' ' ' < "$LOGS/$arm.log" | cut -c1-200)"
    quiet_end
    bash "$B/replay.sh" $arm "$LOGS/$arm-serve.log"
    echo "  tracebacks: $(grep -v server_args "$LOGS/$arm-serve.log" | grep -c Traceback)"
done
serve_stop
echo "REFIT-DONE $(date +%H:%M)"
