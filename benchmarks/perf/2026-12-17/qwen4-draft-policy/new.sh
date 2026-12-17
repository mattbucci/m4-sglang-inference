#!/bin/bash
# The refitted policy (QWEN4_STEP_MS, QWEN4_RUN_RATES) on the qwen4 preset: the six-prompt mix, then the
# omp-turn replay (replay.sh); leaves production serving.   bash new.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-17/qwen4-draft-policy; LOGS=$OUT/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
echo "=== refit $(date +%H:%M)"
serve_arm qwen4 "$LOGS/refit-serve.log" > /dev/null || { echo "BOOT FAILED"; exit 1; }
quiet_begin
echo "  $(quiet_state)"
python scripts/bench/draft_mix_decode.py --port 23334 --tag refit --out "$OUT/refit.json" > "$LOGS/refit.log" 2>&1
echo "  rc=$? $(tr '\n' ' ' < "$LOGS/refit.log" | cut -c1-200)"
quiet_end
bash "$OUT/replay.sh" new "$LOGS/refit-serve.log"
echo "  tracebacks: $(grep -v server_args "$LOGS/refit-serve.log" | grep -c Traceback)"
echo "NEW-DONE $(date +%H:%M)"
