#!/bin/bash
# The six-prompt mix on the qwen4 preset with patches 088 and 089 and no draft (DSPARK_DRAFT=), then production back.
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-17/qwen4-gdn-kernel; LOGS=$OUT/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
serve_arm qwen4 "$LOGS/mix-plain-serve.log" DSPARK_DRAFT= > /dev/null || { echo "BOOT FAILED"; exit 1; }
quiet_begin
python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-plain-089 --out "$OUT/mix-plain-089.json" > "$LOGS/mix-plain-089.log" 2>&1
echo "== mix plain rc=$?"; tail -4 "$LOGS/mix-plain-089.log"
quiet_end
serve_arm qwen4 "$LOGS/production-serve.log" > /dev/null && echo "PRODUCTION-UP=yes $(date +%H:%M)" || echo "PRODUCTION-UP=no"
