#!/bin/bash
# The six-prompt mix on the qwen4 preset with patch 088 and no draft (DSPARK_DRAFT=), then production back.
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-17/qwen4-hc-kernels; LOGS=$OUT/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
serve_arm qwen4 "$LOGS/mix-plain-serve.log" DSPARK_DRAFT= > /dev/null || { echo "BOOT FAILED"; exit 1; }
quiet_begin
python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-plain-088 --out "$OUT/mix-plain-088.json" > "$LOGS/mix-plain-088.log" 2>&1
echo "== mix plain rc=$?"; tail -4 "$LOGS/mix-plain-088.log"
quiet_end
serve_arm qwen4 "$LOGS/production-serve.log" > /dev/null && echo "PRODUCTION-UP=yes $(date +%H:%M)" || echo "PRODUCTION-UP=no"
