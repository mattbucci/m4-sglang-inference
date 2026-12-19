#!/bin/bash
# The six-prompt mix on the qwen4 preset with patches 088 to 091 and no draft (DSPARK_DRAFT=), then production back.
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-19/qwen4-qsa-decode; LOGS=$OUT/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
serve_arm qwen4 "$LOGS/mix-plain-serve.log" DSPARK_DRAFT= SGLANG_MLX_QWEN4_QSA_KERNELS=1 > /dev/null || { echo "BOOT FAILED"; exit 1; }
quiet_begin
python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-plain-091 --out "$OUT/mix-plain-091.json" > "$LOGS/mix-plain-091.log" 2>&1
echo "== mix plain rc=$?"; tail -4 "$LOGS/mix-plain-091.log"
quiet_end
