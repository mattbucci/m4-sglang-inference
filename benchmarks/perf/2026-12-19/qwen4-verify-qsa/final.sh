#!/bin/bash
# Patch 095 as it ships (verify rows past the budget select and attend a row at a time through the decode
# kernels) against 094: verify forwards of 1 to 4 rows and the server's drafting cycles at 8K and 30K.
#   bash final.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-verify-qsa
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh
export MLX_MAX_MB_PER_BUFFER=200 SGLANG_USE_MLX=1
quiet_begin
for d in 8192 30000; do
    python scripts/bench/qwen4_verify_rows_split.py --depth $d --verify-kernels gdn,hc,qsa --out $B/split-095-$d.json 2>&1 \
        | grep -E '^rows|Error|Trace' | sed "s/^/  095 $d: /"
done
for tag in 095 095b; do
    python scripts/bench/qwen4_draft_cost_probe.py --depths 8192,30000 --lazy --cycles 32 --verify-kernels gdn,hc,qsa \
        --out $B/cycles-$tag.json 2>&1 | grep -E '^k[0-9]-lazy|^==|Error|Trace' | sed "s/^/  $tag /"
done
quiet_end
echo "FINAL-DONE $(date +%H:%M)"
