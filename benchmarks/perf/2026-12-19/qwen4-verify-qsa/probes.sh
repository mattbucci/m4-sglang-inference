#!/bin/bash
# Patch 095 (verify rows' sparse-attention selection through patch 091's kernels, a row at a time) against 094
# alone: verify forwards of 1 to 4 rows at 8K and 30K (host or GPU paced), then the server's drafting cycles
# (lazy drafts, the preset's submission in parts) at 8K and 30K. Raw MLX.   bash probes.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-verify-qsa
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh
export MLX_MAX_MB_PER_BUFFER=200 SGLANG_USE_MLX=1
quiet_begin
for arm in "094:gdn,hc" "095:gdn,hc,qsa"; do
    tag=${arm%%:*}; kern=${arm#*:}
    for d in 8192 30000; do
        python scripts/bench/qwen4_verify_rows_split.py --depth $d --verify-kernels $kern --out $B/split-$tag-$d.json 2>&1 \
            | grep -E '^rows|Error|Trace' | sed "s/^/  $tag $d: /"
    done
done
for arm in "094:gdn,hc" "095:gdn,hc,qsa" "094b:gdn,hc" "095b:gdn,hc,qsa"; do
    tag=${arm%%:*}; kern=${arm#*:}
    python scripts/bench/qwen4_draft_cost_probe.py --depths 8192,30000 --lazy --cycles 32 --verify-kernels $kern \
        --out $B/cycles-$tag.json 2>&1 | grep -E '^k[0-9]-lazy|^==|Error|Trace' | sed "s/^/  $tag /"
done
quiet_end
echo "PROBES-DONE $(date +%H:%M)"
