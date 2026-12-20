#!/bin/bash
# Which half of patch 095 pays past the budget: verify forwards of 1 to 4 rows at 3.8K, 8K and 30K with
# 094 alone, 095 (selection and attention a row at a time) and the attention alone (mlx-lm's several-row
# selection, each row's attention in place).   bash variants.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-verify-qsa
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh
export MLX_MAX_MB_PER_BUFFER=200 SGLANG_USE_MLX=1
quiet_begin
for d in 3800 8192 30000; do
    for arm in "094:gdn,hc" "095:gdn,hc,qsa" "attn:gdn,hc,qsa-attn"; do
        tag=${arm%%:*}; kern=${arm#*:}
        python scripts/bench/qwen4_verify_rows_split.py --depth $d --verify-kernels $kern --out $B/variant-$tag-$d.json 2>&1 \
            | grep -E '^rows [234]|Error|Trace' | sed "s/^/  $tag $d: /"
    done
done
quiet_end
echo "VARIANTS-DONE $(date +%H:%M)"
