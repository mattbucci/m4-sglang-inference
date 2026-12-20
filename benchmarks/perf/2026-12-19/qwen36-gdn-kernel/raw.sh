#!/bin/bash
# Patch 096 on qwen36 in raw MLX: one GatedDeltaNet mixer's GPU time (qwen36_parts.py) and the pipelined step
# with host slack (mlx_host_delay_probe.py) at 512 / 8K / 32K, 031's path against the kernel, ABBA.   bash raw.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen36-gdn-kernel
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/quiet_gpu.sh
export SGLANG_USE_MLX=1
quiet_begin
P=benchmarks/perf/2026-12-19/moe-host-delay/qwen36_parts.py
python $P --out $B/parts-031.json 2>&1 | tail -1 | sed 's/^/  031 parts: /'
python $P --gdn-kernel --out $B/parts-096.json 2>&1 | tail -1 | sed 's/^/  096 parts: /'
for arm in "031a:moe_router,gdn_front,decode_linears" "096a:moe_router,gdn_front,decode_linears,qwen3_5_gdn" \
           "096b:moe_router,gdn_front,decode_linears,qwen3_5_gdn" "031b:moe_router,gdn_front,decode_linears"; do
    tag=${arm%%:*}; f=${arm#*:}
    python scripts/bench/mlx_host_delay_probe.py --model mlx-community/Qwen3.6-35B-A3B-4bit --fuse $f \
        --depths 512,8192,32768 --delays 0,2 --steps 96 --out $B/step-$tag.json 2>&1 | grep -E '^depth|Error|Trace' | sed "s/^/  $tag /"
done
quiet_end
echo "RAW-DONE $(date +%H:%M)"
