#!/bin/bash
# Issue #26, second pass: the ladder's 192 blocks lose 4 % at 130K keys (deep.sh), so sweep fixed block
# counts between 192 and MLX's own (512 at 33K and 65K keys, 1,024 at 130K). MLX_SDPA_BLOCKS set before
# launch is a pin: the ladder stays off. Same recipe and prompts as deep.sh.   bash pins.sh [count ...]
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-14/flint-int4-deep
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
quiet_begin; trap quiet_end EXIT
[ $# -gt 0 ] || set -- 256 384 512 768
for blocks in "$@"; do
    tag="pin$blocks"
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    serve_arm flint "$OUT/logs/$tag-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache MLX_SDPA_BLOCKS=$blocks || { echo "BOOT FAILED"; continue; }
    grep -v server_args "$OUT/logs/$tag-serve.log" | grep -i "block ladder\|MLX_SDPA_BLOCKS" | sed 's/^\[[^]]*\] //' | sort -u
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 33600,66400,132850 \
        --max-tokens 256 --out "$OUT/$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$OUT/logs/$tag-serve.log")"
    serve_stop
done
echo "PINS-DONE $(date +%H:%M) $(quiet_state)"
