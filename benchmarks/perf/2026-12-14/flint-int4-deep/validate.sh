#!/bin/bash
# Issue #26, third pass: the ladder's narrow rule after pins.sh (about 170 keys a block: 384 blocks at 65K
# keys, 768 at 130K) against MLX's own count, four boots in ABBA order at 65K and 130K. Same recipe and
# prompts as deep.sh.   bash validate.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-14/flint-int4-deep
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
quiet_begin; trap quiet_end EXIT
n=0
for ladder in 1 0 0 1; do
    n=$((n + 1)); tag="validate$n-ladder$ladder"
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    serve_arm flint "$OUT/logs/$tag-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache SGLANG_MLX_SDPA_BLOCK_LADDER=$ladder || { echo "BOOT FAILED"; continue; }
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 66400,132850 \
        --max-tokens 256 --out "$OUT/$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  ladder: $(grep -v server_args "$OUT/logs/$tag-serve.log" | grep 'SDPA block ladder' | sed 's/^.*ladder: //' | tr '\n' ';')"
    echo "  tracebacks: $(grep -c Traceback "$OUT/logs/$tag-serve.log")"
    serve_stop
done
echo "VALIDATE-DONE $(date +%H:%M) $(quiet_state)"
