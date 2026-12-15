#!/bin/bash
# Issue #26, fourth pass: at 130K a block count pinned before launch read above the same count set by the
# ladder (768 blocks: 38.1 pinned in pins.sh, 36.8 from the ladder in validate.sh). Four boots in ABBA
# order, 130K only: MLX_SDPA_BLOCKS=768 against the ladder (which sets 768 at this depth).
#   bash pinladder.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-14/flint-int4-deep
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
quiet_begin; trap quiet_end EXIT
n=0
for arm in pin768 ladder ladder pin768; do
    n=$((n + 1)); tag="pinladder$n-$arm"
    case "$arm" in
        pin768) envs="MLX_SDPA_BLOCKS=768" ;;
        ladder) envs="SGLANG_MLX_SDPA_BLOCK_LADDER=1" ;;
    esac
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    # shellcheck disable=SC2086
    serve_arm flint "$OUT/logs/$tag-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache $envs > /dev/null || { echo "BOOT FAILED"; continue; }
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 132850 \
        --max-tokens 256 --out "$OUT/$tag.json" 2>&1 | grep --line-buffered "cold"
    echo "  $(grep -v server_args "$OUT/logs/$tag-serve.log" | grep 'SDPA block ladder\|MLX_SDPA_BLOCKS' | sed 's/^\[[^]]*\] //' | sort -u | tr '\n' ';' | cut -c1-160)"
    serve_stop
done
echo "PINLADDER-DONE $(date +%H:%M) $(quiet_state)"
