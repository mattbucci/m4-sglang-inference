#!/bin/bash
# Issue #26: served decode of RecursiveSI/flint-int4 at 1K / 32K / 64K / 128K with change 098's expert kernels
# (SGLANG_MLX_FLINT_EXPERT_KERNELS) off and on, four boots in ABBA order. The recipe of the published
# comparison (docs/flint.md): one slot, radix cache off, CTX=131136 MEM_FRAC=0.5, one cold request per depth,
# 256 sampled tokens, the display asleep. Targets are sized for 1K / 32.8K / 65K / 130K prompt tokens.
#   bash deep.sh      (OOM guard running)
set -u
cd "$(dirname "$0")/../../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-20/flint-expert-kernels/deep
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
quiet_begin; trap quiet_end EXIT
n=0
for ladder in 0 1 1 0; do
    n=$((n + 1)); tag="boot$n-kernels$ladder"
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    serve_arm flint "$OUT/logs/$tag-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache SGLANG_MLX_FLINT_EXPERT_KERNELS=$ladder || { echo "BOOT FAILED"; continue; }
    grep -v server_args "$OUT/logs/$tag-serve.log" | grep -i "expert kernels enabled\|fused Flint\|submission in parts" | sed 's/^\[[^]]*\] //' | sort -u
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 1035,33600,66400,132850 \
        --max-tokens 256 --out "$OUT/$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$OUT/logs/$tag-serve.log")  wired: $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')"
    serve_stop
done
echo "DEEP-DONE $(date +%H:%M) $(quiet_state)"
