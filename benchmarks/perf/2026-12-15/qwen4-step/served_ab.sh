#!/bin/bash
# Issue #25: the qwen4 preset served with and without the step folds (patch 086: SGLANG_MLX_FUSE_QWEN4_STEP,
# the fused MoE router and grouped decode linears on Qwen4's classes) and larger MLX command buffers
# (MLX_MAX_OPS_PER_BUFFER=100 MLX_MAX_MB_PER_BUFFER=400), with the MTP draft (the preset) and without it.
# One cold greedy request of 256 tokens per depth, native prefix cache off, the display asleep.
#   bash served_ab.sh [arm ...]      arms: base fold fold-knobs plain plain-fold-knobs (default: an ABBA of each pair)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-15/qwen4-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
quiet_begin; trap quiet_end EXIT
FOLD="SGLANG_MLX_FUSE_QWEN4_STEP=1 SGLANG_MLX_FUSE_MOE_ROUTER=1 SGLANG_MLX_FUSE_DECODE_LINEARS=1"
KNOBS="MLX_MAX_OPS_PER_BUFFER=100 MLX_MAX_MB_PER_BUFFER=400"
# The preset as it was before patch 086 (the folds and a 200 MB buffer are its defaults now).
STOCK="SGLANG_MLX_FUSE_QWEN4_STEP=0 SGLANG_MLX_FUSE_MOE_ROUTER=0 SGLANG_MLX_FUSE_DECODE_LINEARS=0 MLX_MAX_MB_PER_BUFFER="
[ $# -gt 0 ] || set -- base fold-knobs fold-knobs base plain plain-fold-knobs plain-fold-knobs plain
n=0
for arm in "$@"; do
    n=$((n + 1)); tag="served$n-$arm"
    case "$arm" in
        base) envs="$STOCK" ;;
        fold) envs="$FOLD MLX_MAX_MB_PER_BUFFER=" ;;
        fold-knobs) envs="$FOLD $KNOBS" ;;
        knobs) envs="${STOCK%MLX_MAX_MB_PER_BUFFER=}$KNOBS" ;;
        plain) envs="DSPARK_DRAFT= $STOCK" ;;
        plain-fold-knobs) envs="DSPARK_DRAFT= $FOLD $KNOBS" ;;
        *) echo "unknown arm $arm"; continue ;;
    esac
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    # shellcheck disable=SC2086
    serve_arm qwen4 "$OUT/logs/$tag-serve.log" SGLANG_MLX_NATIVE_PREFIX_CACHE=0 $envs || { echo "BOOT FAILED"; continue; }
    grep -v server_args "$OUT/logs/$tag-serve.log" | grep "fused Qwen4\|fused MoE router\|grouped decode linears\|MTP head enabled\|submission in parts" \
        | sed 's/^\[[^]]*\] //' | sort -u | cut -c1-150
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 1103,8828,35310 \
        --max-tokens 256 --sampling '{"temperature": 0}' --out "$OUT/$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$OUT/logs/$tag-serve.log")  wired: $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')"
    serve_stop
done
echo "SERVED-DONE $(date +%H:%M) $(quiet_state)"
