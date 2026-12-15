#!/bin/bash
# Issue #25: the qwen4 preset (MTP draft, adaptive 0 to 3) on draft_mix_decode.py (three prose and three
# code prompts, 200 tokens, greedy and the checkpoint's sampling), with the step folds of patch 086 and
# with larger MLX command buffers. A drafted arm's speed depends on the text, so the prompt mix is the
# instrument; display asleep.   bash mix_ab.sh [arm ...]
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-15/qwen4-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
quiet_begin; trap quiet_end EXIT
FOLD="SGLANG_MLX_FUSE_QWEN4_STEP=1 SGLANG_MLX_FUSE_MOE_ROUTER=1 SGLANG_MLX_FUSE_DECODE_LINEARS=1"
# The preset as it was before patch 086 (the folds and the 200 MB buffer are its defaults now).
STOCK="SGLANG_MLX_FUSE_QWEN4_STEP=0 SGLANG_MLX_FUSE_MOE_ROUTER=0 SGLANG_MLX_FUSE_DECODE_LINEARS=0 MLX_MAX_MB_PER_BUFFER="
[ $# -gt 0 ] || set -- base fold fold-mb200 fold-ops100-mb400 mb200 base
n=0
for arm in "$@"; do
    n=$((n + 1)); tag="mix$n-$arm"
    case "$arm" in
        base) envs="$STOCK" ;;
        fold) envs="$FOLD MLX_MAX_MB_PER_BUFFER=" ;;
        mb200) envs="${STOCK%MLX_MAX_MB_PER_BUFFER=}MLX_MAX_MB_PER_BUFFER=200" ;;
        fold-mb200) envs="$FOLD MLX_MAX_MB_PER_BUFFER=200" ;;
        fold-ops100-mb400) envs="$FOLD MLX_MAX_OPS_PER_BUFFER=100 MLX_MAX_MB_PER_BUFFER=400" ;;
        fold-mb200-k[0-9]) envs="$FOLD MLX_MAX_MB_PER_BUFFER=200 SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=${arm##*-k}" ;;
        fold-mb200-plain) envs="$FOLD MLX_MAX_MB_PER_BUFFER=200 DSPARK_DRAFT=" ;;
        *) echo "unknown arm $arm"; continue ;;
    esac
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    # shellcheck disable=SC2086
    serve_arm qwen4 "$OUT/logs/$tag-serve.log" $envs > /dev/null || { echo "BOOT FAILED"; continue; }
    python scripts/bench/draft_mix_decode.py --port 23334 --tag "$tag" --repeats 2 --out "$OUT/$tag.json" > "$OUT/logs/$tag.log" 2>&1
    tail -4 "$OUT/logs/$tag.log" | cut -c1-170
    grep -v server_args "$OUT/logs/$tag-serve.log" | grep "MLX lookup decode" | sed 's/.*per drafting forward //' | awk '{p+=$1; w+=$4; n++} END {if (n) printf "  drafting forwards: %.1f ms proposing, %.1f ms waiting (mean of %d requests)\n", p/n, w/n, n}'
    echo "  tracebacks: $(grep -c Traceback "$OUT/logs/$tag-serve.log")"
    serve_stop
done
echo "MIX-DONE $(date +%H:%M) $(quiet_state)"
