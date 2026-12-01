#!/bin/bash
# gemma4 draft count: no draft, one draft (fixed), adaptive 0 to 2 (SGLANG_MLX_DSPARK_ADAPTIVE=1). Per arm the prose and
# code mix (greedy and default sampling) and the depth bench. Mirrored order.   bash gemma4_adaptive_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1)
arm() {
    local tag=$1; shift
    serve_arm gemma4 "$LOGS/ad-$tag.log" "$@" || { echo "arm $tag failed"; exit 1; }
    grep -h "adaptive" "$LOGS/ad-$tag.log" | tail -1 | cut -c1-140
    python scripts/bench/draft_mix_decode.py --tag "$tag" --tokens 256 --repeats 2 --out "$OUT/gemma4-mix-$tag.json" 2>&1 | tail -6
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192,30000 --max-tokens 256 --runs 3 --timeout 900 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/gemma4-adaptive-$tag.json" 2>&1 | grep "tok:"
}
for round in 1 2; do
    if [ $round = 1 ]; then order="none fixed1 adaptive2"; else order="adaptive2 fixed1 none"; fi
    for a in $order; do
        case $a in
            none)      arm "none-$round" DSPARK_DRAFT= ;;
            fixed1)    arm "fixed1-$round" ;;
            adaptive2) arm "adaptive2-$round" SGLANG_MLX_DSPARK_DRAFTS=2 SGLANG_MLX_DSPARK_ADAPTIVE=1 ;;
        esac
    done
done
serve_stop
echo AB-DONE
