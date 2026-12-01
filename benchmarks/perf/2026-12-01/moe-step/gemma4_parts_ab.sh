#!/bin/bash
# Served A/B on the gemma4 preset: decode submission in parts (patch 038), without and with the assistant draft.
# Arms in mirrored order, one server per arm.   bash gemma4_parts_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1)
arm() {
    local tag=$1; shift
    serve_arm gemma4 "$LOGS/$tag.log" "$@" || { echo "arm $tag failed to boot"; return 1; }
    grep -h "submission in parts\|draft" "$LOGS/$tag.log" | tail -2 | cut -c1-200
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192 --max-tokens 256 --runs 3 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/gemma4-$tag.json" 2>&1 | tail -4
}
for round in 1 2; do
    if [ $round = 1 ]; then order="plain parts5 draft draft-parts5"; else order="draft-parts5 draft parts5 plain"; fi
    for a in $order; do
        case $a in
            plain)        arm "plain-$round" DSPARK_DRAFT= SGLANG_MLX_DECODE_SUBMIT_PARTS=1 ;;
            parts5)       arm "parts5-$round" DSPARK_DRAFT= SGLANG_MLX_DECODE_SUBMIT_PARTS=5 ;;
            draft)        arm "draft-$round" SGLANG_MLX_DECODE_SUBMIT_PARTS=1 ;;
            draft-parts5) arm "draft-parts5-$round" SGLANG_MLX_DECODE_SUBMIT_PARTS=5 ;;
        esac
    done
done
serve_stop
echo AB-DONE
