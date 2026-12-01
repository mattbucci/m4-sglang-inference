#!/bin/bash
# Served A/B on the gemma4 preset with its assistant draft: early submission (patch 038) on the verify forward too.
# Arms in mirrored order, one server per arm.   bash gemma4_draft_parts_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1)
arm() {
    local tag=$1; shift
    serve_arm gemma4 "$LOGS/$tag.log" "$@" || { echo "arm $tag failed to boot"; return 1; }
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192 --max-tokens 256 --runs 3 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/gemma4-$tag.json" 2>&1 | grep "tok:"
    grep -h "lookup decode" "$LOGS/$tag.log" | tail -1 | cut -c1-260
}
for round in 3 4; do
    if [ $round = 3 ]; then order="draft draft-verify5"; else order="draft-verify5 draft"; fi
    for a in $order; do
        case $a in
            draft)         arm "draft-$round" SGLANG_MLX_DECODE_SUBMIT_PARTS=1 ;;
            draft-verify5) arm "draft-verify5-$round" SGLANG_MLX_DECODE_SUBMIT_PARTS=5 SGLANG_MLX_DECODE_SUBMIT_MAX_TOKENS=8 ;;
        esac
    done
done
serve_stop
echo AB-DONE
