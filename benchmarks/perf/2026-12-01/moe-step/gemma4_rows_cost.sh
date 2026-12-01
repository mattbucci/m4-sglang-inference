#!/bin/bash
# Step cost of the gemma4 preset by verify rows and depth: no draft, one draft, two drafts at 1K / 8K / 30K.
#   bash gemma4_rows_cost.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1)
for k in 0 1 2; do
    if [ $k = 0 ]; then serve_arm gemma4 "$LOGS/rows-k$k.log" DSPARK_DRAFT= || exit 1
    else serve_arm gemma4 "$LOGS/rows-k$k.log" SGLANG_MLX_DSPARK_DRAFTS=$k || exit 1; fi
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192,30000 --max-tokens 256 --runs 3 --timeout 900 \
        --tokenizer "$TOK" --tag "rows-k$k" --out "$OUT/gemma4-rows-k$k.json" 2>&1 | grep "tok:"
    grep -h "lookup decode, request" "$LOGS/rows-k$k.log" | sed 's/.*request [0-9a-f]*: //' | cut -c1-150 > "$OUT/gemma4-rows-k$k-lookup.txt"
done
serve_stop
echo AB-DONE
