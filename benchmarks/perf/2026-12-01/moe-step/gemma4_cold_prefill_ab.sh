#!/bin/bash
# Cold prefill of 7.6K tokens on the gemma4 preset (draft on), early submission off and on: one cold request per boot,
# arms alternating.   bash gemma4_cold_prefill_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1)
for i in 1 2 3 4; do
    for parts in 1 5 5 1; do
        [ $((i % 2)) = 0 ] && parts=$((6 - parts))
        tag="cold-parts$parts-$i-$RANDOM"
        serve_arm gemma4 "$LOGS/$tag.log" SGLANG_MLX_DECODE_SUBMIT_PARTS=$parts || exit 1
        python scripts/bench/decode_ab.py --port 23334 --contexts 8192 --max-tokens 64 --runs 1 \
            --tokenizer "$TOK" --tag "$tag" --out "$LOGS/$tag.json" 2>&1 | grep "tok:" | tee -a "$OUT/gemma4-cold-prefill.txt"
    done
done
serve_stop
echo AB-DONE
