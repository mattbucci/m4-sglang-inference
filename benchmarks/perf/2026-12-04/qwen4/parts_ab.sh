#!/bin/bash
# qwen4: early GPU submission (patches 038/075 through patch 077's layer lookup) off and on,
# mirrored order, greedy 256 tokens at 1K and 8K.   bash parts_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/qwen4
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
for tag in parts1-1 parts5-1 parts5-2 parts1-2; do
    serve_arm qwen4 "$LOGS/qwen4-$tag.log" SGLANG_MLX_DECODE_SUBMIT_PARTS=${tag:5:1} SGLANG_MLX_NATIVE_PREFIX_CACHE=0 || exit 1
    grep -h "submission in parts" "$LOGS/qwen4-$tag.log" | tail -1
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192 --max-tokens 256 --runs 2 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/qwen4-$tag.json" 2>&1 | grep "tok:"
done
serve_stop
echo AB-DONE
