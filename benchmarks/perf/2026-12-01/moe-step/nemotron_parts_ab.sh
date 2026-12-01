#!/bin/bash
# Served A/B on the nemotron-30b preset: decode submission in parts (patch 038). Mirrored order, one server per arm.
#   bash nemotron_parts_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--NVIDIA-Nemotron-3-Nano-30B-A3B-4bit/snapshots/*/ | head -1)
for tag in parts1-1 parts5-1 parts5-2 parts1-2; do
    serve_arm nemotron-30b "$LOGS/nemo-$tag.log" SGLANG_MLX_DECODE_SUBMIT_PARTS=${tag:5:1} || { echo "arm $tag failed"; exit 1; }
    grep -h "submission in parts" "$LOGS/nemo-$tag.log" | tail -1 | cut -c1-120
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024,8192 --max-tokens 256 --runs 3 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/nemotron-$tag.json" 2>&1 | grep "tok:"
done
serve_stop
echo AB-DONE
