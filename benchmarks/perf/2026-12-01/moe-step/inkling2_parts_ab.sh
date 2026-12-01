#!/bin/bash
# Served A/B on the inkling2 preset (DSpark default): early submission of the verify forward (patches 038, 075).
# Arms in mirrored order, one server per arm.   bash inkling2_parts_ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
for tag in parts1-1 parts5-1 parts5-2 parts1-2; do
    serve_arm inkling2 "$LOGS/ink-$tag.log" SGLANG_MLX_DECODE_SUBMIT_PARTS=${tag:5:1} || { echo "arm $tag failed"; exit 1; }
    grep -h "submission in parts" "$LOGS/ink-$tag.log" | tail -1 | cut -c1-120
    python scripts/bench/dspark_depth_decode.py --tag "$tag" --depths 1024,8192 --out "$OUT/inkling2-$tag.json" 2>&1 | tail -3
done
serve_stop
echo AB-DONE
