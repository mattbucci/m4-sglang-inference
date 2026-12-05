#!/bin/bash
# qwen4: the noise class for a native prefix hit -- cold follow-ups on 1024-token chunks against
# cold follow-ups on the preset's 2048 (followup-prefix-off.json), prefix cache off on both.
#   bash followup_chunk_noise.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/qwen4
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
serve_arm qwen4 "$LOGS/qwen4-chunk1024.log" SGLANG_MLX_NATIVE_PREFIX_CACHE=0 CHUNKED=1024 || exit 1
python scripts/eval/probe_followup_fidelity.py --port 23334 --tokenizer "$TOK" --tag chunk1024-prefix-off \
    --ref "$OUT/followup-prefix-off.json" --out "$OUT/followup-chunk1024-prefix-off.json" 2>&1 | tail -6
serve_stop
echo NOISE-DONE
