#!/bin/bash
# qwen4: chat follow-ups served from the native prefix cache (patch 077's generic snapshot) against
# cold prefills. A flush does not clear the native prefix cache, so the cold reference is a
# server with it off; the probe's --ref compares that server's cold follow-ups with the hit ones.
#   bash followup_fidelity.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/qwen4
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
serve_arm qwen4 "$LOGS/qwen4-prefix-off.log" SGLANG_MLX_NATIVE_PREFIX_CACHE=0 || exit 1
python scripts/eval/probe_followup_fidelity.py --port 23334 --tokenizer "$TOK" --tag prefix-off \
    --out "$OUT/followup-prefix-off.json" 2>&1 | tail -6
serve_arm qwen4 "$LOGS/qwen4-prefix-on.log" || exit 1
python scripts/eval/probe_followup_fidelity.py --port 23334 --tokenizer "$TOK" --tag prefix-on \
    --ref "$OUT/followup-prefix-off.json" --out "$OUT/followup-prefix-on.json" 2>&1 | tail -12
grep -c "native prefix cache:" "$LOGS/qwen4-prefix-on.log"
serve_stop
echo FIDELITY-DONE
