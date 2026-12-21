#!/bin/bash
# The README's deep decode points on the current stack (SGLang v1.0.1, changes to 098), one cold request a depth,
# 256 sampled tokens, display asleep:
#   1. RecursiveSI/flint-int4, the published-comparison recipe (docs/flint.md: one slot, radix cache off,
#      CTX=131136 MEM_FRAC=0.5), the eight-depth ladder from 1K to 128K.
#   2. qwen4 on the 256K recipe (CTX=262208 MEM_FRAC=0.5 CHUNKED=1024), MTP head as the preset sets it, at the
#      lengths of benchmarks/perf/2026-12-05/qwen4-deep/ (64,919 and 129,887 word targets).
#   bash run.sh      (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-20/deep-refresh; LOGS=$OUT/logs
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
quiet_begin; trap quiet_end EXIT
wired() { vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}'; }

echo "=== flint-int4 ladder $(date +%H:%M) $(quiet_state)"
if serve_arm flint "$LOGS/flint-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache; then
    grep -v server_args "$LOGS/flint-serve.log" | grep -i "expert kernels enabled\|fused Flint\|submission in parts" | sed 's/^\[[^]]*\] //' | sort -u
    python scripts/bench/published_shape_sweep.py --port 23334 --tag flint-int4 \
        --contexts 1103,2207,4414,8828,17655,33600,66400,132850 --max-tokens 256 --out "$OUT/flint-int4.json" 2>&1 \
        | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$LOGS/flint-serve.log")  wired: $(wired)"
    serve_stop
else
    echo "BOOT FAILED flint"
fi

echo "=== qwen4 deep $(date +%H:%M) $(quiet_state)"
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
if serve_arm qwen4 "$LOGS/qwen4-serve.log" CTX=262208 MEM_FRAC=0.5 CHUNKED=1024; then
    grep -v server_args "$LOGS/qwen4-serve.log" | grep "MTP head enabled\|MoE decode kernels enabled\|sparse-attention decode kernels" | sed 's/^\[[^]]*\] //' | cut -c1-150 | sort -u
    python scripts/bench/published_shape_sweep.py --port 23334 --tag qwen4-deep --contexts 1100,35300,64919,129887 \
        --tokenizer "$TOK" --max-tokens 256 --out "$OUT/qwen4.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$LOGS/qwen4-serve.log")  wired: $(wired)"
    serve_stop
else
    echo "BOOT FAILED qwen4"
fi
echo "REFRESH-DONE $(date +%H:%M) $(quiet_state)"
