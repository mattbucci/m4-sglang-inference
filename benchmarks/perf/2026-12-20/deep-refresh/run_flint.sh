#!/bin/bash
# The README's deep decode points on the current stack (SGLang v1.0.1, changes to 098), one cold request a depth,
# 256 sampled tokens, display asleep:
#   1. RecursiveSI/flint-int4, the published-comparison recipe (docs/flint.md: one slot, radix cache off,
#      CTX=131136 MEM_FRAC=0.5), the eight-depth ladder from 1K to 128K.
#   2. qwen4 on the 256K recipe (CTX=262208 MEM_FRAC=0.5 CHUNKED=1024), MTP head as the preset sets it, at the
#      lengths of benchmarks/perf/2026-12-05/qwen4-deep/ (64,919 and 129,887 word targets).
#   bash run_flint.sh   the Flint ladder alone: its first run in run.sh began with the desktop in use
#   (display awake, GPU 67 % busy; flint-int4-desktop-busy.json).
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-20/deep-refresh; LOGS=$OUT/logs
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
quiet_begin; trap quiet_end EXIT
/bin/sleep 45   # let the display keeper put the display to sleep before the first request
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

echo "REFRESH-DONE $(date +%H:%M) $(quiet_state)"
