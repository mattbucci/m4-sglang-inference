#!/bin/bash
# Served decode of RecursiveSI/flint-int4 with change 103's int8 keys off and on, four boots in ABBA order. The
# recipe of the published comparison (docs/flint.md): one slot, radix cache off, CTX=131136 MEM_FRAC=0.5, one
# cold request a depth, 256 sampled tokens, display asleep. 1K is a control: the kernel starts at 32,768 keys.
#   bash deep.sh      (OOM guard running)
set -u
cd "$(dirname "$0")/../../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-21/flint-kv-bytes/served
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
n=0
for on in 0 1 1 0; do
    n=$((n + 1)); tag="boot$n-int8keys$on"
    quiet_wait 43200 || { echo "the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "=== $tag $(date +%H:%M) $(quiet_state)"
    serve_arm flint "$OUT/logs/$tag-serve.log" MODEL=RecursiveSI/flint-int4 CTX=131136 MEM_FRAC=0.5 MAX_RUNNING=1 \
        MAX_TOTAL_TOKENS=131136 EXTRA_ARGS=--disable-radix-cache SGLANG_MLX_INT8_KEYS=$on || { echo "BOOT FAILED"; continue; }
    echo "  int8 log lines: $(grep -v server_args "$OUT/logs/$tag-serve.log" | grep -c 'MLX int8 keys')"
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 1035,33600,66400,132850 \
        --max-tokens 256 --out "$OUT/$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -v server_args "$OUT/logs/$tag-serve.log" | grep -c Traceback)  wired: $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')  end $(quiet_state)"
    serve_stop
done
echo "DEEP-DONE $(date +%H:%M)"
