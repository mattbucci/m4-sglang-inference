#!/bin/bash
# The 215,040-label recall rung again, with the native prefix cache at 0.5 GB and the MLX buffer cache at
# 2 GB: deep.sh's attempt was stopped by the OOM guard (free under 8 GB, 39.5 GB wired) about 205K tokens
# into the prefill with the defaults (8 GB prefix cache, 4 GB buffer cache). One prompt per rung, so the
# prefix cache has nothing to serve here.   LABEL=<rung> bash recall.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-deep; LOGS=$OUT/logs
SUM=$OUT/summary.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
wired() { ( while :; do vm_stat | awk '/Pages wired down/ {printf "%.2f\n", $4 * 16384 / 1e9}'; /bin/sleep 2; done ) > "$1" & W=$!; }
echo "# $(date "+%Y-%m-%d %H:%M") qwen4 recall at label ${LABEL:-215040}, prefix cache 0.5 GB, buffer cache 2 GB" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/recall2-serve.log" CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 SGLANG_MLX_NATIVE_PREFIX_GB=0.5 \
    SGLANG_MLX_CACHE_LIMIT_GB=2 || exit 1
grep -h "buffer cache limit" "$LOGS/recall2-serve.log" | cut -c1-120 | tee -a "$SUM"
wired "$LOGS/recall2.wired"
python scripts/eval/probe_depth_recall.py --port $PORT --labels ${LABEL:-215040} --seed 42 --tag qwen4 --outdir "$OUT" \
    > "$LOGS/recall2.log" 2>&1
echo "  recall rc=$? $(grep -E 'rung' "$LOGS/recall2.log" | tail -2 | tr '\n' ' ' | cut -c1-250)" | tee -a "$SUM"
kill $W; echo "  wired peak $(sort -n "$LOGS/recall2.wired" | tail -1) GB" | tee -a "$SUM"
echo "  tracebacks: $(grep -c Traceback "$LOGS/recall2-serve.log")" | tee -a "$SUM"
serve_stop
echo "RECALL-DONE $(date +%H:%M)" | tee -a "$SUM"
