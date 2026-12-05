#!/bin/bash
# qwen4 at depth on the 256K recipe (CTX label + 64, MEM_FRAC 0.5, 1024-token chunks, one request),
# MTP head on (the preset default): cold decode at qwen36's receipt lengths (64,919 and 129,887 prompt
# tokens, exact via --tokenizer), then the six-needle recall rung at the 215,040 label (245K realized).
#   bash deep.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-deep; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/summary.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
wired() { ( while :; do vm_stat | awk '/Pages wired down/ {printf "%.2f\n", $4 * 16384 / 1e9}'; /bin/sleep 2; done ) > "$1" & W=$!; }
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 deep" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/serve.log" CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 || exit 1
grep -h "MTP head enabled\|vision enabled" "$LOGS/serve.log" | cut -c1-120 | tee -a "$SUM"
wired "$LOGS/cold.wired"
python scripts/bench/published_shape_sweep.py --port $PORT --contexts 64919,129887 --tokenizer "$TOK" \
    --max-tokens 256 --tag qwen4-deep --out "$OUT/cold.json" > "$LOGS/cold.log" 2>&1
echo "  cold rc=$?" | tee -a "$SUM"; grep "cold" "$LOGS/cold.log" | tee -a "$SUM"
kill $W; echo "  wired peak $(sort -n "$LOGS/cold.wired" | tail -1) GB" | tee -a "$SUM"
wired "$LOGS/recall.wired"
python scripts/eval/probe_depth_recall.py --port $PORT --labels 215040 --seed 42 --tag qwen4 --outdir "$OUT" \
    > "$LOGS/recall.log" 2>&1
echo "  recall rc=$? $(grep -E 'rung|score' "$LOGS/recall.log" | tail -1)" | tee -a "$SUM"
kill $W; echo "  wired peak $(sort -n "$LOGS/recall.wired" | tail -1) GB" | tee -a "$SUM"
echo "  tracebacks: $(grep -c Traceback "$LOGS/serve.log")" | tee -a "$SUM"
serve_stop
echo "DEEP-DONE $(date +%H:%M)" | tee -a "$SUM"
