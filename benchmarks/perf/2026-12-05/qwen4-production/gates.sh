#!/bin/bash
# qwen4 as the production model: the served checks run against the production server itself
# (scripts/launch.sh qwen4 on 23334, preset defaults) before the gateway points at it.
#   bash gates.sh [port]
set -u
PORT=${1:-23334}
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-production; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/gates.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING|RESULT|PASS|FAIL|code_words_ok|MMLU|HumanEval'
run() {
    local name=$1; shift
    local t0=$SECONDS
    "$@" > "$LOGS/$name.log" 2>&1
    local rc=$?
    printf '  %-14s rc=%d %4ds  %s\n' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$V" "$LOGS/$name.log" | tail -1 | cut -c1-140)" | tee -a "$SUM"
}
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 on port $PORT" | tee -a "$SUM"
run validate python scripts/eval/validate_capabilities.py --port $PORT
for p in thinking codegen defaults sessions vision; do run "$p" python scripts/eval/probe_$p.py --port $PORT; done
run tool_edit python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/tool-edit.json"
run penalties python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/penalties.json"
run interleaved python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 \
    --out "$OUT/interleaved.json"
run quality python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 \
    --humaneval-samples 20 --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag "Qwen4-35B-A3B"
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
