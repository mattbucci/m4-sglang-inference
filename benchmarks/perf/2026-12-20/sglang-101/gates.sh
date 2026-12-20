#!/bin/bash
# Every served gate on one preset as shipped, on SGLang v1.0.1 + the squashed patches.
#   bash gates.sh <preset> [probe ...]     (default probes: thinking codegen defaults sessions vision)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
PRESET=$1; shift
PROBES=${*:-thinking codegen defaults sessions vision}
source scripts/bench/serve_arm.sh
OUT=$REPO/benchmarks/perf/2026-12-20/sglang-101; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/gates-$PRESET.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
PORT=23334
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING|RESULT|code_words_ok'
run() {
    local name=$1; shift
    local t0=$SECONDS
    "$@" > "$LOGS/$PRESET-gate-$name.log" 2>&1
    local rc=$?
    printf '  %-14s rc=%d %4ds  %s\n' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$V" "$LOGS/$PRESET-gate-$name.log" | tail -1 | cut -c1-140)" | tee -a "$SUM"
}
echo "# $(date '+%Y-%m-%d %H:%M') $PRESET on SGLang v1.0.1: gates" | tee "$SUM"
serve_arm $PRESET "$LOGS/$PRESET-serve.log" > /dev/null || { echo "BOOT FAILED" | tee -a "$SUM"; tail -5 "$LOGS/$PRESET-serve.log" | cut -c1-300; exit 1; }
grep -v server_args "$LOGS/$PRESET-serve.log" | grep "MLX .* enabled\|MTP adaptive" | sed 's/^\[[^]]*\] //' | sort -u | cut -c1-160 | sed 's/^/  /' | tee -a "$SUM"
run validate python scripts/eval/validate_capabilities.py --port $PORT
for p in $PROBES; do run "$p" python scripts/eval/probe_$p.py --port $PORT; done
run tool_edit python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/$PRESET-tool-edit.json"
run penalties python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/$PRESET-penalties.json"
run interleaved python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 \
    --out "$OUT/$PRESET-interleaved.json"
echo "  failures: $(grep -v server_args "$LOGS/$PRESET-serve.log" | grep -c 'kernel failed\|kernels failed'), tracebacks: $(grep -v server_args "$LOGS/$PRESET-serve.log" | grep -c Traceback)" | tee -a "$SUM"
serve_stop > /dev/null 2>&1
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
