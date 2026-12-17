#!/bin/bash
# Patch 088 on in the qwen4 preset: the six-prompt mix, every served gate and the quality eval on the
# preset as shipped, which it leaves serving as production.   bash gates.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-17/qwen4-hc-kernels; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/gates.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
PORT=23334
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING|RESULT|code_words_ok'
run() {
    local name=$1; shift
    local t0=$SECONDS
    "$@" > "$LOGS/gate-$name.log" 2>&1
    local rc=$?
    printf '  %-14s rc=%d %4ds  %s\n' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$V" "$LOGS/gate-$name.log" | tail -1 | cut -c1-140)" | tee -a "$SUM"
}
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 preset with patch 088: mix, gates, quality" | tee "$SUM"
serve_arm qwen4 "$LOGS/gates-serve.log" > /dev/null || { echo "BOOT FAILED" | tee -a "$SUM"; exit 1; }
grep -v server_args "$LOGS/gates-serve.log" | grep "fused Qwen4\|fused MoE router\|grouped decode linears\|MTP head enabled\|MTP adaptive" \
    | sed 's/^\[[^]]*\] //' | sort -u | cut -c1-230 | sed 's/^/  /' | tee -a "$SUM"
quiet_begin
python scripts/bench/draft_mix_decode.py --port $PORT --tag mix-088 --out "$OUT/mix-088.json" > "$LOGS/mix-088.log" 2>&1
echo "== mix rc=$?" | tee -a "$SUM"; tail -4 "$LOGS/mix-088.log" | tee -a "$SUM"
quiet_end
run validate python scripts/eval/validate_capabilities.py --port $PORT
for p in thinking codegen defaults sessions vision; do run "$p" python scripts/eval/probe_$p.py --port $PORT; done
run tool_edit python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/tool-edit.json"
run penalties python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/penalties.json"
run interleaved python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 \
    --out "$OUT/interleaved.json"
run quality python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 \
    --humaneval-samples 20 --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag "Qwen4-35B-A3B-hc"
python - <<'PY' | tee -a "$SUM"
import json
for tag in ("Qwen4-35B-A3B-mtp", "Qwen4-35B-A3B-hc"):
    r = json.load(open(f"benchmarks/quality/{tag}.json"))
    l = r["labbench"]["_overall"]
    print(f"  {tag}: MMLU {r['mmlu']['correct']}/{r['mmlu']['total']}  HumanEval {r['humaneval']['passed']}/{r['humaneval']['total']}  "
          f"LAB-Bench {l['correct']}/{l['total']}  needle {[x['found'] for x in r['needle']['results']]}")
PY
echo "  failures: $(grep -v server_args "$LOGS/gates-serve.log" | grep -c 'hyper-connection kernels failed'), tracebacks: $(grep -v server_args "$LOGS/gates-serve.log" | grep -c Traceback)" | tee -a "$SUM"
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
